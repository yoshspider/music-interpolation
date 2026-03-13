import os
import sys
import torch
import librosa
import numpy as np
import pandas as pd
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

LATENT_DIM = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.backends.cudnn.benchmark = True


def process_file(args):

    mp3_path, spec_root = args

    try:

        y, sr = librosa.load(mp3_path, sr=22050)

        samples = 15 * sr

        intro = y[:samples]
        outro = y[-samples:]

        if len(intro) < samples:
            intro = np.pad(intro, (0, samples - len(intro)))

        if len(outro) < samples:
            outro = np.pad(outro, (0, samples - len(outro)))

        name = os.path.splitext(os.path.basename(mp3_path))[0]

        intro_path = os.path.join(spec_root, name + "_intro.npy")
        outro_path = os.path.join(spec_root, name + "_outro.npy")

        spec_intro = librosa.feature.melspectrogram(
            y=intro,
            sr=sr,
            n_fft=2048,
            hop_length=512,
            n_mels=128
        )

        spec_outro = librosa.feature.melspectrogram(
            y=outro,
            sr=sr,
            n_fft=2048,
            hop_length=512,
            n_mels=128
        )

        np.save(intro_path, librosa.power_to_db(spec_intro))
        np.save(outro_path, librosa.power_to_db(spec_outro))

    except Exception as e:
        print("Skipping:", mp3_path, e)


def preprocess_audio(mp3_root, spec_root):

    os.makedirs(spec_root, exist_ok=True)

    tasks = []

    for root, _, files in os.walk(mp3_root):
        for f in files:

            if f.endswith(".mp3"):

                mp3_path = os.path.join(root, f)
                name = os.path.splitext(f)[0]

                intro_path = os.path.join(spec_root, name + "_intro.npy")
                outro_path = os.path.join(spec_root, name + "_outro.npy")

                if not (os.path.exists(intro_path) and os.path.exists(outro_path)):
                    tasks.append((mp3_path, spec_root))

    print("Total files to process:", len(tasks))

    with Pool(cpu_count()) as pool:
        list(tqdm(pool.imap(process_file, tasks), total=len(tasks)))


class SpecDataset(Dataset):

    def __init__(self, spec_root):

        self.files = []

        for root, _, files in os.walk(spec_root):
            for f in files:
                if f.endswith(".npy"):
                    self.files.append(os.path.join(root, f))

        print("Spectrogram files:", len(self.files))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):

        path = self.files[idx]

        spec = np.load(path, mmap_mode="r")
        spec = torch.from_numpy(spec.copy()).unsqueeze(0).float()

        filename = os.path.basename(path)

        track_id = filename.split("_")[0]
        part = "intro" if "_intro" in filename else "outro"

        return spec, track_id, part


class Encoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )

        dummy = torch.zeros(1, 1, 128, 646)

        with torch.no_grad():
            out = self.conv(dummy)

        self.shape = out.shape
        self.flatten_dim = out.numel()

        self.fc = nn.Linear(self.flatten_dim, LATENT_DIM)

    def forward(self, x):

        x = self.conv(x)
        x = x.flatten(1)

        return self.fc(x)


class Decoder(nn.Module):

    def __init__(self, encoder):
        super().__init__()

        self.shape = encoder.shape
        self.flatten_dim = encoder.flatten_dim

        self.fc = nn.Linear(LATENT_DIM, self.flatten_dim)

        self.deconv = nn.Sequential(

            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1)
        )

    def forward(self, z):

        x = self.fc(z)
        x = x.view(-1, *self.shape[1:])
        x = self.deconv(x)

        return x


class AutoEncoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = Encoder()
        self.decoder = Decoder(self.encoder)

    def forward(self, x):

        z = self.encoder(x)
        recon = self.decoder(z)

        recon = recon[:, :, :, :x.shape[3]]

        return recon, z


def train(spec_root):

    dataset = SpecDataset(spec_root)

    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=True,
        num_workers=16,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4
    )

    model = AutoEncoder().to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    loss_fn = nn.MSELoss()

    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    epochs = 15

    for epoch in range(epochs):

        total_loss = 0

        progress = tqdm(loader, desc=f"Epoch {epoch}")

        for batch, _, _ in progress:

            batch = batch.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):

                recon, _ = model(batch)

                loss = loss_fn(recon, batch)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

            progress.set_postfix(loss=loss.item())

        print(f"Epoch {epoch} loss {total_loss/len(loader):.4f}")

    torch.save(model.encoder.state_dict(), "encoder.pt")


def extract_embeddings(spec_root, mode):

    dataset = SpecDataset(spec_root)

    loader = DataLoader(
        dataset,
        batch_size=128,
        num_workers=16,
        pin_memory=True
    )

    model = AutoEncoder().to(DEVICE)

    model.encoder.load_state_dict(torch.load("encoder.pt", map_location=DEVICE))

    model.eval()

    track_embeddings = {}

    with torch.no_grad():

        for batch, track_ids, parts in tqdm(loader, desc="Embedding"):

            batch = batch.to(DEVICE)

            _, z = model(batch)

            z = z.cpu().numpy()

            for i in range(len(track_ids)):

                track = track_ids[i]
                part = parts[i]

                if track not in track_embeddings:
                    track_embeddings[track] = {}

                track_embeddings[track][part] = z[i]

    track_names = {}

    if mode == "full":

        tracks = pd.read_csv(
            "fma_metadata/fma_metadata/tracks.csv",
            index_col=0,
            header=[0,1]
        )

        track_names = tracks[("track", "title")].to_dict()

    rows = []

    for track, vecs in track_embeddings.items():

        if "intro" not in vecs or "outro" not in vecs:
            continue

        intro = vecs["intro"]
        outro = vecs["outro"]

        name = track

        if mode == "full":
            name = track_names.get(int(track), track)

        row = [track, name] + intro.tolist() + outro.tolist()

        rows.append(row)

    cols = (
        ["track_id", "track_name"] +
        [f"intro_{i}" for i in range(128)] +
        [f"outro_{i}" for i in range(128)]
    )

    df = pd.DataFrame(rows, columns=cols)

    df.to_csv("song_embeddings.csv", index=False)

    print("Saved song_embeddings.csv")

if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage:")
        print("python music_pipeline.py preprocess [medium|full]")
        print("python music_pipeline.py train")
        print("python music_pipeline.py embed [medium|full]")
        sys.exit()

    mode = sys.argv[1]

    if mode == "preprocess":

        dataset_type = "medium"

        if len(sys.argv) > 2:
            dataset_type = sys.argv[2]

        if dataset_type == "full":
            mp3_root = "fma_full"
        else:
            mp3_root = "fma_medium"

        preprocess_audio(mp3_root, "spectrograms")

    elif mode == "train":
        train("spectrograms")

    elif mode == "embed":

        dataset_type = "medium"

        if len(sys.argv) > 2:
            dataset_type = sys.argv[2]

        extract_embeddings("spectrograms", dataset_type)