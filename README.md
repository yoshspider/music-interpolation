# Music Interpolation via Learned Audio Embeddings

A deep learning pipeline for learning compact latent representations of music that can be used for similarity analysis, transition modeling, and interpolation between songs.

The project converts raw audio into mel-spectrogram representations, trains a convolutional autoencoder to learn meaningful audio features, and exports fixed-length song embeddings for downstream music-generation and interpolation experiments.

## Overview

The pipeline learns representations directly from audio rather than relying on manually engineered metadata.

For each song, the system:

1. Extracts the first and last 15 seconds of audio.
2. Converts each segment into a mel spectrogram.
3. Trains a convolutional autoencoder to reconstruct the spectrograms.
4. Compresses each segment into a 128-dimensional latent representation.
5. Exports the learned vectors to `song_embeddings.csv`.

These embeddings provide a continuous representation of musical structure that can be used for tasks such as song similarity, clustering, playlist transitions, and latent-space interpolation.

## Architecture

```text
MP3 Audio
   │
   ├── Intro (15 sec)
   └── Outro (15 sec)
          │
          ▼
   Mel Spectrogram
          │
          ▼
   Convolutional Encoder
          │
          ▼
   128-D Latent Vector
          │
          ▼
   Convolutional Decoder
          │
          ▼
 Reconstructed Spectrogram
```

The autoencoder is trained using reconstruction loss, forcing the encoder to preserve important spectral information while reducing each audio segment to a compact vector.

## Dataset

The pipeline was developed using the **Free Music Archive (FMA)** dataset.

Both FMA Medium and FMA Full are supported by the preprocessing pipeline. Audio files are not included in this repository.

## Tech Stack

- Python
- PyTorch
- Librosa
- NumPy
- pandas
- scikit-learn
- CUDA / GPU acceleration
- Multiprocessing
- SLURM / HPC

## Pipeline

### 1. Preprocess Audio

Convert MP3 files into mel-spectrogram representations:

    python music_pipeline.py preprocess medium

or:

    python music_pipeline.py preprocess full

Preprocessing is parallelized across available CPU cores.

### 2. Train Autoencoder

    python music_pipeline.py train

The model learns a low-dimensional representation by reconstructing the input spectrograms.

### 3. Generate Embeddings

    python music_pipeline.py embed medium

or:

    python music_pipeline.py embed full

The final output is:

    song_embeddings.csv

containing the learned latent representation for each song segment.

## HPC Execution

SLURM scripts are included under the `slurm/` directory for running preprocessing, training, and embedding generation on a compute cluster.

The intended workflow is:

```text
Preprocessing → Autoencoder Training → Embedding Generation
```

GPU acceleration is automatically used when CUDA is available.

## Installation

Clone the repository:

    git clone https://github.com/yoshspider/music-interpolation.git
    cd music-interpolation

Create a virtual environment:

    python -m venv music_env

Activate it and install dependencies:

    pip install -r requirements.txt

Download the FMA dataset and metadata before running the preprocessing pipeline.

## Repository Structure

```text
music-interpolation/
├── music_pipeline.py      # Preprocessing, model training, and embedding generation
├── requirements.txt       # Python dependencies
├── slurm/                 # HPC / SLURM execution scripts
└── README.md
```

## Future Work

The learned latent space can support several downstream directions:

- Interpolation between musical segments
- Automated song transition generation
- Music similarity search
- Latent-space clustering
- Playlist sequencing
- Generative audio modeling
