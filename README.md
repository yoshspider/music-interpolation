# How to run the code

The following steps is how to use the code

1. First you need to create a venv called music_env in this folder. 
2. You will need to pip install all the imports from requirements txt.
3. Then you need to curl to get the fma_metadata and the FMA dataset of your choice. I did it with FMA medium, but you should use FMA full.
4. Then for each of the slurm files, you will need to change the path to where this folder is in your file system.
5. Then you can run in order preprocess.slurm, train.slurm, and embed.slurm using sbatch.
6. You will end with song_embeddings.csv to use for our project. That one file we can merge back to main whenever.
