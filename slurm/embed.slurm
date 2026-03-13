#!/bin/bash

#SBATCH --job-name=fma_embed

#SBATCH --output=embed.out

#SBATCH --error=embed.err

#SBATCH --nodes=1

#SBATCH --ntasks=1

#SBATCH --cpus-per-task=16

#SBATCH --gres=gpu:1

#SBATCH --time=04:00:00

#SBATCH --partition=ice-gpu



cd /home/hice1/yagrawal36/scratch



source music_env/bin/activate



srun python music_pipeline.py embed full
