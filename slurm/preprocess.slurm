#!/bin/bash

#SBATCH --job-name=fma_preprocess

#SBATCH --output=preprocess.out

#SBATCH --error=preprocess.err

#SBATCH --partition=ice-cpu

#SBATCH --cpus-per-task=16

#SBATCH --mem=64G

#SBATCH --time=04:00:00



# activate venv

cd /home/hice1/yagrawal36/scratch

source music_env/bin/activate


export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK



echo "Starting spectrogram preprocessing..."

python music_pipeline.py preprocess
