#!/bin/bash

#SBATCH --job-name=tabmini
#SBATCH --array=0-6
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10-00:00:00

source $HOME/.bashrc
conda activate tabmini_env

frameworks=(xgboost lightgbm catboost hyperfast tabpfn autogluon autoprognosis)
f=${frameworks[SLURM_ARRAY_TASK_ID]}
# export TABPFN_TOKEN=... 
python example.py "$f" "/scratch/$USER/tabmini/$f" 3600
