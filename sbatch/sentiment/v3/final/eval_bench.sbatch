#!/bin/bash
#SBATCH --job-name=sent_evbench
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:15:00
#SBATCH --output=logs/sent_evbench_%j.out
#SBATCH --error=logs/sent_evbench_%j.err
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -W ignore src/sentiment/v3/eval_final.py bench
