#!/bin/bash
# Sentiment v3: frozen partitions, full-pool leakage checks, nested label sets and chunks (CPU).
#SBATCH --job-name=sent_v3_sets
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/sent_v3_sets_%j.out
#SBATCH --error=logs/sent_v3_sets_%j.err
source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [ -f results/sentiment/v3/large/manifest.csv ]; then echo "exists -- refusing to overwrite"; exit 1; fi
python -B src/sentiment/v3/make_gold_heldout_inputs.py
python -B src/sentiment/v3/build_label_sets.py
