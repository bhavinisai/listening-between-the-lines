#!/bin/bash
# Human adaptation (CPU only): S1/S2/S4a/S6 on saved S0 outputs, analysis, figures. No network training.
#SBATCH --job-name=sent_adapt_cpu
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/sent_adapt_cpu_%j.out
#SBATCH --error=logs/sent_adapt_cpu_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
set -e
if [ -f results/sentiment/human_adapt/analysis/metrics.csv ]; then echo "analysis exists -- refusing to overwrite"; exit 1; fi
python src/sentiment/human_adapt/adapt.py
python src/sentiment/human_adapt/analyze.py
python src/sentiment/human_adapt/make_figures.py
