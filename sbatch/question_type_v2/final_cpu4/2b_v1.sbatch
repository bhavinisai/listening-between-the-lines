#!/bin/bash
#SBATCH --job-name=qt_v1
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:20:00
#SBATCH --output=logs/qt_v1_%j.out
#SBATCH --error=logs/qt_v1_%j.err
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
mkdir -p results/question_type_v2/final
python src/question_type_v2/final_prep/score_v1_baseline.py
