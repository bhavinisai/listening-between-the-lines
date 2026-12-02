#!/bin/bash
#SBATCH --job-name=qt_eval
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:20:00
#SBATCH --output=logs/qt_eval_%j.out
#SBATCH --error=logs/qt_eval_%j.err
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -W ignore src/question_type_v2/final_prep/eval_final_qt.py
