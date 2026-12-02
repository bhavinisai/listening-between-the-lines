#!/bin/bash
#SBATCH --job-name=qt_gextra
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --output=logs/qt_gextra_%j.out
#SBATCH --error=logs/qt_gextra_%j.err
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -W ignore src/question_type_v2/final_prep/gender_extra.py
