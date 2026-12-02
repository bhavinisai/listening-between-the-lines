#!/bin/bash
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -W ignore src/question_type_v2/final_prep/make_final_qt_figures.py gender
