#!/bin/bash
#SBATCH --job-name=sent_rev
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=logs/sent_rev_%A_%a.out
#SBATCH --error=logs/sent_rev_%A_%a.err
#SBATCH --array=0-4
source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
S=(retained llm_first gold_tuned zero_shot retained_temp)
python -B src/sentiment/rev2026_12/run_analysis.py ${S[$SLURM_ARRAY_TASK_ID]}
