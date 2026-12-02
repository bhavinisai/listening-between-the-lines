#!/bin/bash
# Sentiment v3 step 1: error analysis, eligible pool, pilot sample, gold-dev prompt inputs (CPU; no training).
#SBATCH --job-name=sent_v3_prep
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --output=logs/sent_v3_prep_%j.out
#SBATCH --error=logs/sent_v3_prep_%j.err
source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [ -f results/sentiment/v3/pilot/pilot_manifest.csv ]; then echo "exists -- refusing to overwrite"; exit 1; fi
python -B src/sentiment/v3/prep_pool_and_errors.py ${PREP_ARGS}
