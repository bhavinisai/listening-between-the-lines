#!/bin/bash
# Verification of host-adjusted sentiment-dynamics models (rank, identifiability, convergence,
# host counts, multiplicity, within-host inference). Existing derived tables only (CPU).
#SBATCH --job-name=sent_verify
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=logs/sent_verify_%j.out
#SBATCH --error=logs/sent_verify_%j.err
source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONDONTWRITEBYTECODE=1
if [ -f results/sentiment/dynamics_host_sensitivity/verification/design_checks.csv ]; then echo "exists -- refusing to overwrite"; exit 1; fi
python -B src/sentiment/verify_host_sensitivity.py
