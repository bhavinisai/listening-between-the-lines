#!/bin/bash
# Host-adjusted sensitivity of sentiment-dynamics headline findings (CPU; existing derived tables only).
#SBATCH --job-name=sent_host_sens
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=logs/sent_host_sens_%j.out
#SBATCH --error=logs/sent_host_sens_%j.err
source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
if [ -f results/sentiment/dynamics_host_sensitivity/host_sensitivity.csv ]; then echo "exists -- refusing to overwrite"; exit 1; fi
python src/sentiment/dynamics_host_sensitivity.py
