#!/bin/bash
#SBATCH --job-name=sent_bench
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:50:00
#SBATCH --array=0-7
#SBATCH --output=logs/sent_bench_%A_%a.out
#SBATCH --error=logs/sent_bench_%A_%a.err
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
N=(L_T5k_valence_s0 L_T5k_valence_s1 L_T5k_valence_s2 L_T5k_arousal_s0 L_T5k_arousal_s1 L_T5k_arousal_s2 valence_1783_seed2 arousal_5000_seed2)
python src/sentiment/v3/predict_bench.py ${N[$SLURM_ARRAY_TASK_ID]}
