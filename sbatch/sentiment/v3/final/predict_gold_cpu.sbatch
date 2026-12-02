#!/bin/bash
# One-time human-gold scoring of the frozen 5k XLM-R large no-context runs (one run per array task), CPU.
#SBATCH --job-name=sent_gold
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --array=0-5
#SBATCH --output=logs/sent_gold_%A_%a.out
#SBATCH --error=logs/sent_gold_%A_%a.err
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
R=(L_T5k_valence_s0 L_T5k_valence_s1 L_T5k_valence_s2 L_T5k_arousal_s0 L_T5k_arousal_s1 L_T5k_arousal_s2); N=${R[$SLURM_ARRAY_TASK_ID]}
OUT=results/sentiment/v3/eval/gold_$N.csv
[ -e $OUT ] && { echo "exists -- refusing"; exit 1; }
python src/sentiment/v3/predict_v3.py --set gold --out $OUT --runs $N
