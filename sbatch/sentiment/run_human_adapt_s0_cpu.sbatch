#!/bin/bash
# Human adaptation, S0: score existing sentiment checkpoints on gold / LLM test / LLM val (CPU only, no training).
#SBATCH --job-name=sent_s0_cpu
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/sent_s0_cpu_%j.out
#SBATCH --error=logs/sent_s0_cpu_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
OUT=results/sentiment/human_adapt/s0
if [ -f "$OUT/s0_log.json" ]; then echo "exists: $OUT -- refusing to overwrite"; exit 1; fi
python src/sentiment/human_adapt/s0_score.py --out $OUT
