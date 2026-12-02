#!/bin/bash
# Sentiment v3: run a slice of a config list (one line = run_name<TAB>train_v3.py args). Usage:
#   sbatch --array=0-(K-1) --export=ALL,CONFIGS=<tsv>,PER_TASK=<n> run_configs_gpu.sbatch
#SBATCH --job-name=sent_v3_train
#SBATCH --partition=sporc-gpu
#SBATCH --account=convflow
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/sent_v3_train_%A_%a.out
#SBATCH --error=logs/sent_v3_train_%A_%a.err
source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
start=$(( SLURM_ARRAY_TASK_ID * PER_TASK ))
sed -n "$((start+1)),$((start+PER_TASK))p" "$CONFIGS" | while IFS=$'\t' read -r name args; do
  out=results/sentiment/v3/runs/$name
  if [ -f "$out/config.json" ]; then echo "skip $name (done)"; continue; fi
  echo "== $name $(date)"; python -B src/sentiment/v3/train_v3.py $args --out_dir "$out" ${EXTRA_ARGS} || echo "FAILED $name"
  if [ -d "$out/ckpt" ] && [ ! -L "$out/ckpt" ]; then mkdir -p models/v3; rm -rf "models/v3/$name"; mv "$out/ckpt" "models/v3/$name"; ln -s "$PWD/models/v3/$name" "$out/ckpt"; fi
done
