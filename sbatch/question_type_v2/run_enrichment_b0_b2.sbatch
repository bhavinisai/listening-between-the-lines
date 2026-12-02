#!/bin/bash
# Enrichment v1: B0-B2 x seeds {42,43,44}, host-grouped 5-fold CV with the frozen E1 folds.
# Writes only to results/question_type_v2/enrichment_v1/experiments/<EXP>_seed<S>/ .
#SBATCH --job-name=qt_enrich
#SBATCH --partition=sporc-gpu
#SBATCH --account=convflow
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#SBATCH --time=01:30:00
#SBATCH --array=0-8
#SBATCH --output=logs/qt_enrich_%A_%a.out
#SBATCH --error=logs/qt_enrich_%A_%a.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

EXPS=(B0 B1 B2)
SEEDS=(42 43 44)
EXP=${EXPS[$((SLURM_ARRAY_TASK_ID / 3))]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 3))]}
OUT=results/question_type_v2/enrichment_v1/experiments/${EXP}_seed${SEED}
EXTRA=results/question_type_v2/enrichment_v1/data/enrichment_rows.csv

if [ -f "$OUT/metrics.json" ]; then echo "exists: $OUT -- refusing to overwrite"; exit 1; fi
case $EXP in
  B0) ARGS="" ;;
  B1) ARGS="--extra_csv $EXTRA" ;;
  B2) ARGS="--extra_csv $EXTRA --early_stop" ;;
esac
echo "$EXP seed=$SEED args=$ARGS host=$(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python src/question_type_v2/enrichment/train_enriched.py --out_dir "$OUT" --seed "$SEED" $ARGS
