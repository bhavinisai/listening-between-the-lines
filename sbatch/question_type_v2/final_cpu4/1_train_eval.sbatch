#!/bin/bash
# Final question-type model (B1: enriched 3,509 rows, 5 epochs), one seed per array task, CPU float32.
# A smoke test (development rows only) must pass before the sealed test / gold sets are read.
#SBATCH --job-name=qt_final
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/qt_final_%A_%a.out
#SBATCH --error=logs/qt_final_%A_%a.err
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
SEEDS=(42 43 44); SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
TR=results/question_type_v2/final_prep/train_dev_plus_enrichment.csv
OUT=results/question_type_v2/final/B1_seed${SEED}
source sbatch/question_type_v2/final_cpu4/claim.sh cpu
mkdir "$OUT" || { echo "exists: $OUT -- refusing"; exit 1; }
SM=logs/qt_final_smoke_${SLURM_ARRAY_JOB_ID}_${SEED}; mkdir -p $SM
python - "$TR" "$SM" <<'PY'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1]).sample(96, random_state=1)
d.iloc[:64].to_csv(sys.argv[2] + "/tr.csv", index=False); d.iloc[64:].to_csv(sys.argv[2] + "/ev.csv", index=False)
PY
python src/question_type_v2/train_v2.py --mode final --train_csv $SM/tr.csv --eval_csv smoke=$SM/ev.csv --out_dir $SM \
  --epochs 1 --class_weighted --seed $SEED --save_model
test -f $SM/metrics_smoke.json && test -f $SM/model/config.json && rm -rf $SM/model
echo "smoke ok $(date)"
python src/question_type_v2/train_v2.py --mode final --train_csv "$TR" \
  --eval_csv test=results/question_type_v2/final_prep/test_llm_usable.csv gold=results/question_type_v2/gold.csv \
  --out_dir "$OUT" --model xlm-roberta-base --context none --max_length 128 --lr 2e-5 --epochs 5 --batch_size 16 \
  --class_weighted --seed "$SEED" --save_model
echo "done $(date)"
