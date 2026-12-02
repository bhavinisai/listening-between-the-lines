#!/bin/bash
# CPU FALLBACK (prepared, NOT submitted): final question-type model, one seed per array task, trained on all
# development data and evaluated ONCE on the sealed test (797) and the gold set (120).
# Requires explicit approval. Submit only via submit_final_cpu.sh, which sets RUN / TRAIN_CSV / EPOCHS.
# Same recipe as the cross-validation runs (train_v2.py fit()): xlm-roberta-base, no context, max_length 128,
# lr 2e-5, batch 16, AdamW wd 0.01, 10% warmup, inverse-frequency class weights, grad clip 1.0.
# Unavoidable CPU change: bf16 autocast is GPU-only, so CPU training runs in float32 (numerically
# different from, not methodologically different to, the GPU cross-validation runs).
#SBATCH --job-name=qt_final_cpu
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/qt_final_cpu_%A_%a.out
#SBATCH --error=logs/qt_final_cpu_%A_%a.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
: "${RUN:?set RUN (e.g. B1)}" "${TRAIN_CSV:?set TRAIN_CSV}" "${EPOCHS:?set EPOCHS}"
SEEDS=(42 43 44)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
OUT=results/question_type_v2/final/${RUN}_seed${SEED}
if [ -f "$OUT/metrics_test.json" ]; then echo "exists: $OUT -- refusing to overwrite"; exit 1; fi
echo "RUN=$RUN SEED=$SEED EPOCHS=$EPOCHS TRAIN_CSV=$TRAIN_CSV threads=$OMP_NUM_THREADS host=$(hostname)"
python src/question_type_v2/train_v2.py --mode final \
  --train_csv "$TRAIN_CSV" \
  --eval_csv test=results/question_type_v2/final_prep/test_llm_usable.csv gold=results/question_type_v2/gold.csv \
  --out_dir "$OUT" --model xlm-roberta-base --context none --max_length 128 --lr 2e-5 \
  --epochs "$EPOCHS" --batch_size 16 --class_weighted --seed "$SEED" --save_model
