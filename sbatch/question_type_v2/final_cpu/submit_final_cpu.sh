#!/bin/bash
# CPU FALLBACK driver (prepared, NOT run). Submits the three-step chain with afterok dependencies.
# Run ONLY after the final model is approved:
#   RUN=B1 TRAIN_CSV=results/question_type_v2/final_prep/train_dev_plus_enrichment.csv EPOCHS=5 \
#     bash sbatch/question_type_v2/final_cpu/submit_final_cpu.sh
# RUN=B0 -> TRAIN_CSV=results/question_type_v2/train_dev.csv, EPOCHS=5
# RUN=B1 -> TRAIN_CSV=.../final_prep/train_dev_plus_enrichment.csv, EPOCHS=5
# RUN=B2 -> same CSV, EPOCHS from: python src/question_type_v2/final_prep/select_final_epochs.py
set -euo pipefail
: "${RUN:?}" "${TRAIN_CSV:?}" "${EPOCHS:?}"
cd "$(dirname "$0")/../../.."
[ -e results/question_type_v2/final ] && { echo "results/question_type_v2/final exists -- refusing"; exit 1; }
D=sbatch/question_type_v2/final_cpu
j1=$(sbatch --parsable --export=ALL,RUN=$RUN,TRAIN_CSV=$TRAIN_CSV,EPOCHS=$EPOCHS $D/1_final_train_eval_cpu.sbatch)
j2=$(sbatch --parsable --dependency=afterok:$j1 --export=ALL,RUN=$RUN $D/2_predict_pool_cpu.sbatch)
j3=$(sbatch --parsable --dependency=afterok:$j2 $D/3_gender_analysis_cpu.sbatch)
echo "train/eval $j1 (array 0-2) -> predict $j2 -> gender analysis $j3"
