#!/bin/bash
# CPU FALLBACK (prepared, NOT submitted): label all 29,770 host questions with the final seed ensemble
# (probabilities averaged over the three seed models) and build the held-out true,pred table for
# gender_analysis S4. Runs after 1_final_train_eval_cpu.sbatch (afterok dependency set by submit_final_cpu.sh).
#SBATCH --job-name=qt_predict_cpu
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/qt_predict_cpu_%j.out
#SBATCH --error=logs/qt_predict_cpu_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
: "${RUN:?set RUN}"
F=results/question_type_v2/final
if [ -f "$F/pool_predictions.csv" ]; then echo "exists -- refusing to overwrite"; exit 1; fi
set -e
python src/question_type_v2/predict_v2.py --run_dirs $F/${RUN}_seed42 $F/${RUN}_seed43 $F/${RUN}_seed44 \
  --input results/question_type_v2/pool_host_questions.csv --out $F/pool_predictions.csv --batch_size 128
# seed-ensemble held-out predictions -> true,pred (gender_analysis S4); one row per test question
python - <<'PY'
import pandas as pd
F="results/question_type_v2/final"; R=__import__("os").environ["RUN"]
L=["closed","open","leading","personal","professional","challenge"]; P=[f"p_{l}" for l in L]
ds=[pd.read_csv(f"{F}/{R}_seed{s}/predictions_test.csv").set_index("qid") for s in (42,43,44)]
e=ds[0][["label"]].copy(); e[P]=sum(d.loc[e.index,P].values for d in ds)/3
e.reset_index().to_csv(f"{F}/predictions_test_seed_ensemble.csv", index=False)
PY
python src/question_type_v2/final_prep/make_confusion_table.py --pred $F/predictions_test_seed_ensemble.csv \
  --out $F/confusion_true_pred_test.csv
