#!/bin/bash
# CPU (prepared, NOT submitted): final guest-gender / host-gender analysis and figures from the final
# pool predictions. Runs after 2_predict_pool_cpu.sbatch (afterok). Never writes into results/figures/question_type/.
#SBATCH --job-name=qt_gender_cpu
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/qt_gender_cpu_%j.out
#SBATCH --error=logs/qt_gender_cpu_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
F=results/question_type_v2/final
if [ -f "$F/gender_analysis/gee_main.csv" ]; then echo "exists -- refusing to overwrite"; exit 1; fi
set -e
python src/question_type_v2/gender_analysis.py --pred $F/pool_predictions.csv \
  --confusion $F/confusion_true_pred_test.csv --out_dir $F/gender_analysis
python src/question_type_v2/make_gender_figures.py --analysis_dir $F/gender_analysis --fig_dir $F/figures
