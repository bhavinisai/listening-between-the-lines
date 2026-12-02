#!/bin/bash
#SBATCH --job-name=qt_gender
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=01:30:00
#SBATCH --output=logs/qt_gender_%j.out
#SBATCH --error=logs/qt_gender_%j.err
source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
F=results/question_type_v2/final
[ -f "$F/gender_analysis/gee_main.csv" ] && { echo exists; exit 1; }
python src/question_type_v2/gender_analysis.py --pred $F/pool_predictions.csv --confusion $F/confusion_true_pred_test.csv --out_dir $F/gender_analysis
