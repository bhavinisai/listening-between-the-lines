#!/bin/bash
# Enrichment v1: B0-B2 comparative analysis + model figures (CPU; saved OOF predictions only).
# Submitted with --dependency=afterok:22178741 (runs only if all nine B0-B2 tasks succeed).
#SBATCH --job-name=qt_enrich_analysis
#SBATCH --partition=sporc-cpu
#SBATCH --account=convflow
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/qt_enrich_analysis_%j.out
#SBATCH --error=logs/qt_enrich_analysis_%j.err
source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
set -e
if [ -f results/question_type_v2/enrichment_v1/analysis/per_seed.csv ]; then echo "analysis exists -- refusing"; exit 1; fi
python src/question_type_v2/enrichment/analyze_b0_b2.py
python src/question_type_v2/enrichment/make_enrichment_figures.py --part models
