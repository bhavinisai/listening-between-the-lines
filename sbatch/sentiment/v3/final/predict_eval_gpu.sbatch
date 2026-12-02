#!/bin/bash
#SBATCH --partition=sporc-gpu
#SBATCH --account=convflow
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:25:00
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate py311
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
python -c "import torch; assert torch.cuda.is_available()"
O=results/sentiment/v3/eval
for N in L_T5k_valence_s0 L_T5k_valence_s1 L_T5k_valence_s2 L_T5k_arousal_s0 L_T5k_arousal_s1 L_T5k_arousal_s2; do
  [ -e $O/gold_$N.csv ] || python src/sentiment/v3/predict_v3.py --set gold --out $O/gold_$N.csv --runs $N
  [ -e results/sentiment/v3/eval_bench/probs_$N.csv ] || python src/sentiment/v3/predict_bench.py $N
done
for N in valence_1783_seed2 arousal_5000_seed2; do [ -e results/sentiment/v3/eval_bench/probs_$N.csv ] || python src/sentiment/v3/predict_bench.py $N; done
python -W ignore src/sentiment/v3/eval_final.py gold
python -W ignore src/sentiment/v3/eval_final.py bench
