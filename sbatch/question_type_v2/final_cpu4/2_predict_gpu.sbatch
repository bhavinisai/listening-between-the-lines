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
python src/question_type_v2/final_prep/score_v1_baseline.py 
F=results/question_type_v2/final
[ -f $F/pool_predictions.csv ] && { echo exists; exit 1; }
python - <<'PY'
import pandas as pd, hashlib, json
D="results/question_type_v2/"
m=json.load(open(D+"final_prep/prep_manifest.json"))
for k in("inputs","outputs"):
    for n,v in m[k].items(): assert hashlib.sha256(open(v["path"],"rb").read()).hexdigest()==v["sha256"], n
L=["closed","open","leading","personal","professional","challenge"]; P=[f"p_{l}" for l in L]
for n,N in (("test",797),("gold",120)):
    ds=[pd.read_csv(f"{D}final/B1_seed{s}/predictions_{n}.csv").set_index("qid") for s in (42,43,44)]
    assert all(len(d)==N and d.index.is_unique and d[P].notna().all().all() for d in ds)
    e=ds[0][["label"]].copy(); e[P]=sum(d.loc[e.index,P].values for d in ds)/3
    e.reset_index().to_csv(f"{D}final/predictions_{n}_seed_ensemble.csv",index=False)
p=pd.read_csv(D+"pool_host_questions.csv"); assert len(p)==29770 and p.qid.is_unique and p.text.notna().all()
print("integrity ok")
PY
[ -f $F/confusion_true_pred_test.csv ] || python src/question_type_v2/final_prep/make_confusion_table.py --pred $F/predictions_test_seed_ensemble.csv --out $F/confusion_true_pred_test.csv
python src/question_type_v2/predict_v2.py --run_dirs $F/B1_seed42 $F/B1_seed43 $F/B1_seed44 --input results/question_type_v2/pool_host_questions.csv --out $F/pool_predictions.csv --batch_size 128
python - <<'PY'
import pandas as pd, numpy as np
D="results/question_type_v2/"; p=pd.read_csv(D+"pool_host_questions.csv",usecols=["qid"]); o=pd.read_csv(D+"final/pool_predictions.csv")
c=[x for x in o if x.startswith("p_")]
assert list(p.qid)==list(o.qid) and o[c].notna().all().all() and np.allclose(o[c].sum(1),1,atol=1e-4); print("pool ok",len(o))
PY
python -W ignore src/question_type_v2/final_prep/eval_final_qt.py
