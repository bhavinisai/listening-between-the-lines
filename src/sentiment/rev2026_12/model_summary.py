#!/usr/bin/env python3
"""Consolidated model-evaluation summary from saved v3 outputs with unambiguous names; recomputes headline metrics from saved probabilities."""
import glob, json, os, re
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
V = "results/sentiment/v3"; O = "results/sentiment/rev2026_12"
N = {"new_ensemble": "XLM-R large, revised labels, 5k, 3-seed ensemble (L_T5k; not adopted)", "retained_llm2": "Deployed corpus scorer (models/llm2_*)", "retained_frozen": "October scaling checkpoint (never scored corpus)", "majority_class": "Majority class"}
rows, pr = [], []
for w, ref, sub, lab in (("gold", "human", "all_400", "Human gold, 400"), ("bench", "revised", "all_1206", "Revised BENCH, 1,206"), ("bench", "revised", "random_200", "Revised BENCH, random 200"), ("bench", "original", "relabelled_test_turns", "Original LLM labels, 806 (valence) / 806 (arousal)")):
    m = pd.read_csv(f"{V}/eval_{w}_final/metrics.csv"); m = m[(m.reference == ref) & (m.subset == sub) & m.model.isin(N)]; rows.append(m.assign(evaluation=lab, model_name=m.model.map(N)))
    p = pd.read_csv(f"{V}/eval_{w}_final/paired.csv"); p = p[(p.reference == ref) & (p.subset == sub)]; pr.append(p.assign(evaluation=lab))
d = pd.read_csv(f"{V}/eval/dev_configs.csv"); D = []
for t in ("valence", "arousal"):
    for c, k in ((f"L_T5k_{t}", "new_ensemble"), (f"retained_llm2_{t}", "retained_llm2")):
        r = d[d.config == c].iloc[0]; D.append(dict(task=t, model=k, model_name=N[k], evaluation="Revised DEV, 1,000 (used for model selection; 256 rows in deployed scorer's training set)", n=1000, **{x: r[f"ens_{y}"] for x, y in (("accuracy", "acc"), ("macro_f1", "macro_f1"), ("weighted_f1", "weighted_f1"), ("balanced_accuracy", "bal_acc"), ("kappa", "kappa"), ("log_loss", "log_loss"), ("ece", "ece"))}))
    y = pd.read_csv(f"{V}/large/datasets/dev_{t}.csv").label.value_counts(normalize=True).max(); D.append(dict(task=t, model="majority_class", model_name=N["majority_class"], evaluation="Revised DEV, 1,000 (used for model selection; 256 rows in deployed scorer's training set)", n=1000, accuracy=y, macro_f1=2 * y / (1 + y) / 3, kappa=0.0))
M = pd.concat(rows + [pd.DataFrame(D)]); M.to_csv(f"{O}/model_evaluation_summary.csv", index=False); P = pd.concat(pr); P.to_csv(f"{O}/model_paired_summary.csv", index=False)
cfg, probs = {}, {}
for f in glob.glob(f"{V}/runs/*/config.json"):
    n = os.path.basename(os.path.dirname(f)); j = json.load(open(f)); b = pd.read_csv(j["train_csv"], low_memory=False, usecols=["item_id", "label"]); k = (j["task"], os.path.basename(str(j["base"])), pd.util.hash_pandas_object(b.sort_values("item_id"), index=False).sum(), j["context"], j["loss"], j["sampler"], j["lr"], j["epochs"], j["patience"], j["bs"]); cfg.setdefault(k, []).append(n); probs.setdefault(open(os.path.dirname(f) + "/dev_probs.csv").read(), []).append(n)
out = dict(run_directories=sum(map(len, cfg.values())), names=len({re.sub(r"_s\d+$", "", n) for v in cfg.values() for n in v}), distinct_configurations=len(cfg), unique_results=len(probs), duplicate_groups=[sorted(v) for v in probs.values() if len(v) > 1])
for t, L in (("valence", ["negative", "neutral", "positive"]), ("arousal", ["low", "medium", "high"])):
    g = pd.read_csv("results/sentiment/gold_sheet_labeled.csv").set_index("gold_id"); p = pd.read_csv(f"{V}/eval_gold_final/predictions_{t}.csv", index_col=0).loc[g.index]
    for k in ("new_ensemble", "retained_llm2"):
        f = f1_score(g[t].map(L.index), p[[f"{k}_{c}" for c in L]].values.argmax(1), labels=[0, 1, 2], average="macro"); q = M[(M.task == t) & (M.model == k) & (M.evaluation == "Human gold, 400")].macro_f1.iloc[0]; assert abs(f - q) < 1e-9
    c = json.load(open(f"models/llm2_{t}/config.json")); out[f"deployed_{t}"] = dict(path=f"models/llm2_{t}", architecture=c["architectures"], layers=c["num_hidden_layers"])
m = json.load(open("results/sentiment/llm_ft2/metrics.json")); out["deployed_variants"] = {t: dict(chosen=m[t]["chosen"], n_train=m[t]["n_train"], n_val=m[t]["n_val"]) for t in m}
json.dump(out, open(f"{O}/model_run_counts.json", "w"), indent=1, default=str); print(json.dumps(out, indent=1, default=str)); pd.set_option("display.width", 300); print(M[["evaluation", "task", "model", "accuracy", "macro_f1", "balanced_accuracy", "kappa", "ece"]].round(3).to_string())
