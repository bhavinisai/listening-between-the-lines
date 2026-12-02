#!/usr/bin/env python3
"""Does arousal 'mirroring' reflect shared model input? Uses three saved arousal columns: retained (previous turn in the input), llm_first
(no context, models/llm_arousal_cardiff) and the emotion proxy (no context). No inference is run."""
import os, sys, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import run_analysis as ra, events as E
from inference import LinCluster
from sklearn.metrics import f1_score, cohen_kappa_score, accuracy_score
S, O = ra.S, ra.O; d = ra.load("retained"); K = ra.KEY
f = pd.read_csv(f"{S}/turn_scores_llm.csv", low_memory=False); e = pd.read_csv(f"{S}/turn_scores.csv", usecols=K + ["arousal"], low_memory=False)
d = d.merge(f[K + ["arousal", "ar_low", "ar_med", "ar_high"]].rename(columns={"arousal": "nc", "ar_low": "l0", "ar_med": "l1", "ar_high": "l2"}), on=K, validate="one_to_one").merge(e.rename(columns={"arousal": "emo"}), on=K, validate="one_to_one")
t = E.transitions(d); g = d.sort_values(K).groupby("episode_id"); t = t.sort_values(K)
for c in ("nc", "emo"): t["p_" + c] = t.set_index(K).index.map(d.assign(turn_idx=d.turn_idx + 1).set_index(K)[c])
t["p_ret"] = t.prev_arousal; t["ret"] = t.arousal; X = t[(t.kind == "cross") & (t.dyad != "MALE->UNKNOWN")].copy(); assert not X[["p_nc", "p_emo"]].isna().any().any()
z = lambda a: (a - a.mean()) / a.std(); rows = []
for role in ("GUEST", "HOST"):
    q = X[X.role == role].copy()
    for c in ("ret", "nc", "emo", "p_ret", "p_nc", "p_emo"): q[c] = z(q[c])
    fe = pd.factorize(q.host)[0]
    for y, x, Z, l in (("ret", "p_ret", [], "context model: current on previous"), ("nc", "p_nc", [], "context-free LLM model: current on previous"), ("emo", "p_emo", [], "context-free emotion proxy: current on previous"),
                       ("ret", "p_nc", ["nc"], "context model on previous context-free score, given own context-free score"), ("ret", "p_emo", ["emo"], "context model on previous emotion proxy, given own emotion proxy"), ("nc", "p_emo", ["emo"], "context-free LLM model on previous emotion proxy, given own emotion proxy")):
        m = LinCluster(q[y].values, q[x].values, q[Z].values if Z else np.zeros((len(q), 0)), q.host.values, fe); rows.append(dict(role=role, model=l, std_slope=m.beta[0] / m.scale, p_wild=m.p_boot(), ci_lo=m.ci_boot()[0], ci_hi=m.ci_boot()[1], n=m.n))
R = pd.DataFrame(rows); R.to_csv(f"{O}/arousal_context_check.csv", index=False); print(R.round(4).to_string())
A = ["low", "medium", "high"]; G = pd.read_csv(f"{S}/gold_sheet_labeled.csv"); b = pd.read_csv(f"{S}/v3/eval_bench/bench_final.csv", low_memory=False); ev = []
tr = set(pd.read_csv(f"{S}/llm_labels/sample_meta.csv").episode_id)
for n, r in (("human gold", G), ("BENCH revised", b)):
    m = r[K + ["arousal"]].rename(columns={"arousal": "y"}).merge(d, on=K); y = m.y.map(A.index).values; assert len(m) == len(r)
    for k, c in (("retained (context)", ["ar_low", "ar_med", "ar_high"]), ("llm_first (no context)", ["l0", "l1", "l2"])):
        p = m[c].values.argmax(1); ev.append(dict(evaluation=n, model=k, n=len(m), acc=accuracy_score(y, p), macro_f1=f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0), kappa=cohen_kappa_score(y, p), episodes_in_llm_first_training=int(m.episode_id.isin(tr).sum())))
V = pd.DataFrame(ev); V.to_csv(f"{O}/arousal_context_free_checkpoint_evaluation.csv", index=False); print(V.round(3).to_string())
