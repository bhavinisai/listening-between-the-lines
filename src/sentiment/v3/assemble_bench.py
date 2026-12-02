#!/usr/bin/env python3
"""Assemble the BENCH evaluation set from resolved/BENCH.csv (no model predictions read); integrity, leakage and
near-duplicate checks; adjudicator-preference audit for every set. Output: results/sentiment/v3/eval_bench/."""
import json, re
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
B = "results/sentiment/v3/large"; O = "results/sentiment/v3/eval_bench"
m = pd.read_csv(f"{B}/manifest.csv", low_memory=False).set_index("item_id"); r = pd.read_csv(f"{B}/resolved/BENCH.csv").set_index("item_id")
b = m[m.set == "BENCH"]
c = dict(n_manifest=len(b), n_resolved=len(r), ids_equal=set(b.index) == set(r.index), unique=bool(r.index.is_unique), complete=int(r.complete.sum()),
         unresolved_valence=int((r.valence == "unresolved").sum()), unresolved_arousal=int((r.arousal == "unresolved").sum()))
ch = pd.concat([pd.read_csv(f"{B}/chunks/BENCH/chunk_{i:03d}.csv", dtype=str) for i in range(9)]).set_index("item_id")
c["annotated_text_equals_manifest"] = bool((ch.text == b.text.reindex(ch.index)).all())
tr = pd.read_csv(f"{B}/datasets/train_T5k_valence_revised.csv", low_memory=False); dv = pd.read_csv(f"{B}/datasets/dev_valence.csv", low_memory=False)
n = lambda s: s.astype(str).str.lower().str.replace(r"[^\w ]", "", regex=True).str.split().str.join(" ")
lab = pd.read_csv("results/sentiment/llm_ft2/labels_majority_split.csv"); sc = pd.read_csv("results/sentiment/llm_labels3/scaling_train_sets.csv") if __import__("os").path.exists("results/sentiment/llm_labels3/scaling_train_sets.csv") else None
for k, d in (("train_T5k", tr), ("dev", dv), ("retained_orig_train_val", lab[lab.split != "test"])) + ((("scaling_train", sc),) if sc is not None else ()):
    if "episode_id" in d: c[f"episode_overlap_{k}"] = int(b.episode_id.isin(d.episode_id).sum())
    if "text" in d: c[f"exact_text_overlap_{k}"] = int(n(b.text).isin(n(d.text)).sum())
    if "host" in d: c[f"host_overlap_rows_{k}"] = int(b.host.isin(d.host).sum())
v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True); X = v.fit_transform(tr.text.astype(str)); Y = v.transform(b.text.astype(str))
mx = np.asarray((Y @ X.T).max(1).todense()).ravel()
c["tfidf_cos_to_train_ge_0.9"] = int((mx >= .9).sum()); c["tfidf_cos_ge_0.8"] = int((mx >= .8).sum()); c["max_cos_train_dev_embedding_col_mean"] = float(pd.to_numeric(b.max_cos_eval, errors="coerce").max())
d = b.join(r[[x for x in r if x not in b.columns]], how="inner"); d["tfidf_max_cos_train"] = mx
d.to_csv(f"{O}/bench_final.csv")
au = []
for s in ("DEV", "T2k", "T5k", "BENCH"):
    q = pd.read_csv(f"{B}/resolved/{s}.csv")
    for t in ("valence", "arousal"):
        e = q[~q[f"{t}_agree"]]
        au.append(dict(set=s, task=t, n=len(q), agreement=float(q[f"{t}_agree"].mean()), n_disagree=len(e), chose_A_sonnet=int((e[f"{t}_adj"] == e[f"{t}_A"]).sum()),
                       chose_B_opus=int((e[f"{t}_adj"] == e[f"{t}_B"]).sum()), third=int((~e[f"{t}_adj"].isin(["unresolved"]) & (e[f"{t}_adj"] != e[f"{t}_A"]) & (e[f"{t}_adj"] != e[f"{t}_B"])).sum())))
from sklearn.metrics import cohen_kappa_score
for a in au:
    q = pd.read_csv(f"{B}/resolved/{a['set']}.csv"); a["kappa"] = cohen_kappa_score(q[a["task"] + "_A"], q[a["task"] + "_B"])
au = pd.DataFrame(au); au.to_csv(f"{O}/adjudication_audit.csv", index=False)
c["dist_valence"] = r.valence.value_counts().to_dict(); c["dist_arousal"] = r.arousal.value_counts().to_dict(); c["hosts"] = b.host.value_counts().to_dict(); c["episodes"] = int(b.episode_id.nunique())
json.dump(c, open(f"{O}/bench_checks.json", "w"), indent=1, default=str); print(json.dumps(c, indent=1, default=str)); print(au.round(3).to_string())
