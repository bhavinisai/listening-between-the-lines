#!/usr/bin/env python3
"""
Human-gold evaluation of pre-registered v3 candidates (CPU). The 400 human labels are reused development
data, not an independent test set; one annotator; rows 250-399 have a suspected label-alignment problem
(see gold_integrity/GOLD_INTEGRITY.md). Reported for all 400 rows AND separately for sheet rows 0-249 and
250-399 -- no row is excluded from the primary (all-rows) result.

Inputs: results/sentiment/v3/eval/gold_*.csv from predict_v3.py (one or more runs per file).
Candidates = seed ensembles grouped by config name (run name without _s<seed>).
Outputs: results/sentiment/v3/eval/gold_metrics.csv, gold_paired.csv
"""
import glob
import re

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, precision_recall_fscore_support

E = "results/sentiment/v3/eval"
L = {"valence": ["negative", "neutral", "positive"], "arousal": ["low", "medium", "high"]}
RNG = np.random.default_rng(5)


def m(y, p, labs):
    pr, rc, f, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    d = dict(n=len(y), acc=(y == p).mean(), bal_acc=balanced_accuracy_score(y, p),
             macro_f1=f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0),
             weighted_f1=f1_score(y, p, labels=[0, 1, 2], average="weighted", zero_division=0),
             kappa=cohen_kappa_score(y, p, labels=[0, 1, 2]))
    for i, c in enumerate(labs):
        d.update({f"P_{c}": pr[i], f"R_{c}": rc[i], f"F1_{c}": f[i]})
    return d


def main():
    g = pd.read_csv("results/sentiment/gold_sheet_labeled.csv")
    g["row"] = np.arange(len(g))
    host = pd.read_csv("results/sentiment/human_adapt/gold_folds.csv").set_index("gold_id").host
    g["host"] = g.gold_id.map(host)
    preds = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{E}/gold_*.csv")) if "metrics" not in f and "paired" not in f])
    preds["config"] = preds.run.str.replace(r"_s\d+$", "", regex=True)
    cand = {}
    for (c, t), d in preds.groupby(["config", "task"]):
        P = d.groupby("item_id")[["p0", "p1", "p2"]].mean().reindex(g.gold_id).values
        cand[(c, t)] = P
    for t, col, f in (("valence", "valence", "results/sentiment/human_adapt/s0/probs_llm2_valence_gold.csv"),
                      ("arousal", "arousal", "results/sentiment/human_adapt/s0/probs_llm2_arousal_gold.csv")):
        s = pd.read_csv(f).set_index("id")
        cand[("retained_llm2", t)] = s.reindex(g.gold_id)[["p0", "p1", "p2"]].values
    rows, pr = [], []
    blocks = {"all_400": g.row >= 0, "rows_0_249": g.row < 250, "rows_250_399": g.row >= 250}
    for (c, t), P in cand.items():
        y = g[t].map(L[t].index).values
        for b, mask in blocks.items():
            mk = mask.values
            rows.append(dict(config=c, task=t, block=b, **m(y[mk], P[mk].argmax(1), L[t])))
        if c != "retained_llm2":
            Pr = cand[("retained_llm2", t)]
            for b, mask in blocks.items():
                mk = mask.values
                yy, a, r_, hh = y[mk], P[mk].argmax(1), Pr[mk].argmax(1), g.host.values[mk]
                u = np.unique(hh); idx = {h: np.where(hh == h)[0] for h in u}; ds = []
                for _ in range(2000):
                    s_ = np.concatenate([idx[h] for h in RNG.choice(u, len(u))])
                    ds.append(f1_score(yy[s_], a[s_], labels=[0, 1, 2], average="macro", zero_division=0)
                              - f1_score(yy[s_], r_[s_], labels=[0, 1, 2], average="macro", zero_division=0))
                d0 = f1_score(yy, a, labels=[0, 1, 2], average="macro", zero_division=0) - f1_score(yy, r_, labels=[0, 1, 2], average="macro", zero_division=0)
                pr.append(dict(config=c, task=t, block=b, diff_macro_f1=d0, ci_lo=np.percentile(ds, 2.5), ci_hi=np.percentile(ds, 97.5)))
    M = pd.DataFrame(rows); M.to_csv(f"{E}/gold_metrics.csv", index=False)
    Pd = pd.DataFrame(pr); Pd.to_csv(f"{E}/gold_paired.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    cols = ["config", "task", "block", "n", "acc", "bal_acc", "macro_f1", "kappa"] + [c for c in M.columns if c.startswith("F1_") or c.startswith("R_")]
    print(M[cols].round(3).to_string(index=False)); print(Pd.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
