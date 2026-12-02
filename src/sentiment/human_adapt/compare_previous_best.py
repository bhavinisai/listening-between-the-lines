#!/usr/bin/env python3
"""
Paired comparison of every human-adaptation model against the historical best human-gold
valence model (first LLM-trained cardiff model, macro-F1 0.464; its saved gold predictions),
on the same frozen host-grouped folds. Host-cluster (primary) and episode-cluster bootstrap,
2,000 resamples, same seed as analyze.py. Reads saved predictions only.

Output: results/sentiment/human_adapt/analysis/vs_previous_best.csv
"""

import glob
import os

import numpy as np
import pandas as pd

H = "results/sentiment/human_adapt"
V = ["negative", "neutral", "positive"]
REF = "baseline_first_llm_cardiff"


def f1s(y, p):
    cm = np.bincount(3 * y + p, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(float); den = cm.sum(0) + cm.sum(1)
    return np.divide(2 * tp, den, out=np.zeros(3), where=den > 0)


def main():
    out = f"{H}/analysis/vs_previous_best.csv"
    if os.path.exists(out):
        raise SystemExit("exists -- refusing to overwrite")
    gf = pd.read_csv(f"{H}/gold_folds.csv")

    def load(n):
        d = pd.read_csv(f"{H}/adapt/oof_{n}.csv").set_index("id").loc[gf.gold_id]
        return d.label.map({v: i for i, v in enumerate(V)}).values, d[["p0", "p1", "p2"]].values.argmax(1)

    y, ref = load(REF)
    names = [os.path.basename(f)[4:-4] for f in sorted(glob.glob(f"{H}/adapt/oof_*.csv"))]
    rows = []
    for grp in ("host", "episode_id"):
        rng = np.random.default_rng(2026)
        g = gf[grp].values; ug = np.unique(g); ix = {k: np.where(g == k)[0] for k in ug}
        B = [np.concatenate([ix[k] for k in rng.choice(ug, len(ug))]) for _ in range(2000)]
        for n in names:
            if n == REF:
                continue
            _, p = load(n)
            d = f1s(y, p).mean() - f1s(y, ref).mean()
            bs = np.array([f1s(y[i], p[i]).mean() - f1s(y[i], ref[i]).mean() for i in B])
            rows.append(dict(model=n, reference=REF, cluster=grp.replace("_id", ""), macro_f1=f1s(y, p).mean(),
                             diff_macro_f1=d, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                             diff_negative_f1=f1s(y, p)[0] - f1s(y, ref)[0]))
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
