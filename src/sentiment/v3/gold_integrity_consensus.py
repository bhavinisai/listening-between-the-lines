#!/usr/bin/env python3
"""Gold-sheet integrity with blind LLM consensus labels for all 400 rows (P3a; Sonnet + Opus; annotators
never saw human labels). For each row and offset k, does the human label of row i equal the consensus label
of row i+k? Segment-level offsets, change points, and per-ID evidence. Integrity audit only: nothing is shifted."""
import glob, json, os
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
V3 = "results/sentiment/v3"; VAL = ["negative", "neutral", "positive"]
g = pd.read_csv("results/sentiment/gold_sheet_labeled.csv"); g["row"] = np.arange(len(g))
lab = []
for part, pre in (("gold_dev", "P3a"), ("gold_heldout", "P3a")):
    key = pd.read_csv(f"{V3}/{part}/key.csv")
    for m in ("sonnet", "opus"):
        fs = sorted(glob.glob(f"{V3}/{part}/labels/{pre}_{m}/chunk_*.csv"))
        x = pd.concat([pd.read_csv(f) for f in fs]).merge(key, on="item_id")
        lab.append(x[["gold_id", "valence", "arousal"]].assign(model=m))
L = pd.concat(lab).pivot_table(index="gold_id", columns="model", values=["valence", "arousal"], aggfunc="first")
L.columns = [f"{a}_{b}" for a, b in L.columns]
g = g.merge(L, left_on="gold_id", right_index=True, how="left")
g["cons"] = np.where(g.valence_sonnet == g.valence_opus, g.valence_sonnet, np.nan)
g["cons_aro"] = np.where(g.arousal_sonnet == g.arousal_opus, g.arousal_sonnet, np.nan)
n = len(g); H = g.valence.values; C = g.cons.values
def agree(lo, hi, k, col="cons", hcol="valence"):
    i = np.arange(lo, hi); j = i + k; ok = (j >= 0) & (j < n)
    c = g[col].values[j[ok]]; h = g[hcol].values[i[ok]]; m = pd.notna(c)
    return float((h[m] == c[m]).mean()), int(m.sum()), float(cohen_kappa_score(h[m], c[m])) if m.sum() > 5 else np.nan
rows = []
for lo in range(0, n, 25):
    r = dict(rows=f"{lo}-{lo+24}")
    for k in (-2, -1, 0, 1, 2, 3):
        a, m, kap = agree(lo, lo + 25, k); r[f"agree@{k:+d}"] = a; r[f"kappa@{k:+d}"] = kap
    rows.append(r)
blk = pd.DataFrame(rows)
# change-point search: offset 0 before p, offset k after p (k in 1..3), maximise consensus matches
best = []
for k in (1, 2, 3):
    for p in range(0, n - 5):
        s = sum(agree(0, p, 0)[0] * agree(0, p, 0)[1] for _ in [0]) if p > 0 else 0
        a1, m1, _ = agree(p, n, k); a0, m0, _ = agree(0, p, 0) if p > 0 else (0, 0, 0)
        best.append(dict(k=k, p=p, matches=a0 * m0 + a1 * m1, n=m0 + m1))
B = pd.DataFrame(best); B["rate"] = B.matches / B.n
null = dict(matches=agree(0, n, 0)[0] * agree(0, n, 0)[1], n=agree(0, n, 0)[1])
top = B.sort_values("matches", ascending=False).head(10)
# permutation baseline for the best change-point gain (shuffle human labels within 50-row blocks)
rng = np.random.default_rng(0); gains = []
obs_gain = top.matches.iloc[0] - null["matches"]
Hs = H.copy()
for it in range(200):
    perm = np.concatenate([rng.permutation(np.arange(b, min(b + 50, n))) for b in range(0, n, 50)])
    g["valence"] = H[perm]
    base = agree(0, n, 0)[0] * agree(0, n, 0)[1]
    bestm = max(agree(0, p, 0)[0] * agree(0, p, 0)[1] * (p > 0) + agree(p, n, k)[0] * agree(p, n, k)[1]
                for k in (1, 2) for p in range(0, n - 5, 10))
    gains.append(bestm - base)
g["valence"] = H
out = dict(consensus_rows=int(pd.notna(C).sum()), full_offsets={f"{k:+d}": agree(0, n, k) for k in (-2, -1, 0, 1, 2, 3)},
           first250={f"{k:+d}": agree(0, 250, k) for k in (-1, 0, 1, 2)}, last150={f"{k:+d}": agree(250, n, k) for k in (-1, 0, 1, 2, 3)},
           arousal_last150={f"{k:+d}": agree(250, n, k, "cons_aro", "arousal") for k in (-1, 0, 1, 2)},
           best_changepoints=top.to_dict("records"), observed_gain=float(obs_gain), perm_gain_p95=float(np.percentile(gains, 95)),
           perm_p=float((np.array(gains) >= obs_gain).mean()),
           human_neutral_share={"rows_0_249": float((H[:250] == "neutral").mean()), "rows_250_399": float((H[250:] == "neutral").mean())},
           consensus_neutral_share={"rows_0_249": float((g.cons[:250] == "neutral").mean()), "rows_250_399": float((g.cons[250:] == "neutral").mean())})
os.makedirs(f"{V3}/gold_integrity", exist_ok=True)
blk.to_csv(f"{V3}/gold_integrity/consensus_offsets_by_block.csv", index=False)
g[["gold_id", "row", "valence", "arousal", "valence_sonnet", "valence_opus", "cons", "arousal_sonnet", "arousal_opus"]].to_csv(f"{V3}/gold_integrity/row_evidence.csv", index=False)
json.dump(out, open(f"{V3}/gold_integrity/consensus_summary.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str)); print(blk.round(2).to_string(index=False))
