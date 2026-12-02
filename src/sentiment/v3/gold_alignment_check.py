#!/usr/bin/env python3
"""Data-integrity check of the human gold sheet: are the hand labels aligned with their rows?
Agreement between the human label of row i and independent labels (earlier LLM v1 labels, retained-scorer
predictions) of row i+k, for offsets k = -5..5, in the sheet's own order. A misalignment would show as a
peak at k != 0. Also checks whether the unlabeled and labeled sheets have identical text/order."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
S = "results/sentiment"
VAL = ["negative", "neutral", "positive"]
g = pd.read_csv(f"{S}/gold_sheet_labeled.csv")
u = pd.read_csv(f"{S}/gold_sheet.csv")
v1 = pd.read_csv(f"{S}/llm_vs_human_gold.csv").set_index("gold_id")
s0 = pd.read_csv(f"{S}/human_adapt/s0/probs_llm2_valence_gold.csv").set_index("id")
g["v1"] = g.gold_id.map(v1.valence_l)
g["s0"] = g.gold_id.map(pd.Series(np.array(VAL)[s0[["p0", "p1", "p2"]].values.argmax(1)], index=s0.index))
out = dict(same_ids_and_order=bool((u.gold_id.values == g.gold_id.values).all()),
           same_text=bool((u.text.astype(str).values == g.text.astype(str).values).all()),
           text_with_newlines=int(g.text.astype(str).str.contains("\n").sum()),
           prev_with_newlines=int(g.prev_text.astype(str).str.contains("\n").sum()))
rows = []
for k in range(-5, 6):
    h = g.valence.values
    for src in ("v1", "s0"):
        o = np.roll(g[src].values, -k)
        m = np.ones(len(g), bool)
        if k > 0: m[-k:] = False
        if k < 0: m[:-k] = False
        rows.append(dict(offset=k, source=src, n=int(m.sum()), agree=float((h[m] == o[m]).mean()),
                         kappa=float(cohen_kappa_score(h[m], o[m], labels=VAL))))
    # same check for arousal-free LLM v1 vs model (control: should peak at 0)
r = pd.DataFrame(rows)
# per-block check: in blocks of 50 rows, which offset maximises agreement with v1?
blocks = []
for b in range(0, len(g), 50):
    best = []
    for k in range(-3, 4):
        idx = np.arange(b, min(b + 50, len(g)))
        j = idx + k
        ok = (j >= 0) & (j < len(g))
        best.append((float((g.valence.values[idx[ok]] == g.v1.values[j[ok]]).mean()), k))
    blocks.append(dict(rows=f"{b}-{b+49}", agree_at_0=[a for a, k in best if k == 0][0], best_offset=max(best)[1], best_agree=max(best)[0]))
out["offsets"] = r.to_dict("records"); out["blocks"] = blocks
json.dump(out, open(f"{S}/v3/error_analysis/gold_alignment_check.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "offsets"}, indent=1)); print(r.round(3).to_string(index=False))
