#!/usr/bin/env python3
"""Gold-dev agreement split by gold-sheet row block (rows 0-249 aligned; 250-399 suspected row shift)."""
import glob, os
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score
B = "results/sentiment/v3/gold_dev"; VAL = ["negative", "neutral", "positive"]
key = pd.read_csv(f"{B}/key.csv"); g = pd.read_csv("results/sentiment/gold_sheet_labeled.csv")
g["row"] = np.arange(len(g)); d = key.merge(g[["gold_id", "row", "valence"]], on="gold_id").set_index("item_id")
v1 = pd.read_csv("results/sentiment/llm_vs_human_gold.csv").set_index("gold_id").valence_l
s0 = pd.read_csv("results/sentiment/human_adapt/s0/probs_llm2_valence_gold.csv").set_index("id")
d["v1"] = d.gold_id.map(v1); d["S0"] = d.gold_id.map(pd.Series(np.array(VAL)[s0[["p0","p1","p2"]].values.argmax(1)], index=s0.index))
runs = {}
for r in sorted(x for x in glob.glob(f"{B}/labels/*") if os.path.isdir(x)):
    x = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{r}/chunk_*.csv"))]).set_index("item_id")
    d[os.path.basename(r)] = x.valence.str.strip().str.lower()
llm = [c for c in d.columns if c.startswith("P3")]
d["P3_majority4"] = d[llm].mode(axis=1)[0]
rows = []
for blk, m in (("rows_0_249", d.row < 250), ("rows_250_399", d.row >= 250), ("all", d.row >= 0)):
    for src in llm + ["P3_majority4", "v1", "S0"]:
        dd = d[m]
        rows.append(dict(block=blk, source=src, n=int(m.sum()), acc=(dd.valence == dd[src]).mean(),
                         macro_f1=f1_score(dd.valence, dd[src], labels=VAL, average="macro", zero_division=0),
                         kappa=cohen_kappa_score(dd.valence, dd[src], labels=VAL)))
    rows.append(dict(block=blk, source="sonnet_vs_opus_P3a", n=int(m.sum()), acc=(d[m].P3a_sonnet == d[m].P3a_opus).mean(),
                     kappa=cohen_kappa_score(d[m].P3a_sonnet, d[m].P3a_opus, labels=VAL)))
out = pd.DataFrame(rows); out.to_csv(f"{B}/agreement_by_sheet_block.csv", index=False); print(out.round(3).to_string(index=False))
