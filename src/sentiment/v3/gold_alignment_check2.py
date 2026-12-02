#!/usr/bin/env python3
"""Localise a possible row shift in the human gold sheet (integrity audit; no tuning).
For each row, which neighbouring row's independent labels does the human label match? Three independent
sources: earlier LLM v1 labels, retained-scorer predictions, zero-shot scorer (sign of zs_valence, +/-0.33).
Also tests whether human labels match the corpus PREVIOUS or NEXT turn of each gold turn (labeling the
context turn by mistake)."""
import json
import numpy as np
import pandas as pd
S = "results/sentiment"; VAL = ["negative", "neutral", "positive"]; KEY = ["episode_id", "turn_idx"]
g = pd.read_csv(f"{S}/gold_sheet_labeled.csv")
v1 = pd.read_csv(f"{S}/llm_vs_human_gold.csv").set_index("gold_id")
s0 = pd.read_csv(f"{S}/human_adapt/s0/probs_llm2_valence_gold.csv").set_index("id")
ts = pd.read_csv(f"{S}/turn_scores_llm2.csv", usecols=KEY + ["ft_neg", "ft_neu", "ft_pos", "zs_valence"])
ts["m"] = np.array(VAL)[ts[["ft_neg", "ft_neu", "ft_pos"]].values.argmax(1)]
ts["z"] = np.where(ts.zs_valence > 0.33, "positive", np.where(ts.zs_valence < -0.33, "negative", "neutral"))
tsi = ts.set_index(KEY)
g["v1"] = g.gold_id.map(v1.valence_l)
g["s0"] = g.gold_id.map(pd.Series(np.array(VAL)[s0[["p0", "p1", "p2"]].values.argmax(1)], index=s0.index))
g["zs"] = [tsi.z.get((e, t), np.nan) for e, t in zip(g.episode_id, g.turn_idx)]
for d, name in ((-1, "prev"), (1, "next")):
    g[f"m_{name}turn"] = [tsi.m.get((e, t + d), np.nan) for e, t in zip(g.episode_id, g.turn_idx)]
    g[f"z_{name}turn"] = [tsi.z.get((e, t + d), np.nan) for e, t in zip(g.episode_id, g.turn_idx)]
h = g.valence.values
n = len(g)
def agree_at(src, k, idx):
    j = idx + k; ok = (j >= 0) & (j < n)
    return float((h[idx[ok]] == g[src].values[j[ok]]).mean())
W = 40; rows = []
for start in range(0, n - W + 1, 10):
    idx = np.arange(start, start + W)
    r = dict(rows=f"{start}-{start+W-1}", dyads=",".join(sorted(g.dyad.iloc[idx].unique())))
    for src in ("v1", "s0", "zs"):
        for k in (-1, 0, 1, 2):
            r[f"{src}@{k:+d}"] = agree_at(src, k, idx)
    rows.append(r)
win = pd.DataFrame(rows)
ctx = {}
for name in ("prev", "next"):
    for src in ("m", "z"):
        c = g[f"{src}_{name}turn"]
        ok = c.notna()
        ctx[f"human_vs_{src}_{name}turn"] = float((h[ok] == c[ok]).mean())
ctx["human_vs_m_same_turn"] = float((g.valence == g.s0).mean())
ctx["human_vs_z_same_turn"] = float((g.valence == g.zs).mean())
# per-row best explanation in rows 250-399 vs 0-249
for lo, hi in ((0, 250), (250, 400)):
    idx = np.arange(lo, hi)
    ctx[f"rows_{lo}_{hi}"] = {f"{src}@{k:+d}": agree_at(src, k, idx) for src in ("v1", "s0", "zs") for k in (-2, -1, 0, 1, 2)}
    ctx[f"rows_{lo}_{hi}_dyads"] = g.dyad.iloc[idx].value_counts().to_dict()
win.to_csv(f"{S}/v3/error_analysis/gold_alignment_windows.csv", index=False)
json.dump(ctx, open(f"{S}/v3/error_analysis/gold_alignment_check2.json", "w"), indent=1)
pd.set_option("display.width", 250); print(json.dumps(ctx, indent=1)); print(win.round(2).to_string(index=False))
