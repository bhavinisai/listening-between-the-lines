#!/usr/bin/env python3
"""Valid replacement for the invalid permutation test in v3/gold_integrity_consensus.py (p = 0.0 from a NaN null). Human labels are never modified.
test1: is agreement homogeneous along the sheet? max over change points 50..350 of |standardised difference in agreement rate|; null = joint row permutation.
test2: does any non-zero offset align rows 250-399? max kappa over offsets -3..3 (non-zero); null = permute human labels inside rows 250-399.
Rows without a two-model consensus are excluded explicitly (count reported). Boundary 250 is post hoc; test1 accounts for searching over boundaries, the fixed-250 contrast does not."""
import hashlib, json
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score as ck, f1_score
O = "results/sentiment/rev2026_12"; VAL = ["negative", "neutral", "positive"]; R = 5000
g = pd.read_csv("results/sentiment/gold_sheet_labeled.csv"); u = pd.read_csv("results/sentiment/gold_sheet.csv"); t = pd.read_csv("results/sentiment/sentiment_turns.csv", low_memory=False, usecols=["episode_id", "turn_idx", "text"])
ev = pd.read_csv("results/sentiment/v3/gold_integrity/row_evidence.csv").set_index("gold_id").loc[g.gold_id]; pr = pd.read_csv("results/sentiment/v3/eval_gold_final/predictions_valence.csv").set_index("gold_id").loc[g.gold_id]
ref = {"LLM consensus (Sonnet = Opus)": ev.cons.values, "retained corpus scorer": np.array(VAL)[pr[[f"retained_llm2_{c}" for c in VAL]].values.argmax(1)]}
m = g.merge(t, on=["episode_id", "turn_idx"], how="left"); H = g.valence.values
out = dict(integrity=dict(rows=len(g), unique_ids=int(g.gold_id.nunique()), ids_in_order=bool((g.gold_id == [f"s{i:03d}" for i in range(400)]).all()), duplicate_turns=int(g.duplicated(["episode_id", "turn_idx"]).sum()), text_equals_unlabeled_sheet=bool((g.text == u.text).all()), id_order_equals_unlabeled_sheet=bool((g.gold_id == u.gold_id).all()), text_equals_turn_table=int((m.text_x == m.text_y).sum()), labels_valid=bool(g.valence.isin(VAL).all() and g.arousal.isin(["low", "medium", "high"]).all()), md5=hashlib.md5(open("results/sentiment/gold_sheet_labeled.csv", "rb").read()).hexdigest()),
           original_test="v3/gold_integrity_consensus.py perm_p = 0.0, perm_gain_p95 = NaN: INVALID, not used", boundary_250="chosen post hoc")
def stat(a, pos):
    best = (0, None)
    for p in range(50, 351):
        l = pos < p; n1, n0 = l.sum(), (~l).sum(); z = abs(a[l].mean() - a[~l].mean()) / np.sqrt(a.mean() * (1 - a.mean()) * (1 / n1 + 1 / n0))
        if z > best[0]: best = (z, p)
    return best
def fast(a, pos):  # vectorised max-z
    c = np.cumsum(a); ks = np.searchsorted(pos, np.arange(50, 351)); n = len(a); z = np.abs(c[ks - 1] / ks - (c[-1] - c[ks - 1]) / (n - ks)) / np.sqrt(a.mean() * (1 - a.mean()) * (1 / ks + 1 / (n - ks))); return z.max()
rng = np.random.default_rng(1)
for k, r in ref.items():
    ok = pd.notna(r); a = (H[ok] == r[ok]).astype(float); pos = np.where(ok)[0]; z, p = stat(a, pos); null = np.array([fast(rng.permutation(a), pos) for _ in range(R)]); assert np.isfinite(null).all() and np.isclose(fast(a, pos), z)
    l = pos < 250; d = a[l].mean() - a[~l].mean(); nd = np.array([(lambda b: b[l].mean() - b[~l].mean())(rng.permutation(a)) for _ in range(R)])
    q = dict(rows_used=int(ok.sum()), rows_excluded_no_consensus=int((~ok).sum()), max_z=float(z), change_point=int(p), p_max_z_over_boundaries=float((1 + (null >= z - 1e-12).sum()) / (R + 1)), null_q95=float(np.quantile(null, .95)),
             agreement_0_249=float(a[l].mean()), agreement_250_399=float(a[~l].mean()), diff=float(d), p_fixed_250_posthoc=float((1 + (np.abs(nd) >= abs(d)).sum()) / (R + 1)), kappa_0_249=float(ck(H[pos[l]], r[pos[l]], labels=VAL)), kappa_250_399=float(ck(H[pos[~l]], r[pos[~l]], labels=VAL)))
    def off(h):
        b = []
        for s in (-3, -2, -1, 1, 2, 3):
            i = np.arange(250, 400); j = i + s; w = (j >= 0) & (j < 400); w[w] &= pd.notna(r[j[w]]); b.append((ck(h[i[w]], r[j[w]], labels=VAL), s))
        return max(b)
    ko = off(H); nl = []
    for _ in range(2000):
        h = H.copy(); h[250:] = rng.permutation(h[250:]); nl.append(off(h)[0])
    nl = np.array(nl); assert np.isfinite(nl).all(); q.update(best_offset=int(ko[1]), best_offset_kappa=float(ko[0]), p_any_offset=float((1 + (nl >= ko[0] - 1e-12).sum()) / 2001), kappa_offset0_tail=float(q["kappa_250_399"])); out[k] = q
b = pd.DataFrame([dict(reference=k, rows=f"{i}-{i + 49}", n=int(pd.notna(r[i:i + 50]).sum()), agreement=float((H[i:i + 50] == r[i:i + 50])[pd.notna(r[i:i + 50])].mean())) for k, r in ref.items() for i in range(0, 400, 50)]); b.to_csv(f"{O}/gold_agreement_by_50_rows.csv", index=False)
json.dump(out, open(f"{O}/gold_diagnostic.json", "w"), indent=1); print(json.dumps(out, indent=1)); print(b)
