#!/usr/bin/env python3
"""
Minority-class enrichment, PILOT steps 2-3 (v2 rules only; never mixes v3).

    --stage adjudicate   validate passes A and B, write pilotC_chunk_0.csv for
                         rows where A != B (adjudicator sees the two candidate
                         labels in random order, never the retrieval stratum)
    --stage final        resolve labels with the v2 rule (build_final_sets.py):
                             two_pass_agree   A == B
                             adjudicated      A != B and C equals one of them
                             unresolved       otherwise (no label)
                         and report yield per stratum (Wilson 95% CI), pass
                         agreement (Cohen's kappa), confusion between passes,
                         and the number of candidates needed for the targets.

Inputs/outputs: results/question_type_v2/enrichment_pilot/ only.
"""

import argparse
import glob
import json

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.proportion import proportion_confint

D = "results/question_type_v2/enrichment_pilot"
LABELS = ["closed", "open", "leading", "personal", "professional", "challenge"]
TARGET_N = {"professional": 250, "challenge": 200}


def load(tag):
    x = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{D}/pilot{tag}_labels_*.csv"))], ignore_index=True)
    man = pd.read_csv(f"{D}/pilot_manifest.csv", usecols=["qid"])
    assert x.qid.is_unique and set(x.qid) == set(man.qid), f"pass {tag}: qid mismatch"
    x["label"] = x.label.str.strip().str.lower()
    assert x.label.isin(LABELS).all(), x.label[~x.label.isin(LABELS)].unique()
    assert x.confidence.isin([1, 2, 3]).all()
    return x.rename(columns={"label": f"label{tag}", "confidence": f"conf{tag}", "alt": f"alt{tag}"})


def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson") if n else (np.nan, np.nan)
    return lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["adjudicate", "final"], required=True)
    a = ap.parse_args()
    man = pd.read_csv(f"{D}/pilot_manifest.csv")
    m = man.merge(load("A"), on="qid").merge(load("B"), on="qid")

    if a.stage == "adjudicate":
        dis = m[m.labelA != m.labelB].copy()
        rng = np.random.default_rng(7)
        flip = rng.random(len(dis)) < 0.5
        dis["cand_a"] = np.where(flip, dis.labelB, dis.labelA)
        dis["cand_b"] = np.where(flip, dis.labelA, dis.labelB)
        dis = dis.sample(frac=1, random_state=7)
        dis[["qid", "text", "prev_sentence", "prev_turn_tail", "cand_a", "cand_b"]].to_csv(
            f"{D}/pilotC_chunk_0.csv", index=False)
        print(f"agreement A=B: {(m.labelA == m.labelB).mean():.3f}  disagreements -> pilotC_chunk_0.csv: {len(dis)}")
        return

    c = pd.read_csv(f"{D}/pilotC_labels_0.csv").rename(columns={"label": "labelC", "confidence": "confC"})
    c["labelC"] = c.labelC.str.strip().str.lower()
    m = m.merge(c[["qid", "labelC", "confC"]], on="qid", how="left")
    dis = m.labelA != m.labelB
    assert m.loc[dis, "labelC"].notna().all(), "missing adjudication rows"

    def resolve(r):
        if r.labelA == r.labelB:
            return r.labelA, "two_pass_agree"
        if r.labelC in (r.labelA, r.labelB):
            return r.labelC, "adjudicated"
        return np.nan, "unresolved"

    m[["label", "label_source"]] = m.apply(lambda r: pd.Series(resolve(r)), axis=1)
    m.to_csv(f"{D}/pilot_labels_final.csv", index=False)

    rep = {"n": len(m), "label_source": m.label_source.value_counts().to_dict(),
           "agreement_AB": round(float((~dis).mean()), 3),
           "kappa_AB": round(float(cohen_kappa_score(m.labelA, m.labelB)), 3),
           "adjudicator_picked_cand_label": int(m.loc[dis, "labelC"].isin(LABELS).sum())}
    rows = []
    for s, g in m.groupby("stratum"):
        T = g.target.iloc[0]
        for cls in TARGET_N:
            k = int((g.label == cls).sum())
            lo, hi = wilson(k, len(g))
            rows.append(dict(stratum=s, target=T, n=len(g), class_=cls, confirmed=k,
                             yield_=k / len(g), ci_lo=lo, ci_hi=hi,
                             unresolved=int(g.label.isna().sum())))
    y = pd.DataFrame(rows)
    y.to_csv(f"{D}/pilot_yield_by_stratum.csv", index=False)
    print(y.round(3).to_string(index=False))

    # per-class pass agreement on rows either pass called that class
    for cls in TARGET_N:
        t = m[(m.labelA == cls) | (m.labelB == cls)]
        rep[f"agree_when_any_pass_says_{cls}"] = round(float((t.labelA == t.labelB).mean()), 3)
        rep[f"n_any_pass_says_{cls}"] = len(t)
    cm = pd.crosstab(m.labelA, m.labelB)
    cm.to_csv(f"{D}/pilot_pass_confusion.csv")
    print("\npass A (rows) vs pass B (cols)\n", cm)

    # candidates needed per stratum = target / yield (point, and at the Wilson bounds).
    # Each *_top stratum draws from the top 400 of its signal, so its capacity is ~400 x yield.
    need = {}
    for cls, tgt in TARGET_N.items():
        yy = y[(y.target == cls) & (y.class_ == cls)].sort_values("yield_", ascending=False)
        need[cls] = [dict(stratum=r.stratum, yield_=round(r.yield_, 3),
                          candidates_point=int(np.ceil(tgt / r.yield_)) if r.yield_ > 0 else None,
                          candidates_range=[int(np.ceil(tgt / r.ci_hi)) if r.ci_hi > 0 else None,
                                            int(np.ceil(tgt / r.ci_lo)) if r.ci_lo > 0 else None],
                          capacity_top400=round(400 * r.yield_) if r.stratum.endswith("_top") else None)
                     for r in yy.itertuples()]
    rep["candidates_needed"] = need
    json.dump(rep, open(f"{D}/pilot_report.json", "w"), indent=2, default=str)
    print(json.dumps(rep, indent=2, default=str))


if __name__ == "__main__":
    main()
