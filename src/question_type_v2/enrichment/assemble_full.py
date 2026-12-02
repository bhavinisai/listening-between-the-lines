#!/usr/bin/env python3
"""
Enrichment v1, step 2: merge the blinded LLM passes, adjudicate, and build the
training additions (v2 rules only).

    --stage adjudicate
        new / ref rows: pass A vs pass B disagreements
        qc rows:        pass A vs the ORIGINAL single-pass label disagreements
        -> C_chunk_k.csv (candidates in random order; role never shown)
    --stage final
        resolution rule (same as build_final_sets.py):
            agree -> label; else adjudicator picks one candidate -> label;
            else unresolved (no label, excluded)
        writes  data/enrichment_rows.csv      pilot (340) + new (450) resolved rows
                data/qc_label_variant.csv     optional training-label variant for
                                              the 235 single-pass professional rows
                labeling_report.json, agreement_by_class.csv, yield_by_stratum.csv,
                class_distribution.csv
Hidden reference rows are scored against their original v2 labels and are NOT
written to the enrichment file (they are already in train_dev.csv).
Original files are never modified.
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.proportion import proportion_confint

D = "results/question_type_v2"
L = f"{D}/enrichment_v1/labeling"
OUTD = f"{D}/enrichment_v1/data"
PIL = f"{D}/enrichment_pilot"
LABELS = ["closed", "open", "leading", "personal", "professional", "challenge"]


def load(tag, expect):
    x = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{L}/{tag}_labels_*.csv"))], ignore_index=True)
    x["label"] = x.label.astype(str).str.strip().str.lower()
    assert x.qid.is_unique and set(x.qid) == set(expect), f"pass {tag}: qid mismatch"
    assert x.label.isin(LABELS).all(), x.label[~x.label.isin(LABELS)].unique()
    return x.rename(columns={"label": f"label{tag}", "confidence": f"conf{tag}", "alt": f"alt{tag}"})


def per_class_agreement(a, b):
    rows = []
    for c in LABELS:
        m = (a == c) | (b == c)
        rows.append(dict(cls=c, n_either=int(m.sum()), agree_when_either=float((a[m] == b[m]).mean()) if m.any() else np.nan,
                         kappa_one_vs_rest=float(cohen_kappa_score(a == c, b == c)) if m.any() else np.nan))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["adjudicate", "final"], required=True)
    st = ap.parse_args().stage
    man = pd.read_csv(f"{L}/batch_manifest.csv")
    A = load("A", man.qid)
    B = load("B", man[man.role.isin(["new", "ref"])].qid)
    m = man.merge(A, on="qid").merge(B, on="qid", how="left")
    m["cand1"] = np.where(m.role == "qc", m.orig_label, m.labelA)
    m["cand2"] = np.where(m.role == "qc", m.labelA, m.labelB)
    dis = m.cand1 != m.cand2

    if st == "adjudicate":
        d = m[dis].copy()
        rng = np.random.default_rng(11)
        flip = rng.random(len(d)) < 0.5
        d["cand_a"] = np.where(flip, d.cand2, d.cand1)
        d["cand_b"] = np.where(flip, d.cand1, d.cand2)
        d = d.sample(frac=1, random_state=11)[["qid", "text", "prev_sentence", "prev_turn_tail", "cand_a", "cand_b"]]
        for k in range(0, len(d), 110):
            d.iloc[k:k + 110].to_csv(f"{L}/C_chunk_{k // 110}.csv", index=False)
        print("disagreements by role:", m[dis].role.value_counts().to_dict(), "->", int(np.ceil(len(d) / 110)), "chunk(s)")
        return

    os.makedirs(OUTD, exist_ok=True)
    C = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{L}/C_labels_*.csv"))], ignore_index=True)
    C["labelC"] = C.label.astype(str).str.strip().str.lower()
    assert set(C.qid) == set(m[dis].qid), "adjudication rows mismatch"
    m = m.merge(C[["qid", "labelC"]], on="qid", how="left")
    m["label"] = np.where(~dis, m.cand1, np.where(m.labelC == m.cand1, m.cand1,
                                                  np.where(m.labelC == m.cand2, m.cand2, None)))
    m["label_source"] = np.where(~dis, "two_pass_agree", np.where(m.label.notna(), "adjudicated", "unresolved"))
    m.to_csv(f"{L}/batch_resolved.csv", index=False)
    rep, agr = {}, []

    # new rows
    new = m[m.role == "new"]
    rep["new"] = dict(n=len(new), label_source=new.label_source.value_counts().to_dict(),
                      agreement_AB=float((new.labelA == new.labelB).mean()),
                      kappa_AB=float(cohen_kappa_score(new.labelA, new.labelB)),
                      label_dist=new.label.value_counts().to_dict())
    agr += [dict(set="new (A vs B)", **r) for r in per_class_agreement(new.labelA, new.labelB)]
    pil = pd.read_csv(f"{PIL}/pilot_labels_final.csv")
    agr += [dict(set="pilot (A vs B)", **r) for r in per_class_agreement(pil.labelA, pil.labelB)]

    # hidden reference rows vs ORIGINAL v2 labels
    ref = m[m.role == "ref"]
    rep["ref"] = dict(n=len(ref), passA_vs_orig=float((ref.labelA == ref.orig_label).mean()),
                      passB_vs_orig=float((ref.labelB == ref.orig_label).mean()),
                      resolved_vs_orig=float((ref.label == ref.orig_label).mean()),
                      kappa_resolved_vs_orig=float(cohen_kappa_score(ref.orig_label, ref.label.fillna("unresolved"))),
                      unresolved=int(ref.label.isna().sum()),
                      per_class_resolved_vs_orig={c: float((g.label == c).mean()) for c, g in ref.groupby("orig_label")},
                      confusion=pd.crosstab(ref.orig_label, ref.label.fillna("unresolved")).to_dict())
    # qc rows: original single-pass professional vs new pass A
    qc = m[m.role == "qc"]
    rep["qc"] = dict(n=len(qc), passA_agrees_with_orig=float((qc.labelA == qc.orig_label).mean()),
                     passA_label_dist=qc.labelA.value_counts().to_dict(),
                     resolved_dist=qc.label.fillna("unresolved").value_counts().to_dict(),
                     kept_professional=int((qc.label == "professional").sum()),
                     changed=int(((qc.label != "professional") & qc.label.notna()).sum()),
                     unresolved=int(qc.label.isna().sum()))
    pd.DataFrame(agr).to_csv(f"{OUTD}/../agreement_by_class.csv", index=False)

    # yields for new professional-targeted candidates
    ys = []
    for s, g in new.groupby("stratum"):
        k = int((g.label == "professional").sum()); lo, hi = proportion_confint(k, len(g), method="wilson")
        ys.append(dict(source="full", stratum=s, n=len(g), professional=k, yield_=k / len(g), ci_lo=lo, ci_hi=hi))
    py = pd.read_csv(f"{PIL}/pilot_yield_by_stratum.csv")
    py = py[py.class_ == "professional"].rename(columns={"confirmed": "professional"})
    ys += [dict(source="pilot", stratum=r.stratum, n=r.n, professional=r.professional, yield_=r.yield_,
                ci_lo=r.ci_lo, ci_hi=r.ci_hi) for r in py.itertuples()]
    pd.DataFrame(ys).to_csv(f"{OUTD}/../yield_by_stratum.csv", index=False)

    # training additions: pilot + new, resolved only
    cols = ["qid", "text", "label", "label_source", "host_id", "episode_id", "fold", "prev_sentence",
            "prev_turn_tail", "stratum", "origin"]
    add = pd.concat([pil.assign(origin="pilot")[cols], new.assign(origin="full")[cols]], ignore_index=True)
    add = add[add.label.notna()].reset_index(drop=True)
    assert add.qid.is_unique
    add.to_csv(f"{OUTD}/enrichment_rows.csv", index=False)

    # QC training-label variant (optional experiment; original labels untouched)
    qv = qc[["qid", "orig_label", "labelA", "labelC", "label", "label_source"]].rename(
        columns={"label": "qc_label", "label_source": "qc_source"})
    qv.to_csv(f"{OUTD}/qc_label_variant.csv", index=False)

    dev = pd.read_csv(f"{D}/train_dev.csv")
    cd = pd.DataFrame({"original_dev": dev.label.value_counts(), "enrichment_added": add.label.value_counts()}).reindex(LABELS).fillna(0).astype(int)
    cd["enriched_total"] = cd.sum(1)
    cd.to_csv(f"{OUTD}/../class_distribution.csv")
    rep["enrichment_rows"] = dict(n=len(add), by_origin=add.origin.value_counts().to_dict(),
                                  label_dist=add.label.value_counts().to_dict(),
                                  unresolved_dropped=int((new.label_source == "unresolved").sum()),
                                  hosts=add.host_id.nunique(), episodes=add.episode_id.nunique())
    rep["class_distribution"] = cd.to_dict()
    json.dump(rep, open(f"{OUTD}/../labeling_report.json", "w"), indent=2, default=str)
    print(json.dumps(rep, indent=2, default=str))
    print(pd.DataFrame(agr).round(3).to_string(index=False))
    print(pd.DataFrame(ys).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
