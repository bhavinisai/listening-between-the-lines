#!/usr/bin/env python3
"""
Sentiment v3, step 2 (CPU): validate and assemble LLM annotations.

--part gold_dev : prompt comparison on the 206 gold-dev turns (agreement with the human labels)
--part pilot    : annotation-quality pilot (two blind passes + adjudication)
--part heldout  : one-time check of the frozen prompt on the 194 gold-heldout turns

Label files (written by annotator agents; never edited by hand):
  gold_dev/labels/<prompt>_<model>/chunk_XX.csv      prompt in {P3a, P3b}
  pilot/labels/<pass>_<model>/chunk_XX.csv           pass in {A, B}
  pilot/adjudication/adj_XX.csv                      item_id,valence,arousal (or "unresolved")
Schema: item_id,valence,valence_conf,arousal,arousal_conf,ambiguity

Outputs next to the inputs: validation.json, metrics*.csv, confusions*.csv, agreement*.csv, *.json
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, precision_recall_fscore_support

OUT = "results/sentiment/v3"
VAL = ["negative", "neutral", "positive"]
ARO = ["low", "medium", "high"]
AMB = {"topic_vs_tone", "politeness", "sarcasm_humor", "disagreement", "question", "mixed", "reported",
       "context_needed", "noise", "language", "intensity", "none"}
RNG = np.random.default_rng(7)


def load_run(d, expected_ids):
    """Concatenate chunk files of one annotator run and validate them strictly."""
    fs = sorted(glob.glob(f"{d}/chunk_*.csv")) or sorted(glob.glob(f"{d}/adj_*.csv"))
    x = pd.concat([pd.read_csv(f, dtype=str) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    x.columns = [c.strip().lower() for c in x.columns]
    for c in x.columns:
        x[c] = x[c].astype(str).str.strip().str.lower()
    v = dict(run=d, files=len(fs), rows=len(x), duplicates=int(x.item_id.duplicated().sum()) if len(x) else 0)
    v["missing_ids"] = sorted(set(expected_ids) - set(x.get("item_id", [])))[:20]
    v["n_missing"] = len(set(expected_ids) - set(x.get("item_id", [])))
    v["unexpected_ids"] = sorted(set(x.get("item_id", [])) - set(expected_ids))[:20]
    if len(x):
        v["bad_valence"] = int((~x.valence.isin(VAL + ["unresolved"])).sum())
        v["bad_arousal"] = int((~x.arousal.isin(ARO + ["unresolved"])).sum())
        if "valence_conf" in x:
            v["bad_conf"] = int((~x.valence_conf.isin(["1", "2", "3"]) | ~x.arousal_conf.isin(["1", "2", "3"])).sum())
            v["bad_ambiguity"] = int((~x.ambiguity.isin(AMB)).sum())
    v["valid"] = bool(len(x) and v["n_missing"] == 0 and not v["unexpected_ids"] and v["duplicates"] == 0
                      and v.get("bad_valence", 1) == 0 and v.get("bad_arousal", 1) == 0)
    return x.drop_duplicates("item_id").set_index("item_id"), v


def metrics(y, p, labels):
    y, p = np.asarray(y, dtype=object), np.asarray(p, dtype=object)
    pr, rc, f, sup = precision_recall_fscore_support(y, p, labels=labels, zero_division=0)
    d = dict(n=len(y), acc=float((y == p).mean()), macro_f1=float(f1_score(y, p, labels=labels, average="macro", zero_division=0)),
             kappa=float(cohen_kappa_score(y, p, labels=labels)))
    for i, c in enumerate(labels):
        d.update({f"P_{c}": float(pr[i]), f"R_{c}": float(rc[i]), f"F1_{c}": float(f[i]), f"n_true_{c}": int(sup[i]),
                  f"n_pred_{c}": int((p == c).sum())})
    return d


def macro(y, p, labels):
    return f1_score(y, p, labels=labels, average="macro", zero_division=0)


def paired_boot(df, ycol, a, b, groups, labels, reps=2000):
    """Host-cluster bootstrap CI of macro-F1(a) - macro-F1(b)."""
    g = df[groups].values
    ug = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in ug}
    y, pa, pb = df[ycol].values, df[a].values, df[b].values
    diffs = []
    for _ in range(reps):
        s = np.concatenate([idx[k] for k in RNG.choice(ug, len(ug))])
        diffs.append(macro(y[s], pa[s], labels) - macro(y[s], pb[s], labels))
    d0 = macro(y, pa, labels) - macro(y, pb, labels)
    return d0, float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def gold_part(split):
    base = f"{OUT}/gold_dev" if split == "dev" else f"{OUT}/gold_heldout"
    key = pd.read_csv(f"{base}/key.csv")
    gold = pd.read_csv("results/sentiment/gold_sheet_labeled.csv")
    folds = pd.read_csv("results/sentiment/human_adapt/gold_folds.csv")[["gold_id", "host"]]
    v1 = pd.read_csv("results/sentiment/llm_vs_human_gold.csv")[["gold_id", "valence_l", "arousal_l"]]
    s0 = pd.read_csv("results/sentiment/human_adapt/s0/probs_llm2_valence_gold.csv").rename(columns={"id": "gold_id"})
    s0["s0"] = np.array(VAL)[s0[["p0", "p1", "p2"]].values.argmax(1)]
    d = key.merge(gold[["gold_id", "valence", "arousal", "role", "dyad", "text"]], on="gold_id").merge(folds, on="gold_id", how="left") \
        .merge(v1, on="gold_id", how="left").merge(s0[["gold_id", "s0"]], on="gold_id", how="left").set_index("item_id")
    runs, val = {}, []
    for r in sorted(d_ for d_ in glob.glob(f"{base}/labels/*") if os.path.isdir(d_)):
        x, v = load_run(r, d.index)
        val.append(v)
        runs[os.path.basename(r)] = x
    rows, cms, conf_rows, amb_rows = [], [], [], []
    for name, x in runs.items():
        j = d.join(x[["valence", "arousal"] + [c for c in ("valence_conf", "arousal_conf", "ambiguity") if c in x]], rsuffix="_llm", how="inner")
        j = j[j.valence_llm.isin(VAL)]
        rows.append(dict(run=name, task="valence", **metrics(j.valence, j.valence_llm, VAL)))
        rows.append(dict(run=name, task="arousal", **metrics(j.arousal, j.arousal_llm, ARO)))
        cms.append(pd.DataFrame(confusion_matrix(j.valence, j.valence_llm, labels=VAL), index=[f"true_{c}" for c in VAL],
                                columns=[f"pred_{c}" for c in VAL]).assign(run=name, task="valence"))
        cms.append(pd.DataFrame(confusion_matrix(j.arousal, j.arousal_llm, labels=ARO), index=[f"true_{c}" for c in ARO],
                                columns=[f"pred_{c}" for c in ARO]).assign(run=name, task="arousal"))
        if "valence_conf" in j:
            for c, dd in j.groupby("valence_conf"):
                conf_rows.append(dict(run=name, valence_conf=c, n=len(dd), agree_human=float((dd.valence == dd.valence_llm).mean())))
            for c, dd in j.groupby("ambiguity"):
                amb_rows.append(dict(run=name, ambiguity=c, n=len(dd), agree_human=float((dd.valence == dd.valence_llm).mean())))
    ref = d[d.valence_l.isin(VAL)]
    rows.append(dict(run="v1_existing_sonnet", task="valence", **metrics(ref.valence, ref.valence_l, VAL)))
    rows.append(dict(run="v1_existing_sonnet", task="arousal", **metrics(ref.arousal, ref.arousal_l, ARO)))
    rows.append(dict(run="retained_scorer_S0", task="valence", **metrics(d.valence, d.s0, VAL)))
    # two-model consensus per prompt
    for pr in sorted({n.split("_")[0] for n in runs}):
        ms = [n for n in runs if n.startswith(pr + "_")]
        if len(ms) == 2:
            a, b = runs[ms[0]], runs[ms[1]]
            j = d.join(a[["valence", "arousal"]].add_suffix("_a")).join(b[["valence", "arousal"]].add_suffix("_b"))
            agree = j.valence_a == j.valence_b
            rows.append(dict(run=f"{pr}_consensus_only", task="valence", coverage=float(agree.mean()),
                             between_model_kappa=float(cohen_kappa_score(j.valence_a, j.valence_b, labels=VAL)),
                             **metrics(j[agree].valence, j[agree].valence_a, VAL)))
            rows.append(dict(run=f"{pr}_between_models", task="arousal",
                             between_model_kappa=float(cohen_kappa_score(j.arousal_a, j.arousal_b, labels=ARO)),
                             **metrics(j.arousal, j.arousal_a, ARO)))
    met = pd.DataFrame(rows)
    met.to_csv(f"{base}/metrics_vs_human.csv", index=False)
    pd.concat(cms).to_csv(f"{base}/confusions_vs_human.csv")
    pd.DataFrame(conf_rows).to_csv(f"{base}/agreement_by_confidence.csv", index=False)
    pd.DataFrame(amb_rows).to_csv(f"{base}/agreement_by_ambiguity.csv", index=False)
    # paired host-bootstrap differences in macro-F1 (valence)
    comp = d.copy()
    for name, x in runs.items():
        comp[name] = x.valence.reindex(comp.index)
    comp["v1_existing_sonnet"] = comp.valence_l
    comp["retained_scorer_S0"] = comp.s0
    names = [n for n in runs] + ["v1_existing_sonnet", "retained_scorer_S0"]
    comp = comp.dropna(subset=names)
    comp = comp[np.logical_and.reduce([comp[n].isin(VAL) for n in names])]
    diffs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d0, lo, hi = paired_boot(comp, "valence", a, b, "host", VAL)
            diffs.append(dict(a=a, b=b, n=len(comp), diff_macro_f1=d0, ci_lo=lo, ci_hi=hi))
    pd.DataFrame(diffs).to_csv(f"{base}/paired_differences.csv", index=False)
    json.dump(val, open(f"{base}/validation.json", "w"), indent=2, default=str)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(json.dumps(val, indent=1, default=str))
    print(met.round(3).to_string(index=False))
    print(pd.DataFrame(diffs).round(3).to_string(index=False))


def pilot_part():
    base = f"{OUT}/pilot"
    man = pd.read_csv(f"{base}/pilot_manifest.csv", low_memory=False).set_index("item_id")
    runs, val = {}, []
    for r in sorted(d_ for d_ in glob.glob(f"{base}/labels/*") if os.path.isdir(d_)):
        x, v = load_run(r, man.index)
        val.append(v)
        runs[os.path.basename(r)] = x
    (na, a), (nb, b) = sorted(runs.items())[:2]
    j = man.join(a.add_suffix("_A")).join(b.add_suffix("_B"))
    j["val_agree"], j["aro_agree"] = j.valence_A == j.valence_B, j.arousal_A == j.arousal_B
    adj_path = f"{base}/adjudication"
    if glob.glob(f"{adj_path}/adj_*.csv"):
        need = j.index[~(j.val_agree & j.aro_agree)]
        adj, v = load_run(adj_path, need)
        val.append(v)
        j = j.join(adj[["valence", "arousal"]].add_suffix("_adj"))
    else:
        j["valence_adj"], j["arousal_adj"] = np.nan, np.nan
    j["valence_final"] = np.where(j.val_agree, j.valence_A, j.valence_adj)
    j["arousal_final"] = np.where(j.aro_agree, j.arousal_A, j.arousal_adj)
    for t in ("valence", "arousal"):
        c = pd.to_numeric(j[f"{t}_conf_A"], errors="coerce") + pd.to_numeric(j[f"{t}_conf_B"], errors="coerce")
        j[f"{t}_conf_sum"] = c
        j[f"{t}_high_conf"] = j[f"{t[:3]}_agree"] & (c >= 5)
    j.to_csv(f"{base}/pilot_labels_resolved.csv")
    rows = []
    for st, d in [("ALL", j)] + list(j.groupby("stratum")):
        r = dict(stratum=st, n=len(d), val_agree=float(d.val_agree.mean()), aro_agree=float(d.aro_agree.mean()),
                 val_kappa=float(cohen_kappa_score(d.valence_A, d.valence_B, labels=VAL)) if d.valence_A.nunique() > 1 else np.nan,
                 aro_kappa=float(cohen_kappa_score(d.arousal_A, d.arousal_B, labels=ARO)) if d.arousal_A.nunique() > 1 else np.nan,
                 val_unresolved=float((d.valence_final == "unresolved").mean()), aro_unresolved=float((d.arousal_final == "unresolved").mean()))
        r.update({f"final_{c}": float((d.valence_final == c).mean()) for c in VAL})
        r.update({f"final_{c}": float((d.arousal_final == c).mean()) for c in ARO})
        r["ambiguous_any"] = float(((d.ambiguity_A != "none") | (d.ambiguity_B != "none")).mean())
        rows.append(r)
    ys = pd.DataFrame(rows)
    ys.to_csv(f"{base}/yield_and_agreement_by_stratum.csv", index=False)
    pd.crosstab(j.valence_A, j.valence_B).to_csv(f"{base}/passA_vs_passB_valence.csv")
    pd.crosstab(j.arousal_A, j.arousal_B).to_csv(f"{base}/passA_vs_passB_arousal.csv")
    amb = pd.concat([j.ambiguity_A.value_counts().rename("pass_A"), j.ambiguity_B.value_counts().rename("pass_B")], axis=1).fillna(0)
    amb.to_csv(f"{base}/ambiguity_codes.csv")
    dis = j[~j.val_agree].groupby("ambiguity_A").size().rename("valence_disagreements").to_frame()
    dis.to_csv(f"{base}/disagreement_by_ambiguity.csv")
    pd.crosstab(j.valence_final, j.arousal_final).to_csv(f"{base}/valence_by_arousal_final.csv")
    # comparison with earlier labels / the retained scorer
    out = {}
    rl = j[j.stratum.str.startswith("relabel") & j.old_valence_maj.isin(VAL) & j.valence_final.isin(VAL)]
    if len(rl):
        out["relabel_vs_old_valence"] = metrics(rl.old_valence_maj, rl.valence_final, VAL)
        out["relabel_vs_old_valence_crosstab"] = pd.crosstab(rl.old_valence_maj, rl.valence_final).to_dict()
        ra = rl[rl.old_arousal_maj.isin(ARO) & rl.arousal_final.isin(ARO)]
        out["relabel_vs_old_arousal"] = metrics(ra.old_arousal_maj, ra.arousal_final, ARO)
        out["relabel_vs_old_arousal_crosstab"] = pd.crosstab(ra.old_arousal_maj, ra.arousal_final).to_dict()
    vf = j[j.valence_final.isin(VAL)]
    out["retained_scorer_vs_final_valence"] = metrics(vf.valence_final, vf.llm2_val, VAL)
    af = j[j.arousal_final.isin(ARO)]
    out["retained_scorer_vs_final_arousal"] = metrics(af.arousal_final, af.llm2_aro, ARO)
    out["overall"] = ys[ys.stratum == "ALL"].iloc[0].to_dict()
    out["by_lang_val_agree"] = j.groupby("lang").val_agree.agg(["size", "mean"]).to_dict()
    out["high_conf_share"] = {"valence": float(j.valence_high_conf.mean()), "arousal": float(j.arousal_high_conf.mean())}
    out["n_adjudicated"] = int((~(j.val_agree & j.aro_agree)).sum())
    json.dump(out, open(f"{base}/pilot_summary.json", "w"), indent=2, default=str)
    json.dump(val, open(f"{base}/validation.json", "w"), indent=2, default=str)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(json.dumps(val, indent=1, default=str))
    print(ys.round(3).to_string(index=False))
    print(json.dumps(out, indent=1, default=str)[:6000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["gold_dev", "pilot", "heldout"], required=True)
    a = ap.parse_args()
    if a.part == "pilot":
        pilot_part()
    else:
        gold_part("dev" if a.part == "gold_dev" else "heldout")
