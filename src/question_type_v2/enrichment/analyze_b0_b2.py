#!/usr/bin/env python3
"""
Enrichment v1: analysis of B0-B2 (CPU; reads saved OOF predictions only).

All metrics are on the ORIGINAL 2,719 dev rows with their original v2 labels and
the frozen E1 folds. Two summaries are kept strictly apart:
    single-seed   : metric computed per seed, then mean / SD over the 3 seeds
    seed-ensemble : probabilities averaged over the 3 seeds, then the metric
(so the effect of early stopping, B2 vs B1, is read from the single-seed rows,
and seed ensembling is reported separately).

Paired differences (X - Y) for B1-B0, B2-B1, B2-B0, and B0/B1/B2 - E1:
    seed-matched mean difference (same seed), and a host-level cluster bootstrap
    95% CI (2,000 resamples of the 20 dev hosts with replacement; in each resample
    the metric is the mean over seeds of the pooled resampled rows).
E1 (single run, seed 42) and the post hoc E1+E5 ensemble are external references.

Outputs: results/question_type_v2/enrichment_v1/analysis/
    summary_single_seed.csv, summary_seed_ensemble.csv, per_seed.csv, per_fold.csv,
    per_host.csv, paired_differences.csv, confusion_<exp>_ensemble.csv, analysis.json
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

D = "results/question_type_v2"
E = os.environ.get("ENRICH_DIR", f"{D}/enrichment_v1")  # override only for smoke tests
OUT = f"{E}/analysis"
LABELS = ["closed", "open", "leading", "personal", "professional", "challenge"]
P = [f"p_{l}" for l in LABELS]
SEEDS = [42, 43, 44]
EXPS = ["B0", "B1", "B2"]
NB = 2000


def metrics(y, pred):
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=range(6), zero_division=0)
    d = dict(accuracy=accuracy_score(y, pred), macro_f1=f1.mean(),
             weighted_f1=f1_score(y, pred, labels=range(6), average="weighted", zero_division=0))
    for i, l in enumerate(LABELS):
        d[f"{l}_P"], d[f"{l}_R"], d[f"{l}_F1"] = pr[i], rc[i], f1[i]
    return d


def mf1(y, pred):
    return f1_score(y, pred, labels=range(6), average="macro", zero_division=0)


def cls_f1(y, pred, c):
    return f1_score(y, pred, labels=[c], average="macro", zero_division=0)


def main():
    os.makedirs(OUT, exist_ok=True)
    base = pd.read_csv(f"{D}/experiments/E1_base_nocontext_cw/oof_predictions.csv")
    qid = base.qid.values
    y = base.label.map({l: i for i, l in enumerate(LABELS)}).values
    host = base.host_id.values
    fold = base.fold.values

    def load(path):
        x = pd.read_csv(path).set_index("qid").loc[qid]
        assert (x.label.values == base.label.values).all() and (x.fold.values == fold).all(), path
        return x[P].values

    probs = {e: {s: load(f"{E}/experiments/{e}_seed{s}/oof_predictions.csv") for s in SEEDS} for e in EXPS}
    E1 = base[P].values
    E5 = load(f"{D}/experiments/E5_large_context_cw/oof_predictions.csv")
    preds = {e: {s: probs[e][s].argmax(1) for s in SEEDS} for e in EXPS}
    ens = {e: (sum(probs[e].values()) / 3).argmax(1) for e in EXPS}
    ext = {"E1": E1.argmax(1), "E1+E5": ((E1 + E5) / 2).argmax(1)}

    # per seed / summaries
    rows = []
    for e in EXPS:
        for s in SEEDS:
            rows.append(dict(exp=e, seed=s, **metrics(y, preds[e][s])))
    per_seed = pd.DataFrame(rows); per_seed.to_csv(f"{OUT}/per_seed.csv", index=False)
    num = per_seed.columns.drop(["exp", "seed"])
    ss = per_seed.groupby("exp")[num].agg(["mean", "std"])
    ss.columns = [f"{a}_{b}" for a, b in ss.columns]
    ss.to_csv(f"{OUT}/summary_single_seed.csv")
    se = pd.DataFrame([dict(exp=f"{e} seed-ensemble", **metrics(y, ens[e])) for e in EXPS] +
                      [dict(exp=k, **metrics(y, v)) for k, v in ext.items()]).set_index("exp")
    se.to_csv(f"{OUT}/summary_seed_ensemble.csv")

    # per fold (single seed mean and SD) and per host
    pf = []
    for e in EXPS:
        for f in range(5):
            m = fold == f
            v = [mf1(y[m], preds[e][s][m]) for s in SEEDS]
            pf.append(dict(exp=e, fold=f, n=int(m.sum()), macro_f1_mean=np.mean(v), macro_f1_sd=np.std(v, ddof=1),
                           **{f"seed{s}": x for s, x in zip(SEEDS, v)}, ensemble=mf1(y[m], ens[e][m])))
    for k, v in ext.items():
        for f in range(5):
            m = fold == f
            pf.append(dict(exp=k, fold=f, n=int(m.sum()), macro_f1_mean=mf1(y[m], v[m])))
    pd.DataFrame(pf).to_csv(f"{OUT}/per_fold.csv", index=False)

    hs = pd.Series(host).value_counts()
    big = hs[hs >= 40].index.tolist()
    groups = {h: host == h for h in big} | {"other hosts (pooled)": ~np.isin(host, big)}
    ph = []
    for g, m in groups.items():
        r = dict(host=g, n=int(m.sum()), n_professional=int((y[m] == 4).sum()), n_challenge=int((y[m] == 5).sum()))
        for e in EXPS:
            r[f"{e}_macro_f1"] = np.mean([mf1(y[m], preds[e][s][m]) for s in SEEDS])
            r[f"{e}_professional_f1"] = np.mean([cls_f1(y[m], preds[e][s][m], 4) for s in SEEDS])
            r[f"{e}_challenge_f1"] = np.mean([cls_f1(y[m], preds[e][s][m], 5) for s in SEEDS])
        r["E1_macro_f1"] = mf1(y[m], ext["E1"][m])
        ph.append(r)
    pd.DataFrame(ph).to_csv(f"{OUT}/per_host.csv", index=False)

    # confusion matrices (seed-ensemble) and summed over seeds
    for e in EXPS:
        pd.DataFrame(confusion_matrix(y, ens[e], labels=range(6)), index=LABELS, columns=LABELS).to_csv(
            f"{OUT}/confusion_{e}_ensemble.csv")
        pd.DataFrame(sum(confusion_matrix(y, preds[e][s], labels=range(6)) for s in SEEDS), index=LABELS,
                     columns=LABELS).to_csv(f"{OUT}/confusion_{e}_summed_over_seeds.csv")

    # paired differences with host bootstrap
    uh = np.unique(host)
    idx_by_host = {h: np.where(host == h)[0] for h in uh}
    rng = np.random.default_rng(2026)
    boots = [np.concatenate([idx_by_host[h] for h in rng.choice(uh, len(uh), replace=True)]) for _ in range(NB)]
    stat = {"macro_f1": mf1, "professional_f1": lambda a, b: cls_f1(a, b, 4),
            "challenge_f1": lambda a, b: cls_f1(a, b, 5), "accuracy": accuracy_score}

    def seedset(name):
        if name in EXPS:
            return [preds[name][s] for s in SEEDS]
        if name.endswith(" ens"):
            return [ens[name.split()[0]]]
        return [ext[name]]

    pairs = [("B1", "B0"), ("B2", "B1"), ("B2", "B0"), ("B0", "E1"), ("B1", "E1"), ("B2", "E1"),
             ("B1 ens", "B0 ens"), ("B2 ens", "B1 ens"), ("B2 ens", "B0 ens"), ("B2 ens", "E1+E5"), ("B1 ens", "E1+E5")]
    pd_rows = []
    for a, b in pairs:
        A_, B_ = seedset(a), seedset(b)
        for sn, fn in stat.items():
            point = np.mean([fn(y, p) for p in A_]) - np.mean([fn(y, p) for p in B_])
            matched = [fn(y, pa) - fn(y, pb) for pa, pb in zip(A_, B_)] if len(A_) == len(B_) == 3 else None
            bs = np.array([np.mean([fn(y[i], p[i]) for p in A_]) - np.mean([fn(y[i], p[i]) for p in B_]) for i in boots])
            pd_rows.append(dict(comparison=f"{a} - {b}", metric=sn, diff=point,
                                seed_matched=None if matched is None else json.dumps([round(v, 4) for v in matched]),
                                ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                                p_boot_le0=float((bs <= 0).mean())))
    pdf = pd.DataFrame(pd_rows); pdf.to_csv(f"{OUT}/paired_differences.csv", index=False)

    logs = {f"{e}_seed{s}": json.load(open(f"{E}/experiments/{e}_seed{s}/fold_log.json")) for e in EXPS for s in SEEDS}
    epochs = {k: [r["epochs_used"] for r in v] for k, v in logs.items() if k.startswith("B2")}
    json.dump(dict(n_eval=len(y), seeds=SEEDS, n_bootstrap=NB, b2_epochs_used=epochs,
                   b2_inner_curves={k: [r.get("inner_curve") for r in v] for k, v in logs.items() if k.startswith("B2")}),
              open(f"{OUT}/analysis.json", "w"), indent=2)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    cols = ["accuracy", "macro_f1", "weighted_f1", "professional_F1", "challenge_F1"]
    print("single-seed mean (SD):")
    for e in EXPS:
        print(f"  {e}: " + "  ".join(f"{c}={ss.loc[e, c + '_mean']:.3f}({ss.loc[e, c + '_std']:.3f})" for c in cols))
    print("\nseed-ensemble / references:\n", se[cols].round(3).to_string())
    print("\npaired differences:\n", pdf.round(4).to_string(index=False))
    print("\nper fold:\n", pd.DataFrame(pf).round(3).to_string(index=False))
    print("\nB2 epochs used:", epochs)


if __name__ == "__main__":
    main()
