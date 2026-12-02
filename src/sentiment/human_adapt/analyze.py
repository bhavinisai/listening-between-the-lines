#!/usr/bin/env python3
"""
Analysis of the CPU human-adaptation experiments (valence; arousal exploratory S0 only).

All valence metrics are pooled over the five frozen host-grouped outer folds of the
400-turn human gold sheet. This sheet informed earlier development, so these are
cross-validated development estimates, not independent held-out results.

    metrics.csv            accuracy, macro-F1, weighted F1, kappa, per-class P/R/F1, log-loss,
                           ECE (15 equal-width bins, top-label), predicted class shares
    metric_ci.csv          95% CI of macro-F1 / negative F1 / accuracy per model
                           (host-cluster bootstrap; episode-cluster as sensitivity)
    paired_differences.csv model - reference (reference = own checkpoint S0 for adaptations,
                           plus zero-shot and llm2 seed-0 for every model); host-cluster primary,
                           episode-cluster sensitivity; 2,000 resamples
    per_fold.csv           macro-F1 per outer fold (fold = host group)
    llm_label_metrics.csv  the same models on the LLM-majority test / validation sets
    sensitivity_no_s215.csv  macro-F1 without the single gold turn whose exact text occurs in the LLM sets
    arousal_exploratory.csv  S0 arousal metrics (gold is 97.75% medium; descriptive only)
    s0_reproduction.json   selected checkpoint's LLM-validation macro-F1 vs the value recorded in October
"""

import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_recall_fscore_support

S = "results/sentiment"
H = os.environ.get("HUMAN_ADAPT_DIR", f"{S}/human_adapt")  # override only for smoke tests
A = f"{H}/adapt"
OUT = f"{H}/analysis"
V = ["negative", "neutral", "positive"]
AR = ["low", "medium", "high"]
NB = 2000
EPS = 1e-7


def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def metrics(y, p, labels=V):
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    d = dict(n=len(y), accuracy=accuracy_score(y, pred), macro_f1=f1.mean(),
             weighted_f1=f1_score(y, pred, labels=[0, 1, 2], average="weighted", zero_division=0),
             kappa=cohen_kappa_score(y, pred), log_loss=-np.mean(np.log(np.clip(p[np.arange(len(y)), y], EPS, 1))),
             ece=ece(p, y))
    for i, l in enumerate(labels):
        d[f"{l}_P"], d[f"{l}_R"], d[f"{l}_F1"] = pr[i], rc[i], f1[i]
        d[f"pred_share_{l}"] = (pred == i).mean()
    return d


def _f1s(y, pred):
    # exact per-class F1 from a 3x3 confusion matrix (same definition as sklearn, zero_division=0);
    # used instead of f1_score inside the bootstrap loops for speed
    cm = np.bincount(3 * y + pred, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    return np.divide(2 * tp, denom, out=np.zeros(3), where=denom > 0)


def mf1(y, pred):
    return _f1s(y, pred).mean()


def negf1(y, pred):
    return _f1s(y, pred)[0]


def acc(y, pred):
    return (y == pred).mean()


def main():
    os.makedirs(OUT, exist_ok=True)
    gf = pd.read_csv(f"{H}/gold_folds.csv")
    files = sorted(glob.glob(f"{A}/oof_*.csv"))
    names = [os.path.basename(f)[4:-4] for f in files]
    oof = {n: pd.read_csv(f).set_index("id").loc[gf.gold_id] for n, f in zip(names, files)}
    y = oof[names[0]].label.map({v: i for i, v in enumerate(V)}).values
    P = {n: d[["p0", "p1", "p2"]].values for n, d in oof.items()}
    for n, d in oof.items():
        assert (d.label.map({v: i for i, v in enumerate(V)}).values == y).all(), n

    met = pd.DataFrame([dict(model=n, **metrics(y, P[n])) for n in names]).set_index("model")
    met.to_csv(f"{OUT}/metrics.csv")

    host, ep, fold = gf.host.values, gf.episode_id.values, gf.fold.values
    rng = np.random.default_rng(2026)

    def boots(groups):
        ug = np.unique(groups)
        ix = {g: np.where(groups == g)[0] for g in ug}
        return [np.concatenate([ix[g] for g in rng.choice(ug, len(ug), replace=True)]) for _ in range(NB)]
    B = {"host": boots(host), "episode": boots(ep)}
    pred = {n: P[n].argmax(1) for n in names}
    fns = {"macro_f1": mf1, "negative_f1": negf1, "accuracy": acc}

    ci = []
    for n in names:
        for bn, bs in B.items():
            for mn, fn in fns.items():
                v = np.array([fn(y[i], pred[n][i]) for i in bs])
                ci.append(dict(model=n, cluster=bn, metric=mn, value=fn(y, pred[n]),
                               lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5)))
    pd.DataFrame(ci).to_csv(f"{OUT}/metric_ci.csv", index=False)

    refs = ["baseline_zeroshot_cardiff_xlmr_multi", "baseline_llm2_seed0_trainonly", "baseline_majority"]
    rows = []
    for n in names:
        rl = list(refs)
        if "__" in n and not n.endswith("__S0"):
            rl = [n.split("__")[0] + "__S0"] + rl
        for r in rl:
            if r == n:
                continue
            for bn, bs in B.items():
                for mn, fn in fns.items():
                    v = np.array([fn(y[i], pred[n][i]) - fn(y[i], pred[r][i]) for i in bs])
                    rows.append(dict(model=n, reference=r, cluster=bn, metric=mn, diff=fn(y, pred[n]) - fn(y, pred[r]),
                                     lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5), p_le0=float((v <= 0).mean())))
    pdf = pd.DataFrame(rows); pdf.to_csv(f"{OUT}/paired_differences.csv", index=False)

    pf = pd.DataFrame([dict(model=n, fold=f, n_turns=int((fold == f).sum()),
                            hosts=", ".join(sorted(set(host[fold == f])))[:60], macro_f1=mf1(y[fold == f], pred[n][fold == f]))
                       for n in names for f in range(5)])
    pf.to_csv(f"{OUT}/per_fold.csv", index=False)

    keep = gf.gold_id.values != "s215"
    pd.DataFrame([dict(model=n, macro_f1_all=mf1(y, pred[n]), macro_f1_without_s215=mf1(y[keep], pred[n][keep]))
                  for n in names]).to_csv(f"{OUT}/sensitivity_no_s215.csv", index=False)

    lm = []
    for tag in ("llmtest", "llmval"):
        for f in sorted(glob.glob(f"{A}/{tag}_*.csv")):
            d = pd.read_csv(f)
            yy = d.label.map({v: i for i, v in enumerate(V)}).values
            lm.append(dict(model=os.path.basename(f)[len(tag) + 1:-4], set=tag,
                           **{k: v for k, v in metrics(yy, d[["p0", "p1", "p2"]].values).items()
                              if k in ("n", "accuracy", "macro_f1", "kappa", "negative_F1")}))
    pd.DataFrame(lm).to_csv(f"{OUT}/llm_label_metrics.csv", index=False)

    ar = []
    for ck in ("arousal_5000_seed2", "llm2_arousal"):
        for s in ("gold", "llmtest"):
            d = pd.read_csv(f"{H}/s0/probs_{ck}_{s}.csv")
            yy = d.label.map({v: i for i, v in enumerate(AR)}).values
            m = metrics(yy, d[["p0", "p1", "p2"]].values, labels=AR)
            maj = np.bincount(yy, minlength=3).argmax()
            ar.append(dict(checkpoint=ck, set=s, **{k: m[k] for k in ("n", "accuracy", "macro_f1", "kappa", "low_F1",
                                                                     "medium_F1", "high_F1")},
                           majority_accuracy=(yy == maj).mean(), label_counts=json.dumps(np.bincount(yy, minlength=3).tolist())))
    pd.DataFrame(ar).to_csv(f"{OUT}/arousal_exploratory.csv", index=False)

    v = pd.read_csv(f"{H}/s0/probs_valence_1783_seed2_llmval.csv")
    yy = v.label.map({k: i for i, k in enumerate(V)}).values
    dev = json.load(open(f"{S}/llm_scaling_exp/development_selected.json"))["valence"]["val_macro_f1"]
    json.dump(dict(recomputed_val_macro_f1=mf1(yy, v[["p0", "p1", "p2"]].values.argmax(1)), recorded_val_macro_f1=dev),
              open(f"{OUT}/s0_reproduction.json", "w"), indent=2)

    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 60)
    cols = ["accuracy", "macro_f1", "weighted_f1", "kappa", "negative_F1", "neutral_F1", "positive_F1", "log_loss", "ece"]
    print(met[cols].round(3).to_string())
    h = pdf[(pdf.cluster == "host") & (pdf.metric == "macro_f1")]
    print(h.round(3).to_string(index=False))
    print(pd.DataFrame(lm).round(3).to_string(index=False))
    print(pd.DataFrame(ar).round(3).to_string(index=False))
    print(open(f"{OUT}/s0_reproduction.json").read())


if __name__ == "__main__":
    main()
