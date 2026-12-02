#!/usr/bin/env python3
"""
Development-set evaluation of v3 runs (CPU). Uses only DEV (LLM-validation episodes); never BENCH, the
sealed LLM test set or human gold.

For every run under results/sentiment/v3/runs/<name>_s<seed>/ with dev_probs.csv:
  metrics vs REVISED dev labels (all DEV rows) and vs ORIGINAL labels (the 256 previously labeled DEV rows)
  per config: seed mean/sd, probability-averaged seed ensemble; episode-cluster bootstrap CI;
  paired difference vs the retained scorer (llm2_valence / llm2_arousal probabilities on the same turns).
Outputs: results/sentiment/v3/eval/dev_runs.csv, dev_configs.csv, dev_paired.csv
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, log_loss, precision_recall_fscore_support

R = "results/sentiment/v3/runs"
O = "results/sentiment/v3/eval"
L = {"valence": ["negative", "neutral", "positive"], "arousal": ["low", "medium", "high"]}
RNG = np.random.default_rng(3)


def ece(y, P, bins=15):
    conf, pred = P.max(1), P.argmax(1)
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def metrics(y, P, labs):
    p = P.argmax(1)
    pr, rc, f, _ = precision_recall_fscore_support(y, p, labels=[0, 1, 2], zero_division=0)
    d = dict(n=len(y), acc=float((y == p).mean()), bal_acc=float(balanced_accuracy_score(y, p)),
             macro_f1=float(f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0)),
             weighted_f1=float(f1_score(y, p, labels=[0, 1, 2], average="weighted", zero_division=0)),
             kappa=float(cohen_kappa_score(y, p, labels=[0, 1, 2])),
             log_loss=float(log_loss(y, np.clip(P, 1e-7, 1), labels=[0, 1, 2])), ece=ece(y, P))
    for i, c in enumerate(labs):
        d.update({f"P_{c}": pr[i], f"R_{c}": rc[i], f"F1_{c}": f[i]})
    return d


def boot_ci(y, P, ep, fn, reps=2000):
    u = np.unique(ep); idx = {e: np.where(ep == e)[0] for e in u}
    vals = []
    for _ in range(reps):
        s = np.concatenate([idx[e] for e in RNG.choice(u, len(u))])
        vals.append(fn(y[s], P[s]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mf1(y, P):
    return f1_score(y, P.argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)


def main():
    os.makedirs(O, exist_ok=True)
    man = pd.read_csv("results/sentiment/v3/large/manifest.csv", low_memory=False).set_index("item_id")
    dev = {t: pd.read_csv(f"results/sentiment/v3/large/datasets/dev_{t}.csv").set_index("item_id") for t in L}
    runs, rows = {}, []
    for d in sorted(glob.glob(f"{R}/*/dev_probs.csv")):
        name = os.path.basename(os.path.dirname(d))
        cfg = json.load(open(f"{os.path.dirname(d)}/config.json"))
        t = cfg["task"]
        p = pd.read_csv(d).set_index("item_id")
        runs[name] = (t, p)
        y = dev[t].label.map(L[t].index).reindex(p.index).values
        P = p[["p0", "p1", "p2"]].values
        r = dict(run=name, config=re.sub(r"_s\d+$", "", name), task=t, reference="revised", best_epoch=cfg.get("best_epoch"),
                 minutes=cfg.get("minutes"), n_train=cfg.get("n_train"), **metrics(y, P, L[t]))
        rows.append(r)
        o = man.loc[p.index, f"old_{t}"]
        m = o.isin(L[t]).values
        if m.sum():
            rows.append(dict(run=name, config=r["config"], task=t, reference="original", **metrics(o[m].map(L[t].index).values, P[m], L[t])))
    # retained scorer on the same DEV rows
    for t in L:
        cols = ["ft_neg", "ft_neu", "ft_pos"] if t == "valence" else ["ar_low", "ar_med", "ar_high"]
        P = man.loc[dev[t].index, cols].values.astype(float)
        P = P / P.sum(1, keepdims=True)
        y = dev[t].label.map(L[t].index).values
        rows.append(dict(run=f"retained_llm2_{t}", config=f"retained_llm2_{t}", task=t, reference="revised", **metrics(y, P, L[t])))
        o = man.loc[dev[t].index, f"old_{t}"]; m = o.isin(L[t]).values
        rows.append(dict(run=f"retained_llm2_{t}", config=f"retained_llm2_{t}", task=t, reference="original",
                         **metrics(o[m].map(L[t].index).values, P[m], L[t])))
        runs[f"retained_llm2_{t}"] = (t, pd.DataFrame(P, index=dev[t].index, columns=["p0", "p1", "p2"]))
    R_ = pd.DataFrame(rows)
    R_.to_csv(f"{O}/dev_runs.csv", index=False)
    # per config: seed stats + ensemble + CI + paired vs retained
    cf, pr = [], []
    for (c, t), g in R_[R_.reference == "revised"].groupby(["config", "task"]):
        names = g.run.tolist()
        P = np.mean([runs[n][1].reindex(dev[t].index)[["p0", "p1", "p2"]].values for n in names], axis=0)
        y = dev[t].label.map(L[t].index).values
        ep = man.loc[dev[t].index, "episode_id"].values
        em = metrics(y, P, L[t])
        lo, hi = boot_ci(y, P, ep, mf1)
        d = dict(config=c, task=t, seeds=len(names), macro_f1_mean=g.macro_f1.mean(), macro_f1_sd=g.macro_f1.std(ddof=1) if len(g) > 1 else np.nan,
                 **{f"ens_{k}": v for k, v in em.items()}, ens_macro_f1_ci_lo=lo, ens_macro_f1_ci_hi=hi)
        cf.append(d)
        if not c.startswith("retained"):
            Pr = runs[f"retained_llm2_{t}"][1].reindex(dev[t].index)[["p0", "p1", "p2"]].values
            diff = mf1(y, P) - mf1(y, Pr)
            u = np.unique(ep); idx = {e: np.where(ep == e)[0] for e in u}; ds = []
            for _ in range(2000):
                s = np.concatenate([idx[e] for e in RNG.choice(u, len(u))]); ds.append(mf1(y[s], P[s]) - mf1(y[s], Pr[s]))
            pr.append(dict(config=c, task=t, vs="retained_llm2", diff_macro_f1=diff, ci_lo=np.percentile(ds, 2.5), ci_hi=np.percentile(ds, 97.5)))
    pd.DataFrame(cf).to_csv(f"{O}/dev_configs.csv", index=False)
    pd.DataFrame(pr).to_csv(f"{O}/dev_paired.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    cols = ["config", "task", "seeds", "macro_f1_mean", "macro_f1_sd", "ens_macro_f1", "ens_macro_f1_ci_lo", "ens_macro_f1_ci_hi", "ens_acc", "ens_kappa"]
    print(pd.DataFrame(cf)[cols].round(3).sort_values(["task", "ens_macro_f1"]).to_string(index=False))
    print(pd.DataFrame(pr).round(3).to_string(index=False))
    orig = R_[R_.reference == "original"].groupby(["config", "task"])[["macro_f1", "kappa"]].mean().round(3)
    print("vs ORIGINAL labels (256 DEV rows):"); print(orig.to_string())


if __name__ == "__main__":
    main()
