#!/usr/bin/env python3
"""Final question-type evaluation (CPU): B1 three-seed ensemble, each seed, v1 baseline, majority class; sealed LLM test (797) and human gold
(120; plus 107 development-host and 13 unseen-host items). Reference labels = the labels in those files (v2 LLM labels / human labels).
Outputs: results/question_type_v2/final/evaluation/*.csv. Nothing is tuned here."""
import os
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score, f1_score, log_loss, precision_recall_fscore_support, confusion_matrix
F = "results/question_type_v2/final"; O = f"{F}/evaluation"; os.makedirs(O, exist_ok=True)
L = ["closed", "open", "leading", "personal", "professional", "challenge"]; P_ = [f"p_{l}" for l in L]; K = range(6)


def stat(y, p):
    c = np.bincount(6 * y + p, minlength=36).reshape(6, 6).astype(float); n = c.sum(); tp = np.diag(c); d = c.sum(0) + c.sum(1)
    f = np.where(d > 0, 2 * tp / np.maximum(d, 1), 0); po = tp.sum() / n; pe = (c.sum(0) * c.sum(1)).sum() / n ** 2
    pres = c.sum(1) > 0
    return np.r_[po, f.mean(), (f * c.sum(1)).sum() / n, (tp[pres] / c.sum(1)[pres]).mean(), (po - pe) / (1 - pe) if pe < 1 else np.nan, f]


SN = ["accuracy", "macro_f1", "weighted_f1", "balanced_accuracy", "kappa"] + [f"F1_{l}" for l in L]
hs = pd.read_csv("results/question_type_v2/host_split.csv").set_index("host_id").split
n_ = lambda s: s.astype(str).str.lower().str.replace(r"[^\w ]", "", regex=True).str.split().str.join(" ")
seed = pd.read_csv("results/question_type_analysis/question_type_seed_labeled.csv")
M, PC, CM, PR, CAL = [], [], [], [], []
for ds, path in (("test", "results/question_type_v2/final_prep/test_llm_usable.csv"), ("gold", "results/question_type_v2/gold.csv")):
    d = pd.read_csv(path).set_index("qid"); y = d.label.map(L.index).values
    C = {f"seed{s}": pd.read_csv(f"{F}/B1_seed{s}/predictions_{ds}.csv").set_index("qid").loc[d.index, P_].values for s in (42, 43, 44)}
    C = {"ensemble": np.mean(list(C.values()), axis=0), **C, "v1": pd.read_csv(f"{F}/v1_baseline/predictions_{ds}.csv").set_index("qid").loc[d.index, P_].values}
    pd.DataFrame({k: np.array(L)[v.argmax(1)] for k, v in C.items()}, index=d.index).assign(label=d.label, host_id=d.host_id).to_csv(f"{O}/predicted_labels_{ds}.csv")
    sub = {"all": np.ones(len(d), bool)}
    if ds == "gold":
        sub["unseen_hosts_13"] = d.host_id.map(hs).eq("test").values; sub["development_hosts_107"] = ~sub["unseen_hosts_13"]
    else:
        sub["excl_v1_training_text"] = ~n_(d.text).isin(n_(seed.text)).values
    for sn, mk in sub.items():
        yy = y[mk]; cl = {"host": d.host_id.astype(str).values[mk]}
        if "episode_id" in d: cl["episode"] = d.episode_id.astype(str).values[mk]
        rng = np.random.default_rng(20261130); bs = {}
        for c, g in cl.items():
            u = np.unique(g); ix = {h: np.where(g == h)[0] for h in u}; bs[c] = [np.concatenate([ix[h] for h in rng.choice(u, len(u))]) for _ in range(2000)]
        bs["question"] = [rng.integers(0, len(yy), len(yy)) for _ in range(2000)]
        maj = np.bincount(yy, minlength=6).argmax(); preds = {k: v[mk].argmax(1) for k, v in C.items()}; preds["majority_class"] = np.full(len(yy), maj)
        for k, p in preds.items():
            r = dict(dataset=ds, subset=sn, model=k, n=len(yy), n_hosts=len(np.unique(cl["host"])), **dict(zip(SN, stat(yy, p))))
            if k in C: r["log_loss"] = log_loss(yy, np.clip(C[k][mk], 1e-7, 1) / np.clip(C[k][mk], 1e-7, 1).sum(1, keepdims=True), labels=list(K))
            for c, dd in bs.items():
                Z = np.array([stat(yy[s], p[s]) for s in dd])
                for j, nm in enumerate(SN):
                    r[f"{nm}_{c}_lo"], r[f"{nm}_{c}_hi"] = np.nanpercentile(Z[:, j], [2.5, 97.5])
            M.append(r)
            pr, rc, f, sp = precision_recall_fscore_support(yy, p, labels=list(K), zero_division=0)
            for i, l in enumerate(L):
                PC.append(dict(dataset=ds, subset=sn, model=k, cls=l, precision=pr[i], recall=rc[i], f1=f[i], support=int(sp[i]), predicted=int((p == i).sum())))
            cm = confusion_matrix(yy, p, labels=list(K))
            CM += [dict(dataset=ds, subset=sn, model=k, true=L[i], pred=L[j], n=int(cm[i, j])) for i in K for j in K]
        a, b = preds["ensemble"], preds["v1"]; n10, n01 = int(((a == yy) & (b != yy)).sum()), int(((a != yy) & (b == yy)).sum())
        r = dict(dataset=ds, subset=sn, n=len(yy), only_ensemble_correct=n10, only_v1_correct=n01, mcnemar_p=binomtest(n10, n10 + n01, .5).pvalue if n10 + n01 else 1.0)
        for j, nm in enumerate(SN): r[f"d_{nm}"] = (stat(yy, a) - stat(yy, b))[j]
        for c, dd in bs.items():
            Z = np.array([stat(yy[s], a[s]) - stat(yy[s], b[s]) for s in dd])
            for j, nm in enumerate(SN): r[f"d_{nm}_{c}_lo"], r[f"d_{nm}_{c}_hi"] = np.nanpercentile(Z[:, j], [2.5, 97.5])
        PR.append(r)
    if ds == "test":   # per-host accuracy on the test hosts
        d.assign(ok=(preds_all := C["ensemble"].argmax(1)) == y, ok_v1=C["v1"].argmax(1) == y).groupby("host_id").agg(n=("ok", "size"), acc=("ok", "mean"), acc_v1=("ok_v1", "mean")).to_csv(f"{O}/per_host_test.csv")
M = pd.DataFrame(M); M.to_csv(f"{O}/metrics.csv", index=False); pd.DataFrame(PC).to_csv(f"{O}/per_class.csv", index=False); pd.DataFrame(CM).to_csv(f"{O}/confusions.csv", index=False)
PR = pd.DataFrame(PR); PR.to_csv(f"{O}/paired_vs_v1.csv", index=False)
M[M.model.str.startswith("seed")].groupby(["dataset", "subset"])[["accuracy", "macro_f1", "kappa"]].agg(["mean", "std", "min", "max"]).to_csv(f"{O}/seed_variability.csv")
pd.set_option("display.width", 250, "display.max_columns", 40)
print(M[["dataset", "subset", "model", "n", "n_hosts"] + SN[:5] + ["macro_f1_host_lo", "macro_f1_host_hi"]].round(3).to_string(index=False))
print(PR[["dataset", "subset", "n", "d_accuracy", "d_macro_f1", "d_macro_f1_host_lo", "d_macro_f1_host_hi", "mcnemar_p"]].round(4).to_string(index=False))
