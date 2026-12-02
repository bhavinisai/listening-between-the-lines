#!/usr/bin/env python3
"""
One-time final evaluation of the frozen 5k XLM-R large no-context seed ensemble (CPU).
  eval_final.py gold   400 human labels (reused development data, one annotator; rows 250-399 suspected alignment problem)
  eval_final.py bench  1,206 sealed LLM-labelled turns (revised labels; plus ORIGINAL LLM labels where they exist, and rows where
                       both annotation passes agreed)
Reference sets and subsets are always reported separately. Probabilities are averaged over seeds 0-2; argmax, no tuning.
Candidates: new ensemble, its three seeds, retained corpus scorer (llm2), retained frozen checkpoint (valence_1783_seed2 /
arousal_5000_seed2), majority class (predicts the majority class of the evaluated subset; probability 1 for that class, so its
log-loss/ECE are not reported).
Outputs: results/sentiment/v3/eval_<set>_final/{metrics,paired,confusions,subset_counts}.csv, predictions_<task>.csv, calibration_bins.csv
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, log_loss, precision_recall_fscore_support, confusion_matrix

L = {"valence": ["negative", "neutral", "positive"], "arousal": ["low", "medium", "high"]}
S0 = "results/sentiment/human_adapt/s0"
FROZEN = {"valence": "valence_1783_seed2", "arousal": "arousal_5000_seed2"}
B, LAB3 = 2000, [0, 1, 2]


def ece(y, P, bins=15):
    conf, ok = P.max(1), P.argmax(1) == y
    e, ed = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(ed[:-1], ed[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return e


def mf1(y, p):
    return f1_score(y, p, labels=LAB3, average="macro", zero_division=0)


def fast_stats(y, p):
    """accuracy, macro-F1 (fixed 3 classes), kappa, F1 of class 0/2 from a confusion matrix (fast for bootstrap)"""
    c = np.bincount(3 * y + p, minlength=9).reshape(3, 3).astype(float); n = c.sum()
    tp = np.diag(c); d = c.sum(0) + c.sum(1); f = np.where(d > 0, 2 * tp / np.maximum(d, 1), 0)
    po = tp.sum() / n; pe = (c.sum(0) * c.sum(1)).sum() / n ** 2
    return np.array([po, f.mean(), (po - pe) / (1 - pe) if pe < 1 else np.nan, f[0], f[1], f[2]])


SN = ["acc", "macro_f1", "kappa", "F1_c0", "F1_c1", "F1_c2"]


def draws(groups, rng):
    u = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in u}
    return [np.concatenate([idx[g] for g in rng.choice(u, len(u))]) for _ in range(B)]


def point(y, P, labs, prob=True):
    p = P.argmax(1)
    pr, rc, f, sp = precision_recall_fscore_support(y, p, labels=LAB3, zero_division=0)
    d = dict(n=len(y), accuracy=(y == p).mean(), macro_f1=f.mean(), weighted_f1=f1_score(y, p, labels=LAB3, average="weighted", zero_division=0),
             balanced_accuracy=rc[sp > 0].mean(), kappa=fast_stats(y, p)[2],
             log_loss=log_loss(y, np.clip(P, 1e-7, 1) / np.clip(P, 1e-7, 1).sum(1, keepdims=True), labels=LAB3) if prob else np.nan, ece=ece(y, P) if prob else np.nan)
    for i, c in enumerate(labs):
        d.update({f"P_{c}": pr[i], f"R_{c}": rc[i], f"F1_{c}": f[i], f"n_{c}": int(sp[i]), f"npred_{c}": int((p == i).sum())})
    return d


def load(which):
    """returns per task: frame (index id, columns y, host, episode, subsets...), dict name->P"""
    out = {}
    if which == "gold":
        g = pd.read_csv("results/sentiment/gold_sheet_labeled.csv"); assert len(g) == 400
        g["host"] = g.gold_id.map(pd.read_csv("results/sentiment/human_adapt/gold_folds.csv").set_index("gold_id").host)
        assert g.host.notna().all()
        g = g.set_index("gold_id")
        sub = {"all_400": np.ones(400, bool), "rows_0_249": np.arange(400) < 250, "rows_250_399": np.arange(400) >= 250}
        for t in L:
            D = {}
            for s in range(3):
                x = pd.read_csv(f"results/sentiment/v3/eval/gold_L_T5k_{t}_s{s}.csv"); assert (x.task == t).all()
                D[f"new_s{s}"] = x.set_index("item_id").loc[g.index, ["p0", "p1", "p2"]].values
            for nm, f in (("retained_llm2", f"llm2_{t}"), ("retained_frozen", FROZEN[t])):
                D[nm] = pd.read_csv(f"{S0}/probs_{f}_gold.csv").set_index("id").loc[g.index, ["p0", "p1", "p2"]].values
            out[t] = (g, {"human": (g[t], sub)}, D)
    else:
        b = pd.read_csv("results/sentiment/v3/eval_bench/bench_final.csv", low_memory=False).set_index("item_id"); assert len(b) == 1206
        for t in L:
            D = {}
            rd = lambda n: pd.read_csv(f"results/sentiment/v3/eval_bench/probs_{n}.csv").set_index("item_id").loc[b.index, ["p0", "p1", "p2"]].values
            for s in range(3):
                D[f"new_s{s}"] = rd(f"L_T5k_{t}_s{s}")
            c = ["ft_neg", "ft_neu", "ft_pos"] if t == "valence" else ["ar_low", "ar_med", "ar_high"]
            R = b[c].values.astype(float); D["retained_llm2"] = R / R.sum(1, keepdims=True)
            D["retained_frozen"] = rd(FROZEN[t])
            old = b[f"old_{t}"]; ag = b[f"{t}_agree"].astype(str).eq("True").values
            rel = old.isin(L[t]).values
            full = b[t].isin(L[t]).values
            # ORIGINAL reference is only defined on the re-labelled test turns; on them the revised reference is shown too
            out[t] = (b, {"revised": (b[t], {"all_1206": full, "passes_agreed": full & ag, "random_200": full & b.stratum.eq("random").values, "relabelled_test_turns": full & rel}),
                          "original": (old, {"relabelled_test_turns": rel})}, D)
    return out


def main(which):
    O = f"results/sentiment/v3/eval_{which}_final"; os.makedirs(O, exist_ok=True)
    M, PR, CM, CAL = [], [], [], []
    for t, (df, refs, D) in load(which).items():
        D = {k: np.asarray(v, float) / np.asarray(v, float).sum(1, keepdims=True) for k, v in D.items()}
        assert all(np.isfinite(v).all() and v.shape == (len(df), 3) for v in D.values())
        D = {"new_ensemble": np.mean([D[f"new_s{s}"] for s in range(3)], axis=0), **D}
        pd.DataFrame({f"{k}_{c}": v[:, i] for k, v in D.items() for i, c in enumerate(L[t])}, index=df.index).to_csv(f"{O}/predictions_{t}.csv")
        for rname, (lab, subs) in refs.items():
            for sname, mask in subs.items():
                mk = np.asarray(mask); y = lab[mk].map(L[t].index).astype(int).values
                maj = np.bincount(y, minlength=3).argmax(); C = {**{k: v[mk] for k, v in D.items()}, "majority_class": np.eye(3)[np.full(len(y), maj)]}
                cl = {"host": df.host.astype(str).values[mk], "episode": df.episode_id.astype(str).values[mk]}
                rng = np.random.default_rng(20261130)
                bs = {c: draws(g, rng) for c, g in cl.items()}
                for k, P in C.items():
                    r = dict(task=t, reference=rname, subset=sname, model=k, **point(y, P, L[t], k != "majority_class"))
                    for c, dd in bs.items():
                        Z = np.array([fast_stats(y[s], P.argmax(1)[s]) for s in dd]); r[f"n_{c}_clusters"] = len(np.unique(cl[c]))
                        for j, nm in enumerate(SN):
                            r[f"{nm}_{c}_lo"], r[f"{nm}_{c}_hi"] = np.nanpercentile(Z[:, j], [2.5, 97.5])
                    M.append(r)
                    cm = confusion_matrix(y, P.argmax(1), labels=LAB3)
                    for i in range(3):
                        for j in range(3):
                            CM.append(dict(task=t, reference=rname, subset=sname, model=k, true=L[t][i], pred=L[t][j], n=int(cm[i, j])))
                    if k != "majority_class":
                        conf, ok = P.max(1), P.argmax(1) == y
                        for lo in np.arange(0.3, 1.0, 0.1):
                            q = (conf > lo) & (conf <= lo + 0.1 + 1e-9)
                            if q.any():
                                CAL.append(dict(task=t, reference=rname, subset=sname, model=k, lo=lo, n=int(q.sum()), conf=conf[q].mean(), acc=ok[q].mean()))
                a = C["new_ensemble"].argmax(1)
                for k in ("retained_llm2", "retained_frozen", "majority_class"):
                    p = C[k].argmax(1); ca, cb = (a == y), (p == y); n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
                    r = dict(task=t, reference=rname, subset=sname, a="new_ensemble", b=k, n=len(y), only_a_correct=n10, only_b_correct=n01,
                             mcnemar_p=binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0)
                    d0 = fast_stats(y, a) - fast_stats(y, p)
                    for j, nm in enumerate(SN):
                        r[f"d_{nm}"] = d0[j]
                    for c, dd in bs.items():
                        Z = np.array([fast_stats(y[s], a[s]) - fast_stats(y[s], p[s]) for s in dd])
                        for j, nm in enumerate(SN):
                            r[f"d_{nm}_{c}_lo"], r[f"d_{nm}_{c}_hi"] = np.nanpercentile(Z[:, j], [2.5, 97.5])
                    if k != "majority_class":
                        lp = [-np.log(np.clip(C[m][np.arange(len(y)), y], 1e-7, 1)) for m in ("new_ensemble", k)]; dl = lp[0] - lp[1]
                        r["d_log_loss"] = dl.mean(); z = [dl[s].mean() for s in bs["host"]]; r["d_log_loss_host_lo"], r["d_log_loss_host_hi"] = np.percentile(z, [2.5, 97.5])
                    PR.append(r)
    M, PR = pd.DataFrame(M), pd.DataFrame(PR)
    M.to_csv(f"{O}/metrics.csv", index=False); PR.to_csv(f"{O}/paired.csv", index=False)
    pd.DataFrame(CM).to_csv(f"{O}/confusions.csv", index=False); pd.DataFrame(CAL).to_csv(f"{O}/calibration_bins.csv", index=False)
    sd = M[M.model.str.match(r"new_s\d")].groupby(["task", "reference", "subset"])[["accuracy", "macro_f1", "kappa"]].agg(["mean", "std"]); sd.to_csv(f"{O}/seed_variability.csv")
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
    print(M[["task", "reference", "subset", "model", "n", "accuracy", "macro_f1", "weighted_f1", "balanced_accuracy", "kappa", "log_loss", "ece", "macro_f1_host_lo", "macro_f1_host_hi"]].round(3).to_string(index=False))
    print(PR[["task", "reference", "subset", "b", "d_acc", "d_macro_f1", "d_macro_f1_host_lo", "d_macro_f1_host_hi", "d_macro_f1_episode_lo", "d_macro_f1_episode_hi", "d_kappa", "mcnemar_p", "d_log_loss"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
