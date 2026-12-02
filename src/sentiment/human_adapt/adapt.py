#!/usr/bin/env python3
"""
CPU human-adaptation methods for VALENCE on top of saved S0 outputs (no network training).

Every fitted quantity uses only the outer-training folds of the frozen host-grouped folds
(gold_folds.csv). Hyperparameters are chosen by inner leave-one-training-fold-out CV
(host-grouped) on pooled inner out-of-fold macro-F1; ties go to the earlier grid entry
(grids are listed simplest-first). Each method is tied to ONE checkpoint, whose
probabilities or head representations it uses.

Methods (per checkpoint C in {valence_1783_seed2, llm2_valence}):
    S0           C's probabilities, argmax
    S1a          prior correction, alpha = 1:  p * (pi_gold_train / pi_C_train)  (renormalised)
    S1b          prior correction, alpha tuned on {0, .25, .5, .75, 1, 1.25, 1.5}
    S2a          temperature scaling (NLL fit; does not change the argmax)
    S2b          vector scaling: softmax(log p / T + b), b_negative-relative (NLL fit)
    S4a          multinomial logistic regression on C's frozen head representation
                 (standardised; C in {0.01, 0.1, 1, 10} x class_weight in {none, balanced})
    S6a          S2a then S1 prior correction with alpha tuned (temperature refit inside each inner split)
    S6b          S4a features + C's log-probabilities (stacking), same grid as S4a
pi_gold_train = smoothed class frequencies of the outer-training human labels (never the test fold);
pi_C_train = label prior of the LLM-majority training set of checkpoint C.
No dyad-, gender- or role-specific parameter exists in any method.

Baselines on the same folds (no fitting except the majority prior): majority (outer-training
prior), zero-shot cardiff_xlmr_multi, first LLM-trained cardiff model (deleted; saved gold
predictions), llm2 seed-0 train-only no-context model (saved gold / LLM-test predictions).

LLM-label trade-off: each outer-fold fitted transform is applied to C's LLM-test and
LLM-validation outputs; probabilities are averaged over the five folds.

Outputs: results/sentiment/human_adapt/adapt/{oof,llmtest,llmval}_<model>.csv, choices.json
"""

import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
S = "results/sentiment"
H = os.environ.get("HUMAN_ADAPT_DIR", f"{S}/human_adapt")  # override only for smoke tests
OUT = f"{H}/adapt"
V = ["negative", "neutral", "positive"]
CKPTS = ["valence_1783_seed2", "llm2_valence"]
ALPHAS = [0, .25, .5, .75, 1, 1.25, 1.5]
LR_GRID = [(c, w) for w in (None, "balanced") for c in (0.01, 0.1, 1, 10)]
EPS = 1e-7


def mf1(y, p):
    return f1_score(y, p.argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)


def norm(p):
    return p / p.sum(1, keepdims=True)


def prior_correct(p, pt, ps, a):
    return norm(p * (pt / ps) ** a)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(p, y):
    return -np.mean(np.log(np.clip(p[np.arange(len(y)), y], EPS, 1)))


def fit_T(lp, y):
    r = minimize_scalar(lambda lt: nll(softmax(lp / np.exp(lt)), y), bounds=(np.log(0.05), np.log(20)), method="bounded")
    return float(np.exp(r.x))


def fit_vec(lp, y):
    def f(th):
        return nll(softmax(lp / np.exp(th[0]) + np.r_[0.0, th[1:]]), y)
    th = minimize(f, np.zeros(3), method="L-BFGS-B").x
    return float(np.exp(th[0])), np.r_[0.0, th[1:]]


def prior_of(y, k=3, smooth=1.0):
    c = np.bincount(y, minlength=k) + smooth
    return c / c.sum()


def lr_fit(X, y, c, w):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight=w, max_iter=5000))
    return m.fit(X, y)


def inner_select(idx_tr, fold, grid, fit_predict):
    """Pick the grid entry with the best pooled inner OOF macro-F1 (leave-one-training-fold-out)."""
    folds = sorted(set(fold[idx_tr]))
    scores = []
    for g in grid:
        pred = np.zeros((len(idx_tr), 3))
        for v in folds:
            m_va = fold[idx_tr] == v
            pred[m_va] = fit_predict(g, idx_tr[~m_va], idx_tr[m_va])
        scores.append(mf1(Y[idx_tr], pred))
    best = int(np.argmax(scores))      # first maximum = simplest-first tie-break
    return grid[best], [round(s, 4) for s in scores]


def main():
    global Y
    os.makedirs(OUT, exist_ok=True)
    gf = pd.read_csv(f"{H}/gold_folds.csv")
    gold = pd.read_csv(f"{S}/gold_sheet_labeled.csv")[["gold_id", "valence"]]
    base = gf.merge(gold, on="gold_id")
    Y = base.valence.map({v: i for i, v in enumerate(V)}).values
    fold = base.fold.values
    ids = base.gold_id.values
    choices = {}

    def save(name, oof, test=None, val=None):
        d = pd.DataFrame({"id": ids, "fold": fold, "label": base.valence.values})
        d[["p0", "p1", "p2"]] = oof
        d.to_csv(f"{OUT}/oof_{name}.csv", index=False)
        for tag, x in (("llmtest", test), ("llmval", val)):
            if x is not None:
                x.to_csv(f"{OUT}/{tag}_{name}.csv", index=False)

    # ---------- source priors of the two checkpoints (LLM-majority training labels)
    sc = pd.read_csv(f"{S}/llm_labels3/scaling_train_sets.csv", usecols=["in_1783", "valence_maj"])
    lab = pd.read_csv(f"{S}/llm_ft2/labels_majority_split.csv", usecols=["split", "valence_maj"])
    src = {"valence_1783_seed2": sc[(sc.in_1783 == 1) & sc.valence_maj.notna()].valence_maj,
           "llm2_valence": lab[lab.split.isin(["train", "val"]) & lab.valence_maj.notna()].valence_maj}
    pi_src = {k: v.value_counts(normalize=True).reindex(V).values for k, v in src.items()}
    choices["source_priors"] = {k: dict(zip(V, np.round(v, 4))) for k, v in pi_src.items()}

    # ---------- baselines
    maj = np.zeros((len(Y), 3))
    for f in range(5):
        maj[fold == f] = prior_of(Y[fold != f], smooth=0)
    save("baseline_majority", maj)
    zs = pd.read_csv(f"{S}/gold_model_probs.csv").set_index("gold_id").loc[ids]
    save("baseline_zeroshot_cardiff_xlmr_multi", zs[[f"cardiff_xlmr_multi__{k}" for k in ("neg", "neu", "pos")]].values)
    fl = pd.read_csv(f"{S}/llm_ft/gold_preds_valence_cardiff.csv").set_index("gold_id").loc[ids]
    assert (fl.gold.values == base.valence.values).all()
    save("baseline_first_llm_cardiff", fl[["p0", "p1", "p2"]].values)
    l2 = pd.read_csv(f"{S}/llm_ft2/gold_preds_valence_no_context.csv").set_index("gold_id").loc[ids]
    l2t = pd.read_csv(f"{S}/llm_ft2/test_preds_valence_no_context.csv")
    save("baseline_llm2_seed0_trainonly", l2[["p0", "p1", "p2"]].values,
         test=pd.DataFrame({"id": l2t.turn_id, "label": [V[i] for i in l2t.y], "p0": l2t.p0, "p1": l2t.p1, "p2": l2t.p2}))

    # ---------- adaptations per checkpoint
    for ck in CKPTS:
        P = {s: pd.read_csv(f"{H}/s0/probs_{ck}_{s}.csv") for s in ("gold", "llmtest", "llmval")}
        F = {s: np.load(f"{H}/s0/feat_{ck}_{s}.npy") for s in ("gold", "llmtest", "llmval")}
        pg = P["gold"].set_index("id").loc[ids]
        order = P["gold"].reset_index().set_index("id").loc[ids, "index"].values
        assert (pg.label.values == base.valence.values).all()
        p0 = pg[["p0", "p1", "p2"]].values; lp0 = np.log(np.clip(p0, EPS, 1))
        X0 = F["gold"][order]
        ext = {s: (P[s][["p0", "p1", "p2"]].values, F[s]) for s in ("llmtest", "llmval")}
        ps = pi_src[ck]
        oof = {m: np.zeros((len(Y), 3)) for m in ["S0", "S1a", "S1b", "S2a", "S2b", "S4a", "S6a", "S6b"]}
        ext_out = {m: {s: [] for s in ext} for m in oof}
        ch = {m: [] for m in oof}
        for f in range(5):
            te, tr = np.where(fold == f)[0], np.where(fold != f)[0]
            pt = prior_of(Y[tr])

            def apply_all(m, fn):
                oof[m][te] = fn(p0[te], X0[te])
                for s, (pe, Xe) in ext.items():
                    ext_out[m][s].append(fn(pe, Xe))

            apply_all("S0", lambda p, X: p)
            apply_all("S1a", lambda p, X: prior_correct(p, pt, ps, 1.0))

            def fp_prior(a, i_tr, i_va):
                return prior_correct(p0[i_va], prior_of(Y[i_tr]), ps, a)
            a_best, sc_ = inner_select(tr, fold, ALPHAS, fp_prior)
            apply_all("S1b", lambda p, X, a=a_best: prior_correct(p, pt, ps, a)); ch["S1b"].append(dict(fold=f, alpha=a_best, inner=sc_))

            T = fit_T(lp0[tr], Y[tr])
            apply_all("S2a", lambda p, X, T=T: softmax(np.log(np.clip(p, EPS, 1)) / T)); ch["S2a"].append(dict(fold=f, T=round(T, 4)))
            Tv, b = fit_vec(lp0[tr], Y[tr])
            apply_all("S2b", lambda p, X, Tv=Tv, b=b: softmax(np.log(np.clip(p, EPS, 1)) / Tv + b))
            ch["S2b"].append(dict(fold=f, T=round(Tv, 4), b=np.round(b, 4).tolist()))

            def fp_lr(g, i_tr, i_va, X=X0):
                return lr_fit(X[i_tr], Y[i_tr], *g).predict_proba(X[i_va])
            g_best, sc_ = inner_select(tr, fold, LR_GRID, fp_lr)
            m4 = lr_fit(X0[tr], Y[tr], *g_best)
            apply_all("S4a", lambda p, X, m=m4: m.predict_proba(X)); ch["S4a"].append(dict(fold=f, C=g_best[0], class_weight=g_best[1], inner=sc_))

            def fp_tp(a, i_tr, i_va):
                Ti = fit_T(lp0[i_tr], Y[i_tr])
                return prior_correct(softmax(lp0[i_va] / Ti), prior_of(Y[i_tr]), ps, a)
            a6, sc_ = inner_select(tr, fold, ALPHAS, fp_tp)
            apply_all("S6a", lambda p, X, T=T, a=a6: prior_correct(softmax(np.log(np.clip(p, EPS, 1)) / T), pt, ps, a))
            ch["S6a"].append(dict(fold=f, T=round(T, 4), alpha=a6, inner=sc_))

            Xs = np.hstack([X0, lp0])
            def fp_st(g, i_tr, i_va):
                return lr_fit(Xs[i_tr], Y[i_tr], *g).predict_proba(Xs[i_va])
            g6, sc_ = inner_select(tr, fold, LR_GRID, fp_st)
            m6 = lr_fit(Xs[tr], Y[tr], *g6)
            apply_all("S6b", lambda p, X, m=m6: m.predict_proba(np.hstack([X, np.log(np.clip(p, EPS, 1))])))
            ch["S6b"].append(dict(fold=f, C=g6[0], class_weight=g6[1], inner=sc_))

        for m in oof:
            outs = {}
            for s, lst in ext_out[m].items():
                pe = np.mean(lst, axis=0)
                d = P[s][["id", "label"]].copy(); d[["p0", "p1", "p2"]] = pe
                outs[s] = d
            save(f"{ck}__{m}", oof[m], test=outs["llmtest"], val=outs["llmval"])
            print(f"{ck:20s} {m:4s} pooled OOF macro-F1 = {mf1(Y, oof[m]):.3f}", flush=True)
        choices[ck] = ch
    json.dump(choices, open(f"{OUT}/choices.json", "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
