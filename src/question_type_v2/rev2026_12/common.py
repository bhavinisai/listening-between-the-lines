#!/usr/bin/env python3
"""Shared loaders and weighted cluster inference for the question-type revision. Reads saved outputs only."""
import os, re, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "sentiment", "rev2026_12"))
import inference as I  # verified in src/sentiment/rev2026_12/test_rev.py
from inference import LinCluster, NotEstimable, holm, logit_or
D = "results/question_type_v2"; F = f"{D}/final"; O = f"{D}/rev2026_12"
L = ["closed", "open", "leading", "personal", "professional", "challenge"]; P = [f"p_{l}" for l in L]
GUIDE6 = ["g027", "g031", "g061", "g076", "g098", "g115"]; SEEDS = (42, 43, 44)
norm = lambda t: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(t).lower())).strip()


class DirectLin(LinCluster):
    """Same estimator on a ready design matrix (tested column first), e.g. weighted / explicitly dummied."""
    def __init__(self, y, X, cl):
        keep, Q = [], []
        for k in list(range(1, X.shape[1])) + [0]:
            v = X[:, k].astype(float).copy(); n0 = np.linalg.norm(v)
            for _ in range(2):
                for q in Q: v -= q * (q @ v)
            if np.linalg.norm(v) > 1e-7 * max(n0, 1e-300): Q.append(v / np.linalg.norm(v)); keep.append(k)
            elif k == 0: raise NotEstimable("tested regressor collinear")
        X = X[:, [0] + [k for k in keep if k]].astype(float); y = np.asarray(y, float)
        if not (np.isfinite(X).all() and np.isfinite(y).all()): raise ValueError("non-finite values in model input")
        self.n, self.k = X.shape; self.sc = np.sqrt((X ** 2).mean(0)); X = X / self.sc
        u, c = np.unique(cl, return_inverse=True); self.labels, self.G = u, len(u)
        self.A = np.zeros((self.G, self.k, self.k)); self.Xy = np.zeros((self.G, self.k)); o = np.argsort(c, kind="stable"); b = np.r_[0, np.cumsum(np.bincount(c))]
        for g in range(self.G): i = o[b[g]:b[g + 1]]; self.A[g] = X[i].T @ X[i]; self.Xy[g] = X[i].T @ y[i]
        self.XX = self.A.sum(0); self.M = np.linalg.inv(self.XX); self.m = self.M[0]; self.beta = self.M @ self.Xy.sum(0); self.scale = self.sc[0]
        s = self.Xy - self.A @ self.beta; self.s = s; self.c = self.G / (self.G - 1); self.se1 = np.sqrt(self.c * ((s @ self.m) ** 2).sum())
        self._leverage(); self._cr2(); self.W = np.random.default_rng(I.SEED).choice(I.WEBB, (I.REPS, self.G)); self.Am = self.A @ self.m


def host_fit(y, d, Z=None, fe=True, ci=True):
    Z = np.zeros((len(d), 0)) if Z is None else np.asarray(Z, float).reshape(len(d), -1)
    return LinCluster(np.asarray(y, float), d.gf.values, Z, d.host_id.values, pd.factorize(d.host_id)[0] if fe else None).result(ci)


def weighted_host_fit(y, x, w, host, cl):
    """WLS with host fixed effects (weighted demeaning), cluster = cl."""
    g = pd.factorize(host)[0]; dm = lambda a: a - (np.bincount(g, w * a) / np.bincount(g, w))[g]; s = np.sqrt(w)
    return DirectLin(dm(np.asarray(y, float)) * s, (dm(np.asarray(x, float)) * s)[:, None], cl)


def episode_fit(y, d):
    """Conditional inference: episode clusters, explicit host dummies (exact re-estimation of host effects in the bootstrap)."""
    k = d.groupby("host_id").gf.transform("nunique") == 2; d = d[k]; y = np.asarray(y, float)[k.values]; h = pd.factorize(d.host_id)[0]
    return DirectLin(y, np.column_stack([d.gf.values, np.eye(h.max() + 1)[h]]), d.episode_id.values).result(True)


def permute(Y, d, reps=19999, seed=20261201):
    """Within-host permutation of guest gender over episodes. Question-weighted host-FE LPM coefficient for each column of Y,
    studentised by its episode-cluster SE. Returns estimates, studentised p, unstudentised p; raises on any non-finite resample."""
    k = (d.groupby("host_id").gf.transform("nunique") == 2).values; d = d[k]; Y = np.asarray(Y, float)[k]
    if not np.isfinite(Y).all(): raise ValueError("non-finite outcome")
    e, inv = np.unique(d.episode_id.values, return_inverse=True); n = np.bincount(inv).astype(float)
    S = np.column_stack([np.bincount(inv, Y[:, j]) for j in range(Y.shape[1])]); first = np.unique(inv, return_index=True)[1]
    g0 = d.gf.values[first].astype(float); hv = d.host_id.values[first]; codes = [np.where(hv == x)[0] for x in pd.unique(hv)]
    def stat(g):
        x = np.empty_like(g)
        for c in codes: x[c] = g[c] - (n[c] * g[c]).sum() / n[c].sum()
        den = (n * x * x).sum(); b = (x[:, None] * S).sum(0) / den
        R = np.empty_like(S)                                    # episode residual sums
        for c in codes:
            m = S[c].sum(0) / n[c].sum(); R[c] = S[c] - n[c][:, None] * (m + x[c][:, None] * b)
        se = np.sqrt(((x[:, None] * R) ** 2).sum(0)) / den
        if not (np.isfinite(b).all() and np.isfinite(se).all() and (se > 0).all()): raise FloatingPointError("invalid permutation distribution")
        return b, b / se
    b0, t0 = stat(g0); rng = np.random.default_rng(seed); ct, cb = np.zeros(len(b0)), np.zeros(len(b0))
    for _ in range(reps):
        g = g0.copy()
        for c in codes: g[c] = rng.permutation(g[c])
        b, t = stat(g); ct += np.abs(t) >= np.abs(t0) - 1e-12; cb += np.abs(b) >= np.abs(b0) - 1e-12
    return b0, (ct + 1) / (reps + 1), (cb + 1) / (reps + 1), len(e), len(codes)


def pool():
    p = pd.read_csv(f"{D}/pool_host_questions.csv", low_memory=False); q = p.merge(pd.read_csv(f"{F}/pool_predictions.csv"), on="qid", validate="one_to_one"); assert len(q) == len(p) == 29770
    v = pd.read_csv("results/question_type_analysis/question_classification.csv", low_memory=False); v = v[v.asker_role == "HOST"].reset_index(drop=True)
    assert (v.text.values == q.text.values).all() and (v.episode_id.values == q.episode_id.values).all(); q["v1"] = v.predicted_type.values; q["v1_conf"] = v.confidence.values
    tr = pd.read_csv(f"{D}/final_prep/train_dev_plus_enrichment.csv"); te = pd.read_csv(f"{D}/test_llm.csv"); q["in_train"] = q.qid.isin(tr.qid); q["labelled"] = q.in_train | q.qid.isin(te.qid)
    q["split"] = q.host_id.map(pd.read_csv(f"{D}/host_split.csv").set_index("host_id").split); q["words"] = q.text.str.split().str.len(); q["dup"] = q.duplicated(["episode_id", "text_norm"]); q["ep_num"] = q.episode_id.str.extract(r"ep_(\d+)")[0].astype(int).values
    return q


def gender_pool():
    q = pool(); q = q[q.guest_gender.isin(["male", "female"])].copy(); q["gf"] = (q.guest_gender == "female").astype(float); assert len(q) == 29650 and q.episode_id.nunique() == 415; return q


def oof(names):
    """probability average of saved OOF files on the 2,719 dev rows"""
    b = pd.read_csv(f"{D}/train_dev.csv").set_index("qid"); X = []
    for n in names:
        o = pd.read_csv(n).set_index("qid").loc[b.index]; assert (o.label == b.label).all(); X.append(o[P].values)
    return b, np.mean(X, 0), o.fold.values


def b1_oof(): return oof([f"{D}/enrichment_v1/experiments/B1_seed{s}/oof_predictions.csv" for s in SEEDS])


def evalset(ds):
    d = pd.read_csv(f"{D}/final_prep/test_llm_usable.csv" if ds == "test" else f"{D}/gold.csv").set_index("qid"); S = {}
    for s in SEEDS:
        o = pd.read_csv(f"{F}/B1_seed{s}/predictions_{ds}.csv").set_index("qid"); assert o.index.is_unique and set(o.index) == set(d.index) and (o.loc[d.index].label == d.label).all(); S[f"B1_seed{s}"] = o.loc[d.index, P].values
    S = {"B1": np.mean(list(S.values()), 0), **S, "v1": pd.read_csv(f"{F}/v1_baseline/predictions_{ds}.csv").set_index("qid").loc[d.index, P].values}
    if ds == "gold":
        g = pd.read_csv("gold_work/gold_full.csv").set_index("gold_id").loc[d.index]; d["episode_id"], d["guest_gender"], d["v1_stratum"] = g.episode_id, g.guest_gender, g.predicted_type
    d["split"] = d.host_id.map(pd.read_csv(f"{D}/host_split.csv").set_index("host_id").split); return d, {k: v / v.sum(1, keepdims=True) for k, v in S.items()}


def cm(y, p, w=None): return np.bincount(6 * y + p, weights=w, minlength=36).reshape(6, 6).astype(float)


def mets(c):
    """rows = reference, columns = prediction (weights allowed)"""
    n = c.sum(); tp = np.diag(c); r, q = c.sum(1), c.sum(0); f = np.where(r + q > 0, 2 * tp / np.maximum(r + q, 1e-12), 0); po = tp.sum() / n; pe = (r * q).sum() / n ** 2; pres = r > 0
    return dict(accuracy=po, macro_f1=f.mean(), weighted_f1=(f * r).sum() / n, balanced_accuracy=(tp[pres] / r[pres]).mean(), kappa=(po - pe) / (1 - pe) if pe < 1 else np.nan, **{f"F1_{l}": f[i] for i, l in enumerate(L)})


def reference_sample():
    """dev + test LLM-labelled rows with v1-stratum design weights; regex-flagged rows (selected on wording) excluded; B1 predictions out of sample."""
    q = pool().set_index("qid"); dev, Pd, _ = b1_oof(); dev = dev.assign(**{c: Pd[:, i] for i, c in enumerate(P)}); te, S = evalset("test"); te = te.assign(**{c: S["B1"][:, i] for i, c in enumerate(P)})
    r = pd.concat([dev.assign(part="dev"), te.assign(part="test")]); r["v1"] = q.v1.reindex(r.index); r = r[r.guest_gender.isin(["male", "female"]) & (r.source != "regex_flagged")].copy(); assert r.v1.notna().all()
    e = q[q.guest_gender.isin(["male", "female"]) & (q.words >= 2)]; K = ["host_id", "guest_gender", "v1"]; w = e.groupby(K).size() / r.groupby(K).size()
    r["w"] = [w.get(tuple(x), np.nan) for x in r[K].values]; assert r.w.notna().all(); r["pred"] = np.array(L)[r[P].values.argmax(1)]; r["gf"] = (r.guest_gender == "female").astype(float); return r
