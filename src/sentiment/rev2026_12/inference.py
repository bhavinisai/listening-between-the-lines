#!/usr/bin/env python3
"""Cluster-robust inference for the revised sentiment analyses.
Linear model with absorbed host effects: CR1, CR2 + Satterthwaite df, and the wild cluster restricted bootstrap
(Webb weights, null imposed, studentised) with test-inversion CIs. Everything is computed from per-cluster cross-products.
Logit: CR1 and wild score bootstrap (null imposed)."""
import numpy as np
from scipy import stats

WEBB = np.array([-np.sqrt(1.5), -1, -np.sqrt(.5), np.sqrt(.5), 1, np.sqrt(1.5)])
REPS, SEED = 9999, 20261201


class NotEstimable(Exception):
    pass


def demean(M, g):
    n = np.bincount(g).astype(float)
    out = np.empty_like(M, dtype=float)
    for k in range(M.shape[1]):
        out[:, k] = M[:, k] - (np.bincount(g, M[:, k]) / n)[g]
    return out


def prepare(y, x, Z, cl, fe):
    """x tested regressor, Z other regressors (n x p). fe: integer codes or None. Returns y, X (tested column first), full rank."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    Z = np.asarray(Z, float).reshape(len(y), -1)
    for a in (y, x, Z):
        if not np.isfinite(a).all():
            raise ValueError("non-finite values in model input")
    if fe is not None:
        M = demean(np.column_stack([y, x, Z]), fe)
    else:
        M = np.column_stack([y, x, np.ones(len(y)), Z])
    y, X = M[:, 0], M[:, 1:]
    raw = np.sqrt((np.column_stack([x, Z] if fe is not None else [x, np.ones(len(y)), Z]) ** 2).sum(0))
    keep, Q = [], []
    for k in list(range(1, X.shape[1])) + [0]:  # nuisance columns first, so an aliased tested column is detected
        v = X[:, k].copy()
        for q in Q:
            v -= q * (q @ v)
        for q in Q:
            v -= q * (q @ v)
        if np.linalg.norm(v) > 1e-7 * max(raw[k], 1e-300):
            Q.append(v / np.linalg.norm(v)); keep.append(k)
        elif k == 0:
            raise NotEstimable("tested regressor is collinear with the other terms")
    return y, X[:, [0] + [k for k in keep if k != 0]]


class LinCluster:
    def __init__(self, y, x, Z, cl, fe=None):
        y, X = prepare(y, x, Z, cl, fe)
        self.n, self.k = X.shape
        self.sc = np.sqrt((X ** 2).mean(0)); X = X / self.sc
        u, cl = np.unique(cl, return_inverse=True)
        self.labels, self.G = u, len(u)
        self.A = np.zeros((self.G, self.k, self.k)); self.Xy = np.zeros((self.G, self.k))
        o = np.argsort(cl, kind="stable"); b = np.r_[0, np.cumsum(np.bincount(cl))]
        for g in range(self.G):
            i = o[b[g]:b[g + 1]]; self.A[g] = X[i].T @ X[i]; self.Xy[g] = X[i].T @ y[i]
        self.XX = self.A.sum(0); self.M = np.linalg.inv(self.XX); self.m = self.M[0]
        self.beta = self.M @ self.Xy.sum(0)
        self.scale = self.sc[0]
        s = self.Xy - self.A @ self.beta
        self.s = s
        self.c = self.G / (self.G - 1)
        self.se1 = np.sqrt(self.c * ((s @ self.m) ** 2).sum())
        self._leverage(); self._cr2()
        self.W = np.random.default_rng(SEED).choice(WEBB, (REPS, self.G))
        self.Am = self.A @ self.m                         # G x k

    def _leverage(self):
        a = self.M[0] / self.M[0, 0]                       # x-tilde = X a
        sh = np.einsum("k,gkl,l->g", a, self.A, a); sh = sh / sh.sum()
        self.share = sh; self.n_ident = int((sh > 1e-8).sum()); self.g_eff = float(1 / (sh ** 2).sum())
        self.max_share, self.max_host = float(sh.max()), str(self.labels[sh.argmax()])

    def _cr2(self):
        w, V = np.linalg.eigh(self.M); L = (V * np.sqrt(w)) @ V.T
        Lc = L[:, 0]; meat = 0.0; R, d = [], []
        for g in range(self.G):
            lam, U = np.linalg.eigh(L @ self.A[g] @ L); lam = np.clip(lam, 0, 1)
            f = np.where(1 - lam > 1e-9, 1 / np.sqrt(np.maximum(1 - lam, 1e-9)), 0.0)
            z = U @ (f * (U.T @ (L @ self.s[g])))
            meat += (Lc @ z) ** 2
            q = U.T @ Lc
            R.append(U @ (lam * f * q)); d.append((lam * f ** 2 * q ** 2).sum())
        R, d = np.array(R), np.array(d)
        P = np.diag(d) - R @ R.T
        self.se2 = np.sqrt(meat); tr = np.trace(P); self.df = float(tr ** 2 / (P ** 2).sum())

    def p_boot(self, b0=0.0):
        """b0 on the original scale of x"""
        r0 = b0 * self.scale
        if self.k > 1:
            Aq = self.XX[1:, 1:]; g_ = np.linalg.solve(Aq, (self.Xy.sum(0) - self.XX[:, 0] * r0)[1:]); br = np.r_[r0, g_]
        else:
            br = np.array([r0])
        s = self.Xy - self.A @ br
        t0 = (self.beta[0] - r0) / self.se1
        sm = s @ self.m
        D = (self.W @ s) @ self.M
        proj = self.W * sm - D @ self.Am.T
        var = self.c * (proj ** 2).sum(1)
        if not (np.isfinite(var).all() and (var > 0).all()):
            raise FloatingPointError("invalid bootstrap distribution")
        ts = D[:, 0] / np.sqrt(var)
        return (1 + (np.abs(ts) >= abs(t0) - 1e-12).sum()) / (REPS + 1)

    def ci_boot(self, level=.05):
        b, se = self.beta[0] / self.scale, self.se1 / self.scale; out = []
        for sg in (-1, 1):
            step = 2 * se; hi = b + sg * step; k = 0
            while self.p_boot(hi) > level and k < 40:
                step *= 1.6; hi = b + sg * step; k += 1
            if k >= 40:
                out.append(sg * np.inf); continue
            lo_, hi_ = b, hi
            for _ in range(40):
                mid = (lo_ + hi_) / 2
                if self.p_boot(mid) > level:
                    lo_ = mid
                else:
                    hi_ = mid
            out.append((lo_ + hi_) / 2)
        return tuple(out)

    def result(self, ci=True):
        b = self.beta[0] / self.scale; s1, s2 = self.se1 / self.scale, self.se2 / self.scale
        tq = stats.t.ppf(.975, self.df); lo, hi = self.ci_boot() if ci else (np.nan, np.nan)
        return dict(est=b, ci_lo=lo, ci_hi=hi, p_wild=self.p_boot(0.0), se_cr1=s1, se_cr2=s2, df_satt=self.df,
                    cr2_lo=b - tq * s2, cr2_hi=b + tq * s2, p_cr2=float(2 * stats.t.sf(abs(b / s2), self.df)),
                    n=self.n, hosts=self.G, hosts_identifying=self.n_ident, g_eff=self.g_eff, max_host_share=self.max_share, max_host=self.max_host)


def logit(y, X, it=200, ridge=1e-3):
    """Newton with step halving on unit-RMS columns. The tiny ridge only bounds nuisance coefficients that are separated by
    structural zeros (e.g. a drop is impossible when previous valence is near -1). Converged = deviance and column-0 coefficient stable."""
    def dev(b):
        e = X @ b; return 2 * (np.logaddexp(0, e) - y * e).sum() + ridge * b @ b
    b = np.zeros(X.shape[1]); d0 = dev(b)
    for i in range(it):
        mu = 1 / (1 + np.exp(-np.clip(X @ b, -35, 35))); w = mu * (1 - mu)
        H = (X * w[:, None]).T @ X + ridge * np.eye(X.shape[1]); st = np.linalg.solve(H, X.T @ (y - mu) - ridge * b); f = 1.0
        while dev(b + f * st) > d0 + 1e-9 and f > 1e-6:
            f /= 2
        b = b + f * st; d1 = dev(b)
        if abs(d0 - d1) < 1e-8 * (abs(d0) + 1) and abs(f * st[0]) < 1e-7:
            mu = 1 / (1 + np.exp(-np.clip(X @ b, -35, 35))); w = mu * (1 - mu)
            return b, mu, (X * w[:, None]).T @ X + ridge * np.eye(X.shape[1]), True
        d0 = d1
    return b, mu, H, False


def logit_or(y, x, Z, cl, fe, df):
    """Odds ratio, CR1 t(df) CI, score-bootstrap p. Hosts without outcome variation are dropped when host effects are used."""
    y, x, Z = np.asarray(y, float), np.asarray(x, float), np.asarray(Z, float).reshape(len(y), -1); cl = np.asarray(cl)
    dropped = 0
    if fe is not None:
        m = np.bincount(fe, y) / np.bincount(fe); ok = ((m > 0) & (m < 1))[fe]
        dropped = int(len(np.unique(fe)) - len(np.unique(fe[ok])))
        y, x, Z, cl, fe = y[ok], x[ok], Z[ok], cl[ok], np.unique(fe[ok], return_inverse=True)[1]
        F = np.eye(fe.max() + 1)[fe]
    else:
        F = np.ones((len(y), 1))
    X = np.column_stack([x, Z, F]); keep, Q = [], []
    for k in list(range(1, X.shape[1])) + [0]:
        v = X[:, k].copy(); n0 = np.linalg.norm(v)
        for q in Q:
            v -= q * (q @ v)
        for q in Q:
            v -= q * (q @ v)
        if np.linalg.norm(v) > 1e-7 * max(n0, 1e-300):
            Q.append(v / np.linalg.norm(v)); keep.append(k)
        elif k == 0:
            raise NotEstimable("collinear")
    X = X[:, [0] + [k for k in keep if k != 0]]; sc = np.sqrt((X ** 2).mean(0)); Xs = X / sc
    b, mu, H, conv = logit(y, Xs)
    u, c = np.unique(cl, return_inverse=True); G = len(u)
    S = np.zeros((G, Xs.shape[1])); np.add.at(S, c, Xs * (y - mu)[:, None]); Hi = np.linalg.inv(H)
    se = np.sqrt(G / (G - 1) * ((S @ Hi[0]) ** 2).sum()) / sc[0]; est = b[0] / sc[0]
    b0, mu0, _, conv0 = logit(y, Xs[:, 1:])
    w = mu0 * (1 - mu0); H0 = (Xs * w[:, None]).T @ Xs
    S0 = np.zeros((G, Xs.shape[1])); np.add.at(S0, c, Xs * (y - mu0)[:, None])
    e = S0[:, 0] - S0[:, 1:] @ np.linalg.solve(H0[1:, 1:], H0[1:, 0])
    T = abs(e.sum()) / np.sqrt((e ** 2).sum())
    W = np.random.default_rng(SEED).choice(WEBB, (REPS, G)) * e
    Ts = np.abs(W.sum(1)) / np.sqrt((W ** 2).sum(1))
    tq = stats.t.ppf(.975, max(df, 1))
    return dict(OR=np.exp(est), OR_lo=np.exp(est - tq * se), OR_hi=np.exp(est + tq * se), p_score_boot=(1 + (Ts >= T - 1e-12).sum()) / (REPS + 1),
                logit_converged=bool(conv and conv0), hosts_dropped_no_variation=dropped, n_logit=len(y))


def holm(p):
    p = np.asarray(p, float); assert np.isfinite(p).all(), "NaN p in Holm family"
    o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(run, 1.0)
    return adj
