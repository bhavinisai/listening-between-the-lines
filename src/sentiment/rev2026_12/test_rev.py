import os, sys
import numpy as np, pandas as pd, statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference import *
from events import *

def toy():
    r = []
    for ep, roles, v in (("e1", "HGGHG", [.5, -.8, .6, -.9, .1]), ("e2", "GHG", [-.9, .9, -.5])):
        for i, (a, b) in enumerate(zip(roles, v)):
            r.append(dict(episode_id=ep, turn_idx=i, role={"H": "HOST", "G": "GUEST"}[a], speaker=a, gender="female" if a == "H" else "male", dyad="FEMALE->MALE", valence=b,
                          valence_label="negative" if b < -.3 else ("positive" if b > .3 else "neutral"), arousal=.1 * i, raw_idx=2 * i))
    return pd.DataFrame(r).sample(frac=1, random_state=0)

def test_no_cross_episode():
    t = transitions(toy()); assert len(t) == 4 + 2; assert not ((t.episode_id == "e2") & (t.turn_idx == 0)).any()
def test_kind():
    t = transitions(toy()); e = t[t.episode_id == "e1"].set_index("turn_idx").kind.to_dict(); assert e == {1: "cross", 2: "same", 3: "cross", 4: "cross"}
def test_strict_requires_gap_one():
    assert not transitions(toy()).strict.any()
def test_recovery_alignment_and_denominator():
    e = recovery_events(transitions(toy())); assert len(e) == 3   # e1 turns 1,3; e2 turn 0 (e2 turn 2 has no next)
    k = {(a, int(b)): (c, d) for a, b, c, d in zip(e.episode_id, e.prev_turn_idx, e.kind, e.immediate)}
    assert k == {("e1", 1): ("same", 1), ("e1", 3): ("cross", 1), ("e2", 0): ("cross", 1)}
def test_recovery_lift_threshold():
    d = toy(); d.loc[(d.episode_id == "e2") & (d.turn_idx == 1), ["valence", "valence_label"]] = [-.70, "neutral"]
    e = recovery_events(transitions(d)); assert e[(e.episode_id == "e2")].immediate.iloc[0] == 0
def test_runs_cross_only():
    d = toy(); d = d[d.episode_id == "e1"]
    a = runs(d, "arousal", .15, 1, True); b = runs(d, "arousal", .15, 1, False)
    assert len(b) == 1 and b.length.iloc[0] == 5; assert len(a) == 1 and a.start.iloc[0] == 2 and a.length.iloc[0] == 3
def test_first_recoverer():
    f = first_recoverer(toy()); assert f.recoverer.tolist().count("other") == 2 and f.recoverer.tolist().count("same") == 1
def test_nan_rejected():
    try: LinCluster(np.array([1., np.nan, 2, 3]), np.arange(4.), np.zeros((4, 0)), np.array([0, 0, 1, 1])); assert False
    except ValueError: pass

def data(seed=0, G=20, beta=.5):
    r = np.random.default_rng(seed); g = np.repeat(np.arange(G), r.integers(8, 30, G)); n = len(g)
    x = r.normal(size=n) + r.normal(size=G)[g]; z = r.normal(size=(n, 2)); y = beta * x + z @ [1, -.5] + r.normal(size=G)[g] + r.normal(size=n)
    return y, x, z, g
def test_cr1_and_beta_match_statsmodels():
    y, x, z, g = data(); m = LinCluster(y, x, z, g, g); D = np.column_stack([x, z, np.eye(g.max() + 1)[g]])
    f = sm.OLS(y, D).fit(cov_type="cluster", cov_kwds=dict(groups=g, use_correction=False))
    assert np.isclose(m.beta[0] / m.scale, f.params[0]); assert np.isclose(m.se1 / m.scale, f.bse[0] * np.sqrt(m.G / (m.G - 1)), rtol=1e-8)
def test_cr2_satterthwaite_bruteforce():
    y, x, z, g = data(3, 8); m = LinCluster(y, x, z, g, None); X = np.column_stack([x, np.ones(len(y)), z]); M = np.linalg.inv(X.T @ X); H = X @ M @ X.T
    u = y - X @ (M @ X.T @ y); V = 0; n = len(y); Pv = []
    for k in np.unique(g):
        i = np.where(g == k)[0]; w, U = np.linalg.eigh(np.eye(len(i)) - H[np.ix_(i, i)]); A = (U / np.sqrt(w)) @ U.T
        V = V + M @ X[i].T @ A @ np.outer(u[i], u[i]) @ A @ X[i] @ M; a = A @ X[i] @ M[:, 0]; Pv.append((np.eye(n) - H)[:, i] @ a)
    P = np.array(Pv); B = P @ P.T; assert np.isclose(m.se2 / m.scale, np.sqrt(V[0, 0])); assert np.isclose(m.df, np.trace(B) ** 2 / (B ** 2).sum())
def test_boot_matches_explicit():
    y, x, z, g = data(1, 10, .2); m = LinCluster(y, x, z, g, g); W = m.W[:60]; d = np.eye(10)[g]; X = np.column_stack([x, z, d]); Z = np.column_stack([z, d]); M = np.linalg.inv(X.T @ X)
    fit = Z @ np.linalg.lstsq(Z, y, rcond=None)[0]; u = y - fit; ts = []
    def t(yy):
        b = M @ X.T @ yy; e = yy - X @ b; S = np.zeros((10, X.shape[1])); np.add.at(S, g, X * e[:, None]); return b[0] / np.sqrt(10 / 9 * ((S @ M[0]) ** 2).sum())
    ts = np.array([t(fit + w[g] * u) for w in W]); s = m.Xy - m.A @ np.r_[0, np.linalg.solve(m.XX[1:, 1:], m.Xy.sum(0)[1:])]
    D = (W @ s) @ m.M; pr = W * (s @ m.m) - D @ m.Am.T; assert np.allclose(ts, D[:, 0] / np.sqrt(m.c * (pr ** 2).sum(1)))
def test_boot_size_and_ci_duality():
    p = []
    for s in range(150):
        y, x, z, g = data(100 + s, 12, 0.); p.append(LinCluster(y, x, z, g, g).p_boot())
    assert .015 <= np.mean(np.array(p) < .05) <= .11, np.mean(np.array(p) < .05)
    y, x, z, g = data(5, 12, .1); m = LinCluster(y, x, z, g, g); lo, hi = m.ci_boot(); assert abs(m.p_boot(lo) - .05) < .01 and abs(m.p_boot(hi) - .05) < .01
def test_identifying_clusters():
    y, x, z, g = data(2, 10); x = (np.random.default_rng(0).random(len(g)) < .5).astype(float); x[g >= 4] = 1.; m = LinCluster(y, x, np.zeros((len(y), 0)), g, g); assert m.n_ident == 4
def test_not_estimable():
    y, x, z, g = data(2, 10)
    try: LinCluster(y, (g % 2).astype(float), z, g, g); assert False
    except NotEstimable: pass
def test_logit_and_or_direction():
    r = np.random.default_rng(0); g = np.repeat(np.arange(15), 200); x = (r.random(3000) < .5).astype(float); y = (r.random(3000) < 1 / (1 + np.exp(-(-.5 + .7 * x)))).astype(float)
    o = logit_or(y, x, np.zeros((3000, 0)), g, g, 12); f = sm.Logit(y, np.column_stack([x, np.eye(15)[g]])).fit(disp=0); assert np.isclose(o["OR"], np.exp(f.params[0]), rtol=1e-5) and o["OR"] > 1 and o["OR_lo"] < o["OR"] < o["OR_hi"]
def test_logit_structural_zeros():
    r = np.random.default_rng(4); g = np.repeat(np.arange(12), 300); v = r.uniform(-1, 1, 3600); x = (r.random(3600) < .5).astype(float); y = ((r.random(3600) < 1 / (1 + np.exp(-(-.5 + .4 * x + v)))) & (v > -.5)).astype(float)
    k = v > -.5; z = np.column_stack([v < -.75, (v >= -.75) & (v <= -.5), v * k]).astype(float); a = logit_or(y, x, z, g, g, 10); b = logit_or(y[k], x[k], v[k], g[k], g[k], 10)
    assert a["logit_converged"] and b["logit_converged"] and abs(a["OR"] / b["OR"] - 1) < 2e-3 and abs(a["OR_lo"] / b["OR_lo"] - 1) < 5e-3, (a, b)
def test_score_boot_size():
    k = []
    for s in range(60):
        r = np.random.default_rng(s); g = np.repeat(np.arange(12), 60); x = r.normal(size=720); y = (r.random(720) < 1 / (1 + np.exp(-r.normal(size=12)[g] * .5))).astype(float); k.append(logit_or(y, x, np.zeros((720, 0)), g, g, 10)["p_score_boot"])
    assert np.mean(np.array(k) < .05) <= .15
def test_holm():
    p = np.random.default_rng(0).random(9) ** 3; assert np.allclose(holm(p), multipletests(p, method="holm")[1])
    try: holm([.1, np.nan]); assert False
    except AssertionError as e: assert "NaN" in str(e)
if __name__ == "__main__":
    bad = 0
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            try: f(); print("PASS", n)
            except Exception as e: bad += 1; print("FAIL", n, repr(e))
    sys.exit(bad)
