#!/usr/bin/env python3
"""Unit tests for the question-type revision (synthetic data + small real-data alignment checks)."""
import sys, json
from common import *
import statsmodels.api as sm
from sklearn.metrics import f1_score, cohen_kappa_score, balanced_accuracy_score, accuracy_score, confusion_matrix
import run_eval as E

def toy(seed=0, H=6, effect=0.0, const=False):
    r = np.random.default_rng(seed); R = []
    for h in range(H):
        for e in range(int(r.integers(8, 16))):
            g = float(e % 2) if h < H - 1 or not const else 0.0; n = int(r.integers(10, 40)); p = np.clip(.2 + .05 * h + effect * g + r.normal(0, .04), .01, .99); R += [(f"h{h}", f"h{h}e{e}", g, float(r.random() < p)) for _ in range(n)]
    return pd.DataFrame(R, columns=["host_id", "episode_id", "gf", "y"])
def test_labels_order(): assert L == ["closed", "open", "leading", "personal", "professional", "challenge"] and all(json.load(open(f"{F}/B1_seed{s}/model/config.json"))["id2label"] == {str(i): l for i, l in enumerate(L)} for s in SEEDS)
def test_metrics_match_sklearn():
    r = np.random.default_rng(0); y, p = r.integers(0, 6, 300), r.integers(0, 6, 300); m = mets(cm(y, p)); assert np.isclose(m["macro_f1"], f1_score(y, p, average="macro")) and np.isclose(m["kappa"], cohen_kappa_score(y, p)) and np.isclose(m["balanced_accuracy"], balanced_accuracy_score(y, p)) and np.isclose(m["weighted_f1"], f1_score(y, p, average="weighted"))
def test_confusion_orientation(): assert (cm(np.array([0, 0, 1]), np.array([3, 3, 1])) == confusion_matrix([0, 0, 1], [3, 3, 1], labels=range(6))).all() and cm(np.array([0]), np.array([3]))[0, 3] == 1
def test_weighted_metrics_equal_replication():
    y, p, w = np.array([0, 1, 2, 3]), np.array([0, 1, 1, 3]), np.array([1, 2, 3, 1]); a, b = mets(cm(y, p, w)), mets(cm(np.repeat(y, w), np.repeat(p, w))); assert all(np.isclose(a[k], b[k]) for k in a)
def test_permutation_estimate_equals_host_fe():
    d = toy(1); b = permute(d.y.values[:, None], d, 49)[0][0]; X = np.column_stack([d.gf, pd.get_dummies(d.host_id).astype(float)]); assert np.isclose(b, np.linalg.lstsq(X, d.y, rcond=None)[0][0])
def test_permutation_se_matches_cluster():
    d = toy(2); r = episode_fit(d.y.values, d); b, pt, pb, ne, nh = permute(d.y.values[:, None], d, 99); assert np.isclose(r["est"], b[0]) and ne == d.episode_id.nunique() and nh == 6
def test_permutation_size_and_power():
    p0 = [permute(toy(100 + s).y.values[:, None], toy(100 + s), 199)[1][0] for s in range(80)]; assert np.mean(np.array(p0) < .05) <= .12, np.mean(np.array(p0) < .05); d = toy(3, effect=.15); assert permute(d.y.values[:, None], d, 499)[1][0] < .01
def test_permutation_keeps_gender_counts_and_drops_single_gender_hosts(): d = toy(4, const=True); assert permute(d.y.values[:, None], d, 49)[4] == 5
def test_permutation_p_never_zero(): d = toy(5, effect=.4); assert permute(d.y.values[:, None], d, 199)[1][0] >= 1 / 200
def test_permutation_rejects_nan():
    d = toy(6); y = d.y.values.copy(); y[3] = np.nan
    try: permute(y[:, None], d, 9); assert False, "accepted NaN"
    except ValueError: pass
def test_degenerate_resampling_raises_not_significant():
    d = toy(7); y = np.ones(len(d))
    try: permute(y[:, None], d, 9); assert False, "constant outcome gave a p-value"
    except FloatingPointError: pass
def test_bootstrap_rejects_nan_and_degenerate():
    d = toy(8); y = d.y.values.copy(); y[0] = np.nan
    try: host_fit(y, d); assert False
    except ValueError: pass
    m = LinCluster(d.y.values, d.gf.values, np.zeros((len(d), 0)), d.host_id.values, pd.factorize(d.host_id)[0]); m.W = m.W * 0
    try: m.p_boot(); assert False, "degenerate bootstrap gave a p-value"
    except FloatingPointError: pass
def test_holm_rejects_nan():
    try: holm([.01, np.nan]); assert False
    except AssertionError as e: assert "NaN" in str(e)
def test_host_level_identifying():
    d = toy(9, const=True); r = host_fit(d.y.values, d); assert r["hosts"] == 6 and r["hosts_identifying"] == 5
def test_directlin_equals_lincluster(): d = toy(10); a = host_fit(d.y.values, d, ci=False); b = weighted_host_fit(d.y.values, d.gf.values, np.ones(len(d)), d.host_id.values, d.host_id.values).result(False); assert all(np.isclose(a[k], b[k]) for k in ("est", "se_cr1", "p_wild", "se_cr2"))
def test_weighted_fit_matches_statsmodels(): d = toy(11); w = np.random.default_rng(0).uniform(.5, 3, len(d)); m = weighted_host_fit(d.y.values, d.gf.values, w, d.host_id.values, d.episode_id.values); X = np.column_stack([d.gf, pd.get_dummies(d.host_id).astype(float)]); f = sm.WLS(d.y, X, weights=w).fit(cov_type="cluster", cov_kwds=dict(groups=pd.factorize(d.episode_id)[0], use_correction=False)); assert np.isclose(m.beta[0] / m.scale, f.params.iloc[0]) and np.isclose(m.se1 / m.scale, f.bse.iloc[0] * np.sqrt(m.G / (m.G - 1)))
def test_not_estimable():
    d = toy(12); d["gf"] = (d.host_id == "h0").astype(float)
    try: host_fit(d.y.values, d); assert False
    except NotEstimable: pass
def test_episode_ci_contains_estimate(): d = toy(13, effect=.1); r = episode_fit(d.y.values, d); assert r["ci_lo"] < r["est"] < r["ci_hi"] and (r["ci_lo"] > 0) == (r["p_wild"] < .05)
def test_temperature_keeps_argmax_and_improves_nll():
    r = np.random.default_rng(0); z = r.normal(size=(800, 6)); p = np.exp(z) / np.exp(z).sum(1, keepdims=True); y = np.array([r.choice(6, p=q) for q in p]); o = E.temper(p, .4); T = E.fitT(y, o); assert 2 < T < 3.2 and (E.temper(o, T).argmax(1) == o.argmax(1)).all() and E.nll(y, E.temper(o, T)) < E.nll(y, o)
def test_misclassification_inversion_recovers_truth(): t, f, pi = .7, .08, .2; assert np.isclose(((t * pi + f * (1 - pi)) - f) / (t - f), pi)
def test_ece_perfect(): assert E.ece(np.zeros(10, int), np.eye(6)[np.zeros(10, int)]) == 0
def test_wilson_empty(): assert np.isnan(E.wl(0, 0)[0])
def test_pool_alignment():
    q = pool(); assert q.qid.is_unique and np.allclose(q[P].sum(1), 1, atol=1e-5) and (np.array(L)[q[P].values.argmax(1)] == q.pred).all() and not q[P + ["pred", "v1", "host_id"]].isna().any().any()
def test_pool_matches_test_predictions():
    q = pool().set_index("qid"); d, S = evalset("test"); assert np.abs(q.loc[d.index, P].values - S["B1"]).max() < .002 and (q.loc[d.index].text == d.text).all()
def test_gender_sample(): q = gender_pool(); assert (q.gf.sum(), (1 - q.gf).sum()) == (9558, 20092) and (q.groupby("host_id").gf.nunique() == 2).sum() == 8
def test_no_leakage():
    tr = pd.read_csv(f"{D}/final_prep/train_dev_plus_enrichment.csv"); te, _ = evalset("test"); go, _ = evalset("gold"); assert not set(tr.host_id) & set(te.host_id) and not set(tr.episode_id) & set(te.episode_id) and not set(tr.text.map(norm)) & set(te.text.map(norm)) and not set(tr.text.map(norm)) & set(go.text.map(norm))
def test_three_distinct_checkpoints(): d, S = evalset("test"); assert all(np.abs(S["B1_seed42"] - S[f"B1_seed{s}"]).max() > .1 for s in (43, 44)) and np.abs(S["B1_seed43"] - S["B1_seed44"]).max() > .1
def test_gold_guideline_items(): g, _ = evalset("gold"); t = norm(open("documentation/question_type_labeling_v2.md").read()); hit = [i for i, x in g.text.items() if len(norm(x).split()) >= 3 and norm(x) in t]; assert sorted(hit) == GUIDE6
def test_reference_weights(): r = reference_sample(); q = gender_pool(); assert r.w.min() >= .99 and 0.9 < r.w.sum() / (q.words >= 2).sum() <= 1.0001
if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore"); bad = n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            n += 1
            try: f(); print("PASS", k, flush=True)
            except Exception as e: bad += 1; print("FAIL", k, repr(e)[:300], flush=True)
    print(f"tests {n} passed {n - bad} failed {bad}"); sys.exit(bad)
