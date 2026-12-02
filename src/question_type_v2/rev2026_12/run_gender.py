#!/usr/bin/env python3
"""Revised guest-gender analysis. run_gender.py <block> ; blocks: main | sens | loho | ref | combine (see analysis_plan.json)"""
import itertools, json, sys
from common import *
from scipy import stats
META = {}


def row(spec, t, r, d, proc="A_host_wild", **k): return dict(spec=spec, type=t, procedure=proc, est=100 * r["est"], lo=100 * r["ci_lo"], hi=100 * r["ci_hi"], p=r["p_wild"], p_cr2=r["p_cr2"], df=r["df_satt"], clusters=r["hosts"], identifying_clusters=r["hosts_identifying"], g_eff=r["g_eff"], max_share=r["max_host_share"], max_cluster=r["max_host"], n=len(d), episodes=d.episode_id.nunique(), **k)


def spec_rows(spec, d, Y, odds=False, Z=None, fe=True, types=L):
    out = []
    for j, t in enumerate(types):
        y = Y[:, j]
        try:
            r = host_fit(y, d, Z, fe); o = {}
            if odds and set(np.unique(y)) <= {0.0, 1.0}:
                g = logit_or(y, d.gf.values, np.zeros((len(d), 0)) if Z is None else Z, d.host_id.values, pd.factorize(d.host_id)[0] if fe else None, r["df_satt"]); o = dict(OR=g["OR"], OR_lo=g["OR_lo"], OR_hi=g["OR_hi"], logit_converged=g["logit_converged"], p_score_boot=g["p_score_boot"])
            out.append(row(spec, t, r, d, **o, status="ok"))
        except NotEstimable as ex: out.append(dict(spec=spec, type=t, status=f"not estimable: {ex}"))
    print(spec, "done", flush=True); return out


def finish(rows, name): x = pd.DataFrame(rows); x.to_csv(f"{O}/{name}.csv", index=False); print(x[[c for c in ("spec", "type", "procedure", "est", "lo", "hi", "p", "p_cr2", "OR") if c in x]].round(4).to_string())
def dummies(s): return np.column_stack([(s == t).astype(float) for t in L])


def main():
    q = gender_pool(); Y = dummies(q.pred.values); R = spec_rows("primary: host FE, question weighted", q, Y, odds=True) + spec_rows("raw: no host FE", q, Y, odds=True, fe=False)
    for j, t in enumerate(L): R.append(row("primary: host FE, question weighted", t, episode_fit(Y[:, j], q), q, "B_episode_wild_CI", status="ok"))
    b, pt, pb, ne, nh = permute(Y, q)
    for j, t in enumerate(L): R.append(dict(spec="primary: host FE, question weighted", type=t, procedure="B_permutation", est=100 * b[j], p=pt[j], p_unstudentised=pb[j], episodes=ne, clusters=nh, status="ok"))
    e = q.groupby("episode_id").agg(host_id=("host_id", "first"), gf=("gf", "first"), n=("qid", "size")).reset_index(); E = pd.DataFrame(Y, columns=L).groupby(q.episode_id.values).mean().loc[e.episode_id].values
    R += spec_rows("episode weighted", e, E); b, pt, pb, ne, nh = permute(E, e)
    for j, t in enumerate(L): R.append(dict(spec="episode weighted", type=t, procedure="B_permutation", est=100 * b[j], p=pt[j], p_unstudentised=pb[j], episodes=ne, clusters=nh, status="ok"))
    H = []
    for h, k in e.assign(i=np.arange(len(e))).groupby("host_id"):
        if k.gf.nunique() < 2: continue
        for j, t in enumerate(L):
            f, m = E[k.i[k.gf == 1], j], E[k.i[k.gf == 0], j]; w = stats.ttest_ind(f, m, equal_var=False).confidence_interval() if min(len(f), len(m)) > 1 else None
            qq = q[q.host_id == h]; yy = (qq.pred == t).values; H.append(dict(host_id=h, type=t, ep_female=len(f), ep_male=len(m), q_female=int(qq.gf.sum()), q_male=int((1 - qq.gf).sum()), diff_episode=100 * (f.mean() - m.mean()), lo=100 * w.low if w else np.nan, hi=100 * w.high if w else np.nan, share_f=100 * yy[qq.gf == 1].mean(), share_m=100 * yy[qq.gf == 0].mean(), diff_question=100 * (yy[qq.gf == 1].mean() - yy[qq.gf == 0].mean())))
    H = pd.DataFrame(H); H.to_csv(f"{O}/host_specific_differences.csv", index=False)
    for t in L:
        for lab, k in (("8 hosts", H[H.type == t]), ("6 hosts with >=5 episodes per gender", H[(H.type == t) & (H.ep_female >= 5) & (H.ep_male >= 5)])):
            v = k.diff_episode.values; sg = np.array(list(itertools.product([-1, 1], repeat=len(v)))); tt = stats.ttest_1samp(v, 0); c = tt.confidence_interval()
            R.append(dict(spec=f"equal-host weighting ({lab})", type=t, procedure="A_signflip_exact", est=v.mean(), lo=c.low, hi=c.high, p=float((np.abs((sg * v).mean(1)) >= abs(v.mean()) - 1e-12).mean()), p_t=tt.pvalue, clusters=len(v), positive_hosts=int((v > 0).sum()), status="ok"))
    finish(R, "gender_main")


def sens():
    q = gender_pool(); R = []; B = lambda d: dummies(d.pred.values); ej = pd.read_csv(f"{O}/episode_role_checks.csv").set_index("episode_id"); ratio = q.episode_id.map(ej.guest_to_host_questions)
    S = {"dedup within episode": ~q.dup, ">=4 words": q.words >= 4, "confidence >= 0.5": q.confidence >= .5, "confidence >= 0.6": q.confidence >= .6, "confidence >= 0.7": q.confidence >= .7, "never-labelled rows": ~q.labelled, "not in training": ~q.in_train, "without ep_202": ~q.episode_id.str.startswith("ep_202_"), "without monologue-like episodes (guest < 10% of words)": q.episode_id.map(ej.guest_word_share) >= .10, "guest asks < 2x host questions": ratio < 2, "guest asks < 1x host questions": ratio < 1,
         "without Raj Shamani": q.host_id != "Raj Shamani", "without Raj + Ranveer": ~q.host_id.isin(["Raj Shamani", "Ranveer A"]), "without Raj + Ranveer + Karishma": ~q.host_id.isin(["Raj Shamani", "Ranveer A", "Karishma Mehta"]), "development hosts": q.split == "dev"}
    for k, m in S.items(): d = q[m]; R += spec_rows(k, d, B(d), odds=k in ("never-labelled rows", "dedup within episode"))
    for k, m in S.items():   # conditional permutation for the same samples
        d = q[m]; b, pt, pb, ne, nh = permute(B(d), d, 4999); R += [dict(spec=k, type=t, procedure="B_permutation", est=100 * b[j], p=pt[j], episodes=ne, clusters=nh, status="ok") for j, t in enumerate(L)]
    d = q[q.split == "test"]; r = [LinCluster(B(d)[:, j], d.gf.values, np.zeros((len(d), 0)), d.host_id.values, pd.factorize(d.host_id)[0]) for j in range(6)]; R += [dict(spec="unseen test hosts (2 identifying hosts)", type=t, procedure="A_host_wild", est=100 * m.beta[0] / m.scale, clusters=m.G, identifying_clusters=m.n_ident, status="point estimate only: 2 identifying hosts") for t, m in zip(L, r)]
    b, pt, pb, ne, nh = permute(B(d), d, 4999); R += [dict(spec="unseen test hosts (2 identifying hosts)", type=t, procedure="B_permutation", est=100 * b[j], p=pt[j], episodes=ne, clusters=nh, status="ok") for j, t in enumerate(L)]
    R += spec_rows("v1 predictions", q, dummies(q.v1.values), odds=True); b, pt, pb, ne, nh = permute(dummies(q.v1.values), q, 19999); R += [dict(spec="v1 predictions", type=t, procedure="B_permutation", est=100 * b[j], p=pt[j], p_unstudentised=pb[j], episodes=ne, clusters=nh, status="ok") for j, t in enumerate(L)]
    n = q.groupby("episode_id").qid.transform("size"); mw = q.groupby("episode_id").words.transform("mean"); z = (q.ep_num - 209) / 120
    R += spec_rows("+ log questions per episode", q, B(q), Z=np.log(n.values)[:, None]); R += spec_rows("+ episode number (quadratic)", q, B(q), Z=np.column_stack([z, z ** 2])); R += spec_rows("+ mean question length in episode", q, B(q), Z=mw.values[:, None])
    R += spec_rows("soft labels (raw probabilities)", q, q[P].values); T = json.load(open(f"{O}/calibration.json"))["T_final"]; lp = np.log(np.clip(q[P].values, 1e-12, 1)) / T; c = np.exp(lp - lp.max(1, keepdims=True)); c /= c.sum(1, keepdims=True); R += spec_rows("soft labels (temperature scaled)", q, c)
    for lab, Pm in (("raw", q[P].values), ("temperature scaled", c)):
        rng = np.random.default_rng(5); cum = Pm.cumsum(1); cum[:, -1] = 1.0; E_, V_ = [], []
        for _ in range(50):
            y = dummies(np.array(L)[(rng.random(len(q))[:, None] > cum).sum(1)]); m = [LinCluster(y[:, j], q.gf.values, np.zeros((len(q), 0)), q.host_id.values, pd.factorize(q.host_id)[0]) for j in range(6)]; E_.append([x.beta[0] / x.scale for x in m]); V_.append([(x.se2 / x.scale) ** 2 for x in m]); df = m[0].df
        E_, V_ = np.array(E_), np.array(V_); tot = V_.mean(0) + (1 + 1 / 50) * E_.var(0, ddof=1); tq = stats.t.ppf(.975, df); est = E_.mean(0); se = np.sqrt(tot)
        R += [dict(spec=f"multiple imputation, 50 draws ({lab})", type=t, procedure="A_CR2_rubin", est=100 * est[j], lo=100 * (est[j] - tq * se[j]), hi=100 * (est[j] + tq * se[j]), p=float(2 * stats.t.sf(abs(est[j] / se[j]), df)), df=df, between_share=float((1.02 * E_.var(0, ddof=1) / tot)[j]), status="ok") for j, t in enumerate(L)]
    finish(R, "gender_sensitivity")


def loho():
    q = gender_pool(); R = []
    for h in [x for x, g in q.groupby("host_id") if g.gf.nunique() == 2]:
        d = q[q.host_id != h]; R += [dict(x, left_out=h) for x in spec_rows(f"without {h}", d, dummies(d.pred.values))]; b, pt, pb, ne, nh = permute(dummies(d.pred.values), d, 4999); R += [dict(spec=f"without {h}", left_out=h, type=t, procedure="B_permutation", est=100 * b[j], p=pt[j], status="ok") for j, t in enumerate(L)]
    finish(R, "gender_loho")


def ref():
    r = reference_sample(); m = r[r.groupby("host_id").gf.transform("nunique") == 2].copy(); R = []; META = dict(rows=len(r), rows_mixed_hosts=len(m), hosts=int(m.host_id.nunique()), max_weight=float(r.w.max()), median_weight=float(r.w.median()), kish_n=float(m.w.sum() ** 2 / (m.w ** 2).sum()))
    for src, lab in (("label", "reference labels (LLM, design weighted)"), ("pred", "B1 out-of-sample predictions, same rows and weights"), ("v1", "v1 predictions, same rows and weights")):
        for t in L:
            y = (m[src] == t).astype(float).values
            for cl, pr in (("host_id", "A_host_wild"), ("episode_id", "B_episode_wild_CI")):
                o = weighted_host_fit(y, m.gf.values, m.w.values, m.host_id.values, m[cl].values).result(True); R.append(row(lab, t, o, m, pr, status="ok"))
    d = (m.pred == "personal").astype(float).values - (m.label == "personal").astype(float).values
    for cl, pr in (("host_id", "A_host_wild"), ("episode_id", "B_episode_wild_CI")): R.append(row("B1 minus reference (personal), same rows", "personal", weighted_host_fit(d, m.gf.values, m.w.values, m.host_id.values, m[cl].values).result(True), m, pr, status="ok"))
    u = m[m.w <= np.quantile(m.w, .99)]
    for src, lab in (("label", "reference labels, weights trimmed at 99th percentile"),):
        for t in L: R.append(row(lab, t, weighted_host_fit((u[src] == t).astype(float).values, u.gf.values, u.w.values, u.host_id.values, u.episode_id.values).result(True), u, "B_episode_wild_CI", status="ok"))
    json.dump(META, open(f"{O}/reference_sample.json", "w"), indent=1); print(META); finish(R, "gender_reference")


def combine():
    M = pd.read_csv(f"{O}/gender_main.csv"); S = pd.read_csv(f"{O}/gender_sensitivity.csv"); R = pd.read_csv(f"{O}/gender_reference.csv"); V = pd.read_csv(f"{O}/gender_loho.csv"); A = pd.concat([M.assign(table="main"), S.assign(table="sensitivity"), R.assign(table="reference"), V.assign(table="loho")]); A["p_holm"] = np.nan; A["holm_family"] = ""
    A = A.reset_index(drop=True)
    for (tb, s, p), g in A[(A.status == "ok") & A.p.notna()].groupby(["table", "spec", "procedure"]):
        if set(g.type) == set(L) and len(g) == 6 and p != "B_episode_wild_CI": A.loc[g.index, "p_holm"] = holm(g.p.values); A.loc[g.index, "holm_family"] = f"{tb}|{s}|{p}"
        if set(g.type) == set(L) and len(g) == 6 and g.p_cr2.notna().all(): A.loc[g.index, "p_cr2_holm"] = holm(g.p_cr2.values)
    A.to_csv(f"{O}/gender_all_estimates.csv", index=False); pr = "primary: host FE, question weighted"; C = []
    get = lambda s, p, tb=None: A[(A.spec == s) & (A.procedure == p)].set_index("type")
    a, b, ci = get(pr, "A_host_wild"), get(pr, "B_permutation"), get(pr, "B_episode_wild_CI"); v = get("v1 predictions", "A_host_wild"); n = get("never-labelled rows", "A_host_wild"); rf = get("reference labels (LLM, design weighted)", "A_host_wild")
    for t in L:
        lo = A[(A.table == "loho") & (A.type == t) & (A.procedure == "A_host_wild")].est; sg = np.sign(a.est[t]); stable = bool((np.sign(lo) == sg).all()); same = all(np.sign(x.est[t]) == sg for x in (v, n, rf)); ah, bh = a.p_holm[t], b.p_holm[t]
        c = "supported" if ah < .05 and bh < .05 and stable else "tentative" if bh < .05 and stable and same else "exploratory" if min(a.p[t], b.p[t]) < .05 else "unsupported"
        C.append(dict(type=t, est=a.est[t], A_lo=a.lo[t], A_hi=a.hi[t], A_p=a.p[t], A_holm=ah, A_cr2_p=a.p_cr2[t], A_cr2_holm=a.p_cr2_holm[t], B_lo=ci.lo[t], B_hi=ci.hi[t], B_perm_p=b.p[t], B_perm_holm=bh, OR=a.OR[t], OR_lo=a.OR_lo[t], OR_hi=a.OR_hi[t], identifying_hosts=a.identifying_clusters[t], g_eff=a.g_eff[t], loho_min=lo.min(), loho_max=lo.max(), loho_sign_stable=stable, same_sign_v1_unlabelled_reference=same, classification=c))
    C = pd.DataFrame(C); C.to_csv(f"{O}/gender_classification.csv", index=False); pd.set_option("display.width", 300, "display.max_columns", 40); print(C.round(4).to_string())


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore"); globals()[sys.argv[1]]()
