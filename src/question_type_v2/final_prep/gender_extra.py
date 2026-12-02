#!/usr/bin/env python3
"""Extra robustness for the final guest-gender analysis (reads pool_predictions.csv + gender_analysis/gee_main.csv; CPU).
adjusted_p.csv        Bonferroni / Holm / BH over the six types, per model family
hostfe_hostcluster.csv host fixed effects logit with host-clustered CR1 SE, t(G-1); hosts with both guest genders only
permutation.csv       within-host permutation of guest gender over episodes (episode-mean share difference, host-stratified), 5000 draws
leave_one_host_out.csv  M2 re-fitted without each mixed-gender host
subsets.csv           M2 on: dev hosts, test hosts, questions not used for training/evaluation labels, episode-level WLS host FE (HC1 by host)"""
import os, sys
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf, warnings
from scipy import stats
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings("ignore"); sys.path.insert(0, "src/question_type_v2")
from gender_analysis import gee_fit, T
D = "results/question_type_v2"; G = f"{D}/final/gender_analysis"
pool = pd.read_csv(f"{D}/pool_host_questions.csv", usecols=["qid", "episode_id", "host_id", "host_gender", "guest_gender"])
q = pool.merge(pd.read_csv(f"{D}/final/pool_predictions.csv"), on="qid", validate="one_to_one"); q = q[q.guest_gender.isin(["male", "female"])].copy()
q["gf"] = (q.guest_gender == "female").astype(int); q["hf"] = (q.host_gender == "female").astype(int)
for t in T: q[f"y_{t}"] = (q.pred == t).astype(int)
m = pd.read_csv(f"{G}/gee_main.csv"); out = []
for mod, g in m.groupby("model"):
    g = g.copy(); ok = g.p.notna(); fam = int(ok.sum())
    for nm, me in (("p_bonferroni", "bonferroni"), ("p_holm", "holm"), ("p_bh", "fdr_bh")):
        g.loc[ok, nm] = multipletests(g.p[ok], method=me)[1]
    g["family_size"] = fam; out.append(g)
pd.concat(out).to_csv(f"{G}/adjusted_p.csv", index=False)
mixed = [h for h, g in q.groupby("host_id") if g.gf.nunique() == 2]; qm = q[q.host_id.isin(mixed)].copy(); rows = []
for t in T:
    d = qm.assign(y=qm[f"y_{t}"]); d = d[d.groupby("host_id").y.transform("nunique") > 1]
    r = smf.glm("y ~ gf + C(host_id)", d, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": d.host_id.astype("category").cat.codes})
    b, se, k = r.params["gf"], r.bse["gf"], d.host_id.nunique(); tc = stats.t.ppf(.975, k - 1)
    rows.append(dict(type=t, n=len(d), n_hosts=k, OR=np.exp(b), lo=np.exp(b - tc * se), hi=np.exp(b + tc * se), p=2 * stats.t.sf(abs(b / se), k - 1)))
h = pd.DataFrame(rows); h["p_holm"] = multipletests(h.p, method="holm")[1]; h.to_csv(f"{G}/hostfe_hostcluster.csv", index=False)
ep = qm.groupby("episode_id").agg(host=("host_id", "first"), gf=("gf", "first"), n=("pred", "size"), **{t: (f"y_{t}", "mean") for t in T}).reset_index()
codes = [np.where(ep.host == x)[0] for x in mixed]; gf = ep.gf.values.copy(); w = np.array([min(gf[c].sum(), (1 - gf[c]).sum()) for c in codes], float)
def diff(g, Y): return np.sum([wi * (Y[c][g[c] == 1].mean(0) - Y[c][g[c] == 0].mean(0)) for wi, c in zip(w, codes)], axis=0) / w.sum()
Y = ep[T].values; obs = diff(gf, Y); rng = np.random.default_rng(1); ct = np.zeros(6); N = 5000
for _ in range(N):
    g = gf.copy()
    for c in codes: g[c] = rng.permutation(g[c])
    ct += np.abs(diff(g, Y)) >= np.abs(obs) - 1e-12
pm = pd.DataFrame(dict(type=T, diff_share=obs, n_episodes=len(ep), n_hosts=len(mixed), p_perm=(ct + 1) / (N + 1))); pm["p_holm"] = multipletests(pm.p_perm, method="holm")[1]; pm.to_csv(f"{G}/permutation.csv", index=False)
rows = [dict(left_out=x, type=t, **gee_fit("y ~ gf + C(host_id)", qm[qm.host_id != x].assign(y=qm[qm.host_id != x][f"y_{t}"]), "episode_id", "gf")) for x in mixed for t in T]
pd.DataFrame(rows).to_csv(f"{G}/leave_one_host_out.csv", index=False)
hs = pd.read_csv(f"{D}/host_split.csv").set_index("host_id").split; used = set(pd.read_csv(f"{D}/final_prep/train_dev_plus_enrichment.csv").qid) | set(pd.read_csv(f"{D}/final_prep/test_llm_usable.csv").qid)
rows = []
for nm, d in (("all", qm), ("development_hosts", qm[qm.host_id.map(hs) == "dev"]), ("test_hosts", qm[qm.host_id.map(hs) == "test"]), ("not_in_labelled_sets", qm[~qm.qid.isin(used)])):
    for t in T: rows.append(dict(subset=nm, n=len(d), type=t, **gee_fit("y ~ gf + C(host_id)", d.assign(y=d[f"y_{t}"]), "episode_id", "gf")))
for t in T:
    r = smf.wls(f"{t} ~ gf + C(host)", ep, weights=ep.n).fit(cov_type="cluster", cov_kwds={"groups": ep.host.astype("category").cat.codes}); k = ep.host.nunique(); b, se = r.params["gf"], r.bse["gf"]; tc = stats.t.ppf(.975, k - 1)
    rows.append(dict(subset="episode_wls_hostFE_hostcluster", n=len(ep), type=t, coef=b, se=se, lo=b - tc * se, hi=b + tc * se, p=2 * stats.t.sf(abs(b / se), k - 1), n_clusters=k, ok=True))
pd.DataFrame(rows).to_csv(f"{G}/subsets.csv", index=False)
print(pd.concat(out)[lambda x: x.model == "M2_hostFE_episode_cluster"].round(4).to_string()); print(h.round(4).to_string()); print(pm.round(4).to_string())
