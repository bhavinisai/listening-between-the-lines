#!/usr/bin/env python3
"""
Verification of the host-adjusted sentiment-dynamics models (dynamics_host_sensitivity.py).
Uses only the saved derived tables; no model training, rescoring or new sentiment experiment.

For every scorer x test x spec it records:
  - design-matrix columns, numerical rank, scaled condition number, aliased columns
  - whether the REPORTED term is identifiable (rank(X) - rank(X without term) == 1)
  - whether the pooled-small-host fallback was needed (and why the original design failed:
    rank deficiency vs. hosts without outcome variation)
  - convergence (warnings, iterations, finite SEs)
  - for rank-deficient designs: a full-rank refit (aliased columns dropped) and the reported term
Plus: independent host counts by host gender (named and unnamed), per analytic sample;
Holm/BH multiplicity corrections of the headline tests; and, for the within-host female-guest
tone difference, effective cluster counts, t(G_eff-1) inference, a wild cluster bootstrap
(null imposed, Webb weights) and leave-one-host-out estimates.

Outputs: results/sentiment/dynamics_host_sensitivity/verification/
"""

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.dirname(__file__))
import dynamics_host_sensitivity as dhs  # noqa: E402

OUT = f"{dhs.OUT}/verification"
F = dhs.F
RNG = np.random.default_rng(20261127)


def rank(X):
    return int(np.linalg.matrix_rank(X)) if X.shape[1] else 0


def design_info(model, term):
    X = np.asarray(model.exog, float)
    names = list(model.exog_names)
    norms = np.linalg.norm(X, axis=0)
    Xs = X / np.where(norms == 0, 1, norms)
    r = rank(Xs)
    j = names.index(term)
    r_wo = rank(np.delete(Xs, j, axis=1))
    # greedy aliased-column detection; the reported term is placed first so it is always kept
    order = [j] + [k for k in range(len(names)) if k != j]
    keep, cur = [], np.empty((X.shape[0], 0))
    for k in order:
        cand = np.column_stack([cur, Xs[:, k]])
        if rank(cand) > cur.shape[1]:
            keep.append(k)
            cur = cand
    aliased = [names[k] for k in range(len(names)) if k not in keep]
    sv = np.linalg.svd(Xs, compute_uv=False)
    cond = float(sv[0] / sv[r - 1]) if r else np.nan
    return dict(n_cols=len(names), rank=r, rank_deficiency=len(names) - r, cond_scaled_fullrank=cond,
                term_identifiable=bool(r - r_wo == 1), aliased_cols=";".join(aliased)), sorted(keep)


def fit_logged(formula, d, family, groups, br):
    """Same logic as dhs.fit_gee, but records fallback use, warnings and convergence."""
    info = dict(fallback=False, fallback_reason="", hosts_pooled=0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            m = smf.gee(formula, groups=groups, data=d, family=family, cov_struct=sm.cov_struct.Independence())
            res = m.fit(cov_type="bias_reduced") if br else m.fit()
        except (np.linalg.LinAlgError, ValueError) as e:
            if "C(host)" not in formula:
                raise
            n = d.groupby("host").size()
            d = d.assign(host_fe=np.where(d.host.map(n) >= dhs.MIN_HOST, d.host, "small_hosts_pooled"))
            info.update(fallback=True, fallback_reason=str(e)[:60], hosts_pooled=int((n < dhs.MIN_HOST).sum()))
            formula = formula.replace("C(host)", "C(host_fe)")
            m = smf.gee(formula, groups=groups, data=d, family=family, cov_struct=sm.cov_struct.Independence())
            res = m.fit(cov_type="bias_reduced") if br else m.fit()
    msgs = sorted({str(x.message)[:80] for x in w if "converge" in str(x.message).lower()
                   or issubclass(x.category, (RuntimeWarning,)) or "singular" in str(x.message).lower()})
    hist = getattr(m, "fit_history", {}) or {}
    info.update(iterations=len(hist.get("params", [])) or np.nan, warnings="|".join(msgs),
                converged=bool(not any("converge" in s.lower() for s in msgs)), all_se_finite=bool(np.isfinite(res.bse).all()))
    return m, res, d, formula, info


def full_rank_refit(m, keep, family, groups, br, term):
    X = np.asarray(m.exog, float)[:, keep]
    names = [m.exog_names[k] for k in keep]
    g = sm.GEE(m.endog, X, groups=m.groups, family=family, cov_struct=sm.cov_struct.Independence())
    j = names.index(term)
    r = g.fit()  # robust (CR0) sandwich
    out = dict(fullrank_coef=float(r.params[j]), fullrank_se_robust=float(r.bse[j]), fullrank_bias_reduced="n/a")
    if br:
        try:
            rb = g.fit(cov_type="bias_reduced")
            out.update(fullrank_bias_reduced="ok", fullrank_se_bias_reduced=float(rb.bse[j]))
        except np.linalg.LinAlgError:
            # I - H_gg is singular when a cluster has its own fixed-effect dummy (cluster = host, host FE)
            out["fullrank_bias_reduced"] = "undefined: singular I-H_gg (cluster has own FE dummy)"
    return out


def no_variation_hosts(d, y):
    s = d.groupby("host")[y].agg(["min", "max", "size"])
    return int((s["min"] == s["max"]).sum())


def wild_cluster_boot(g, reps=9999):
    """WCR bootstrap (null guest_female = 0 imposed), Webb six-point weights, CR1 t-statistic,
    host clusters, host fixed effects."""
    H = pd.get_dummies(g.host, drop_first=True, dtype=float).values
    y = g.valence.values
    X = np.column_stack([np.ones(len(g)), g.guest_female.values, H])
    X0 = np.column_stack([np.ones(len(g)), H])
    cl = pd.factorize(g.host)[0]
    G = cl.max() + 1
    XtXi = np.linalg.pinv(X.T @ X)
    P = XtXi @ X.T

    def tstat(yv):
        b = P @ yv
        u = yv - X @ b
        sc = np.zeros((G, X.shape[1]))
        np.add.at(sc, cl, X * u[:, None])
        V = XtXi @ (sc.T @ sc) @ XtXi * (G / (G - 1)) * ((len(yv) - 1) / (len(yv) - X.shape[1]))
        return b[1] / np.sqrt(V[1, 1]), b[1]

    t0, b0 = tstat(y)
    b_r = np.linalg.lstsq(X0, y, rcond=None)[0]
    yhat, u_r = X0 @ b_r, y - X0 @ b_r
    webb = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])
    ts = np.empty(reps)
    for i in range(reps):
        wg = RNG.choice(webb, G)
        ts[i] = tstat(yhat + wg[cl] * u_r)[0]
    return float(b0), float(t0), float((np.abs(ts) >= abs(t0)).mean())


def main():
    os.makedirs(OUT, exist_ok=True)
    pool = pd.read_csv("results/question_type_v2/pool_host_questions.csv",
                       usecols=["episode_id", "host_id", "host_gender"], low_memory=False).drop_duplicates("episode_id")
    host = pool.set_index("episode_id").host_id
    hg_pool = pool.groupby("host_id").host_gender.agg(lambda s: "|".join(sorted(set(s.astype(str)))))
    design_rows, host_rows, guest_rows = [], [], []
    for sc, d0 in dhs.SCORERS.items():
        pairs = pd.read_csv(f"{d0}/adjacent_pairs.csv", low_memory=False)
        ev = pd.read_csv(f"{d0}/recovery_events.csv")
        tone = pd.read_csv(f"{d0}/episode_role_tone.csv")
        for x in (pairs, ev, tone):
            x["host"] = x.episode_id.map(host)
        pairs, ev, tone = pairs[pairs.host.notna()], ev[ev.host.notna()], tone[tone.host.notna()]
        specs = {"A": ("", "episode_id", False), "B": (" + C(host)", "episode_id", False), "C": (" + C(host)", "host", True)}
        jobs = []
        d = dhs.mixed_only(pairs[pairs.resp_role == "GUEST"], "prev_gender", "resp_gender")
        jobs.append(("mirroring_guest", d, f"v_cur ~ v_prev * C(prev_gender, {F}) + v_prev * C(resp_gender, {F})",
                     sm.families.Gaussian(), [f"v_prev:C(prev_gender, {F})[T.male]"], "v_cur"))
        d = dhs.mixed_only(pairs, "prev_gender", "resp_gender")
        for y, name in [("neg_step", "valence_drop"), ("esc_step", "arousal_step")]:
            jobs.append((name, d, f"{y} ~ C(resp_role) + C(prev_gender, {F}) + C(resp_gender, {F})",
                         sm.families.Binomial(), [f"C(prev_gender, {F})[T.male]"], y))
        d = dhs.mixed_only(ev, "resp_gender", "neg_gender")
        jobs.append(("recovery", d, f"immediate ~ C(resp_role) + C(resp_gender, {F}) + C(neg_gender, {F})",
                     sm.families.Binomial(), ["C(resp_role)[T.HOST]", f"C(resp_gender, {F})[T.male]"], "immediate"))

        # ---- host counts per analytic sample (host gender from the dyad prefix of each episode)
        def hcount(dd, sample):
            e = dd.drop_duplicates("episode_id")[["episode_id", "host", "dyad"]].copy()
            e["host_gender_dyad"] = e.dyad.str.split("->").str[0].str.lower()
            e["named"] = ~e.host.astype(str).str.lower().str.startswith("unknown")
            per = e.groupby("host").agg(hg=("host_gender_dyad", lambda s: "|".join(sorted(set(s)))),
                                        named=("named", "first"), episodes=("episode_id", "size"))
            for (hgv, nm), grp in per.groupby(["hg", "named"]):
                host_rows.append(dict(scorer=sc, sample=sample, host_gender=hgv, named=bool(nm),
                                      hosts=len(grp), episodes=int(grp.episodes.sum()),
                                      hosts_ge2_episodes=int((grp.episodes >= 2).sum())))

        hcount(tone, "episode_role_tone (all)")
        for name, dd, *_ in jobs:
            hcount(dd, name)

        for name, dd, base, fam, terms, y in jobs:
            for sp, (fe, grp, br) in specs.items():
                m, res, dfit, ffit, info = fit_logged(base + fe, dd, fam, grp, br)
                for term in terms:
                    di, keep = design_info(m, term)
                    rec = dict(scorer=sc, test=name if name != "recovery" else
                               ("recovery_host" if "resp_role" in term else "recovery_resp_male"),
                               spec=sp, term=term, n=int(res.nobs), clusters=int(dfit[grp].nunique()),
                               effect_coef=float(res.params[term]), se=float(res.bse[term]), p=float(res.pvalues[term]),
                               formula_used=ffit, **info, **di)
                    if fe and not info["fallback"] and fam.__class__.__name__ == "Binomial":
                        rec["hosts_no_outcome_variation"] = no_variation_hosts(dd, y)
                    elif fe and info["fallback"]:
                        rec["hosts_no_outcome_variation"] = no_variation_hosts(dd, y)
                    if di["rank_deficiency"] > 0:
                        fr = full_rank_refit(m, keep, fam, grp, br, term)
                        rec.update(**fr, fullrank_matches=bool(abs(fr["fullrank_coef"] - rec["effect_coef"]) < 1e-6))
                    if br:
                        # same model, plain robust (CR0) and CR1-scaled host-clustered SEs for comparison
                        r0 = m.fit()
                        G = dfit[grp].nunique()
                        rec.update(se_robust_cr0=float(r0.bse[term]), se_cr1=float(r0.bse[term] * np.sqrt(G / (G - 1))),
                                   p_cr1_t=float(2 * stats.t.sf(abs(r0.params[term] / (r0.bse[term] * np.sqrt(G / (G - 1)))), G - 1)))
                    if fe and info["fallback"]:
                        # what made the original design fail: its rank, before pooling
                        m0 = smf.gee(base + fe, groups=grp, data=dd, family=fam, cov_struct=sm.cov_struct.Independence())
                        X0 = np.asarray(m0.exog, float)
                        X0 = X0 / np.where(np.linalg.norm(X0, axis=0) == 0, 1, np.linalg.norm(X0, axis=0))
                        rec["original_design_rank_deficiency"] = X0.shape[1] - rank(X0)
                    design_rows.append(rec)

        # ---- guest-tone OLS (same as dhs) + within-host diagnostics
        g = tone[(tone.role == "GUEST") & (tone.dyad != "MALE->UNKNOWN")].copy()
        g["guest_female"] = g.dyad.str.endswith("FEMALE").astype(int)
        g["host_female"] = g.dyad.str.startswith("FEMALE").astype(int)
        for sp, fe, grp, term in [("A", " + host_female", "episode_id", "guest_female"), ("B", " + C(host)", "episode_id", "guest_female"),
                                  ("C", " + C(host)", "host", "guest_female"), ("C", " + host_female", "host", "host_female")]:
            mod = smf.ols(f"valence ~ guest_female{fe}", g)
            res = mod.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g[grp])[0]})
            di, _ = design_info(mod, term)
            design_rows.append(dict(scorer=sc, test=f"guest_tone_{term}", spec=sp, term=term, n=int(res.nobs),
                                    clusters=int(g[grp].nunique()), effect_coef=float(res.params[term]),
                                    se=float(res.bse[term]), p=float(res.pvalues[term]), formula_used=f"valence ~ guest_female{fe}",
                                    fallback=False, converged=True, all_se_finite=bool(np.isfinite(res.bse).all()), **di))
        per = g.groupby("host").agg(n=("guest_female", "size"), nf=("guest_female", "sum"), hf=("host_female", "first"))
        within = per[(per.nf > 0) & (per.nf < per.n)]
        G_eff = len(within)
        res = smf.ols("valence ~ guest_female + C(host)", g).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g.host)[0]})
        b, se = float(res.params["guest_female"]), float(res.bse["guest_female"])
        tcrit = stats.t.ppf(0.975, G_eff - 1)
        b_wb, t_wb, p_wb = wild_cluster_boot(g)
        loo = []
        for h in within.index:
            gg = g[g.host != h]
            loo.append(float(smf.ols("valence ~ guest_female + C(host)", gg).fit().params["guest_female"]))
        guest_rows.append(dict(scorer=sc, coef=b, cr1_se=se, p_normal=float(res.pvalues["guest_female"]),
                               hosts_total=int(per.shape[0]), hosts_with_both_guest_genders=G_eff,
                               episodes_in_those_hosts=int(within.n.sum()),
                               female_hosts_with_both=int(within.hf.sum()), male_hosts_with_both=int((within.hf == 0).sum()),
                               ci_t_lo=b - tcrit * se, ci_t_hi=b + tcrit * se,
                               p_t_Geff_minus1=float(2 * stats.t.sf(abs(b / se), G_eff - 1)),
                               wild_boot_t=t_wb, wild_boot_p=p_wb, loo_min=min(loo), loo_max=max(loo),
                               loo_all_positive=bool(min(loo) > 0)))

    des = pd.DataFrame(design_rows)
    des.to_csv(f"{OUT}/design_checks.csv", index=False)
    hc = pd.DataFrame(host_rows)
    hc.to_csv(f"{OUT}/host_counts_by_gender.csv", index=False)
    gt = pd.DataFrame(guest_rows)
    gt.to_csv(f"{OUT}/female_guest_within_host.csv", index=False)
    hg_pool.rename("host_gender_pool").to_csv(f"{OUT}/host_gender_from_question_pool.csv")

    # ---- multiplicity: confirmatory headline tests (arousal excluded: exploratory)
    hs = pd.read_csv(f"{dhs.OUT}/host_sensitivity.csv")
    head = ["guest_tone_guest_female", "guest_tone_host_female", "mirroring_guest", "valence_drop",
            "recovery_host", "recovery_resp_male"]
    mt = []
    for (sc, sp), grp in hs[hs.test.isin(head)].groupby(["scorer", "spec"]):
        grp = grp.copy()
        grp["p_holm_family"] = multipletests(grp.p, method="holm")[1]
        grp["p_bh_family"] = multipletests(grp.p, method="fdr_bh")[1]
        grp["family_size"] = len(grp)
        mt.append(grp)
    mt = pd.concat(mt)
    allC = mt[mt.spec == "C"].copy()
    allC["p_holm_all_scorers_specC"] = multipletests(allC.p, method="holm")[1]
    mt = mt.merge(allC[["scorer", "test", "spec", "p_holm_all_scorers_specC"]], how="left", on=["scorer", "test", "spec"])
    mt.to_csv(f"{OUT}/multiplicity.csv", index=False)

    summ = dict(
        n_fits=int(len(des)),
        any_nonconverged=bool((~des.converged.astype(bool)).any()),
        any_nonfinite_se=bool((~des.all_se_finite.astype(bool)).any()),
        rank_deficient_fits=des.loc[des.rank_deficiency > 0, ["scorer", "test", "spec", "rank_deficiency", "aliased_cols",
                                                               "term_identifiable"]].to_dict("records"),
        reported_terms_not_identifiable=des.loc[~des.term_identifiable, ["scorer", "test", "spec", "term"]].to_dict("records"),
        fallback_fits=des.loc[des.fallback.astype(bool), ["scorer", "test", "spec", "hosts_pooled", "fallback_reason"]]
        .drop_duplicates(["scorer", "test", "spec"]).to_dict("records"),
        max_cond_scaled=float(des.cond_scaled_fullrank.max()),
    )
    json.dump(summ, open(f"{OUT}/verification_summary.json", "w"), indent=2, default=str)
    pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 40)
    print(json.dumps(summ, indent=2, default=str))
    print(des[["scorer", "test", "spec", "n_cols", "rank", "rank_deficiency", "term_identifiable", "fallback",
               "converged", "iterations", "cond_scaled_fullrank", "effect_coef", "se", "p"] + [c for c in ("se_cr1", "p_cr1_t", "fullrank_bias_reduced") if c in des]].round(4).to_string(index=False))
    print(hc.to_string(index=False))
    print(gt.round(4).T.to_string())
    print(mt[["scorer", "test", "spec", "p", "p_holm_family", "p_bh_family", "p_holm_all_scorers_specC"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
