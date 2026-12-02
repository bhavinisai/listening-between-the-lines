#!/usr/bin/env python3
"""
Host-adjusted sensitivity of the sentiment-dynamics headline findings, re-using the
derived tables that sentiment_dynamics.py already saved for each scorer (no model
training, no corpus inference, no change to any existing result).

Scorers (directories written by sentiment_dynamics.py):
    gold_tuned    results/sentiment                      (turn_scores.csv; model fine-tuned on the 400 gold turns)
    zero_shot     results/sentiment/robustness_zeroshot  (zero-shot cardiff_xlmr_multi valence)
    llm_first     results/sentiment/llm_model            (turn_scores_llm.csv)
    llm2_final    results/sentiment/llm_model2           (turn_scores_llm2.csv; RETAINED corpus scorer, models/llm2_valence)

Headline tests and specifications
    A  original: GEE, independence, clustered by episode (reproduces sentiment_dynamics_stats.csv)
    B  + host fixed effects (C(host)), clustered by episode
    C  + host fixed effects, clustered by HOST (35 clusters; bias-reduced sandwich SE)
Tests:
    mirroring_guest   v_cur ~ v_prev*C(prev_gender) + v_prev*C(resp_gender), GUEST responding;
                      term v_prev:prev_gender[male]. When the guest responds the previous speaker is
                      the host, so this is a between-host comparison of slopes: host FE adjust
                      intercepts only; spec C is the relevant inference (few female hosts).
    valence_drop      neg_step ~ resp_role + prev_gender + resp_gender (logit); term prev_gender[male]
    arousal_step      esc_step ~ same; term prev_gender[male]
    recovery_host     immediate ~ resp_role + resp_gender + neg_gender (logit); term resp_role[HOST]
    guest_tone_gender episode mean GUEST valence ~ guest_female (+ host FE in B/C); OLS, cluster as stated
                      (within-host guest-gender difference; replaces the 4-dyad Kruskal-Wallis)
Also: checks that the llm2_final tables come from turn_scores_llm2.csv and that turn_scores_llm2
gold-turn probabilities equal models/llm2_valence's S0 gold probabilities.

Outputs: results/sentiment/dynamics_host_sensitivity/{host_sensitivity.csv, checks.json}
"""

import json
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
S = "results/sentiment"
OUT = f"{S}/dynamics_host_sensitivity"
SCORERS = {"gold_tuned": S, "zero_shot": f"{S}/robustness_zeroshot", "llm_first": f"{S}/llm_model",
           "llm2_final": f"{S}/llm_model2"}
F = "Treatment('female')"


def mixed_only(d, *cols):
    for c in cols:
        d = d[d[c].isin(["male", "female"])]
    return d


FALLBACKS = []


def fit_gee(formula, d, family, groups, bias_reduced=False, tag=""):
    """Fit; if host fixed effects make the design singular (hosts with very few events or no
    outcome variation), pool hosts with < MIN_HOST rows into one 'small hosts' level and refit.
    Every fallback is recorded in checks.json. The clustering variable is never changed."""
    def go(f, data):
        m = smf.gee(f, groups=groups, data=data, family=family, cov_struct=sm.cov_struct.Independence())
        return m.fit(cov_type="bias_reduced") if bias_reduced else m.fit()
    try:
        return go(formula, d)
    except (np.linalg.LinAlgError, ValueError) as e:
        if "C(host)" not in formula:
            raise
        n = d.groupby("host").size()
        d = d.assign(host_fe=np.where(d.host.map(n) >= MIN_HOST, d.host, "small_hosts_pooled"))
        FALLBACKS.append(dict(fit=tag, error=str(e)[:60], hosts_pooled=int((n < MIN_HOST).sum()), min_rows=MIN_HOST))
        return go(formula.replace("C(host)", "C(host_fe)"), d)


MIN_HOST = 30


def row(scorer, test, spec, res, term, logistic, n_clusters, note=""):
    b, se, p = res.params[term], res.bse[term], res.pvalues[term]
    eff = np.exp(b) if logistic else b
    lo, hi = (np.exp(b - 1.96 * se), np.exp(b + 1.96 * se)) if logistic else (b - 1.96 * se, b + 1.96 * se)
    return dict(scorer=scorer, test=test, spec=spec, term=term, effect=eff, ci_lo=lo, ci_hi=hi, p=p,
                scale="odds ratio" if logistic else "coefficient", n=int(res.nobs), n_clusters=n_clusters, note=note)


def main():
    os.makedirs(OUT, exist_ok=True)
    host = (pd.read_csv("results/question_type_v2/pool_host_questions.csv", usecols=["episode_id", "host_id"],
                        low_memory=False).drop_duplicates("episode_id").set_index("episode_id").host_id)
    rows, checks = [], {}
    for sc, d0 in SCORERS.items():
        pairs = pd.read_csv(f"{d0}/adjacent_pairs.csv", low_memory=False)
        ev = pd.read_csv(f"{d0}/recovery_events.csv")
        tone = pd.read_csv(f"{d0}/episode_role_tone.csv")
        for x in (pairs, ev, tone):
            x["host"] = x.episode_id.map(host)
        checks[f"{sc}_unmapped_host_rows"] = int(pairs.host.isna().sum() + ev.host.isna().sum() + tone.host.isna().sum())
        pairs, ev, tone = pairs[pairs.host.notna()], ev[ev.host.notna()], tone[tone.host.notna()]

        specs = {"A": ("", "episode_id", False), "B": (" + C(host)", "episode_id", False), "C": (" + C(host)", "host", True)}
        d = mixed_only(pairs[pairs.resp_role == "GUEST"], "prev_gender", "resp_gender")
        for sp, (fe, grp, br) in specs.items():
            r = fit_gee(f"v_cur ~ v_prev * C(prev_gender, {F}) + v_prev * C(resp_gender, {F}){fe}", d, sm.families.Gaussian(), grp, br, tag=f"{sc}/mirroring/{sp}")
            rows.append(row(sc, "mirroring_guest", sp, r, f"v_prev:C(prev_gender, {F})[T.male]", False, d[grp].nunique(),
                            "between-host slope comparison; host FE adjust intercepts only"))
        d = mixed_only(pairs, "prev_gender", "resp_gender")
        for y, name in [("neg_step", "valence_drop"), ("esc_step", "arousal_step")]:
            for sp, (fe, grp, br) in specs.items():
                r = fit_gee(f"{y} ~ C(resp_role) + C(prev_gender, {F}) + C(resp_gender, {F}){fe}", d, sm.families.Binomial(), grp, br, tag=f"{sc}/{name}/{sp}")
                rows.append(row(sc, name, sp, r, f"C(prev_gender, {F})[T.male]", True, d[grp].nunique()))
        d = mixed_only(ev, "resp_gender", "neg_gender")
        for sp, (fe, grp, br) in specs.items():
            r = fit_gee(f"immediate ~ C(resp_role) + C(resp_gender, {F}) + C(neg_gender, {F}){fe}", d, sm.families.Binomial(), grp, br, tag=f"{sc}/recovery/{sp}")
            rows.append(row(sc, "recovery_host", sp, r, "C(resp_role)[T.HOST]", True, d[grp].nunique()))
            rows.append(row(sc, "recovery_resp_male", sp, r, f"C(resp_gender, {F})[T.male]", True, d[grp].nunique()))
        g = tone[(tone.role == "GUEST") & (tone.dyad != "MALE->UNKNOWN")].copy()
        g["guest_female"] = g.dyad.str.endswith("FEMALE").astype(int)
        g["host_female"] = g.dyad.str.startswith("FEMALE").astype(int)
        for sp, fe, grp in [("A", " + host_female", "episode_id"), ("B", " + C(host)", "episode_id"), ("C", " + C(host)", "host")]:
            r = smf.ols(f"valence ~ guest_female{fe}", g).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g[grp])[0]})
            rows.append(row(sc, "guest_tone_guest_female", sp, r, "guest_female", False, g[grp].nunique(),
                            "episode mean guest valence; A adjusts host gender, B/C within host"))
        r = smf.ols("valence ~ guest_female + host_female", g).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g.host)[0]})
        rows.append(row(sc, "guest_tone_host_female", "C", r, "host_female", False, g.host.nunique(),
                        "between-host only (not identifiable with host FE)"))
        checks[f"{sc}_n_hosts"] = int(tone.host.nunique())

    # provenance checks for the retained scorer
    ts = pd.read_csv(f"{S}/turn_scores_llm2.csv", usecols=["episode_id", "turn_idx", "ft_neg", "ft_neu", "ft_pos", "valence"])
    ap = pd.read_csv(f"{S}/llm_model2/adjacent_pairs.csv", usecols=["episode_id", "turn_idx", "v_cur"])
    m = ap.merge(ts, on=["episode_id", "turn_idx"])
    checks["llm2_pairs_vcur_equals_turn_scores_llm2"] = bool(np.allclose(m.v_cur, m.valence, atol=1e-6))
    checks["llm2_valence_is_ppos_minus_pneg"] = bool(np.allclose(ts.valence, ts.ft_pos - ts.ft_neg, atol=1e-5))
    g = pd.read_csv(f"{S}/gold_sheet_labeled.csv", usecols=["gold_id", "episode_id", "turn_idx"])
    s0 = pd.read_csv(f"{S}/human_adapt/s0/probs_llm2_valence_gold.csv").rename(columns={"id": "gold_id"})
    gm = g.merge(s0, on="gold_id").merge(ts, on=["episode_id", "turn_idx"], how="left")
    checks["gold_turns_found_in_turn_scores_llm2"] = int(gm.ft_neg.notna().sum())
    gm = gm[gm.ft_neg.notna()]
    checks["llm2_valence_S0_vs_turn_scores_llm2_max_abs_diff"] = float(np.abs(gm[["p0", "p1", "p2"]].values - gm[["ft_neg", "ft_neu", "ft_pos"]].values).max())
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT}/host_sensitivity.csv", index=False)
    checks["host_fe_fallbacks"] = FALLBACKS
    json.dump(checks, open(f"{OUT}/checks.json", "w"), indent=2, default=str)
    pd.set_option("display.width", 250, "display.max_rows", 200)
    print(json.dumps(checks, indent=2))
    print(out[["scorer", "test", "spec", "effect", "ci_lo", "ci_hi", "p", "n_clusters"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
