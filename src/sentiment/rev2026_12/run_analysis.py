#!/usr/bin/env python3
"""Revised sentiment dynamics (saved predictions only). python run_analysis.py <scorer>|combine
Scorers: retained, llm_first, gold_tuned, zero_shot, retained_temp (temperature-scaled retained valence; sensitivity only).
Outputs: results/sentiment/rev2026_12/<scorer>/*.csv and combined tables. Plan: analysis_plan.json."""
import itertools, json, os, sys, warnings
import numpy as np, pandas as pd
from patsy import dmatrix
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from inference import LinCluster, NotEstimable, holm, logit_or
import events as E
S = "results/sentiment"; O = f"{S}/rev2026_12"; KEY = ["episode_id", "turn_idx"]


def raw_index():
    """position of every kept turn in the merged but unfiltered transcript (same parser and filters as build_turns.py)"""
    p = f"{O}/raw_turn_index.csv"
    if os.path.exists(p):
        return pd.read_csv(p)
    sys.path.insert(0, "src/topic_control"); sys.path.insert(0, "src/others/v1")
    from topic_control import parse_file, merge_consecutive_same_speaker, raw_word_count
    from interruption_matrix import is_backchannel
    rows = []
    for e in pd.read_csv("results/features/all_episodes.csv").episode_id:
        f = f"data/outputs/whisperx/{e}.txt"
        if not os.path.exists(f):
            continue
        k = 0
        for i, t in enumerate(merge_consecutive_same_speaker(parse_file(f, e))):
            if not is_backchannel(t.text) and raw_word_count(t.text) >= 5:
                rows.append((e, k, i, t.role, t.start)); k += 1
    d = pd.DataFrame(rows, columns=["episode_id", "turn_idx", "raw_idx", "raw_role", "raw_start"]); d.to_csv(p, index=False)
    return d


def load(sc):
    f = {"llm_first": "turn_scores_llm.csv", "retained": "turn_scores_llm2.csv", "retained_temp": "turn_scores_llm2.csv"}.get(sc, "turn_scores.csv")
    d = pd.read_csv(f"{S}/{f}", low_memory=False); n = len(d)
    if sc == "zero_shot":
        d["valence"] = d.zs_valence; d["valence_label"] = np.where(d.valence <= -.25, "negative", np.where(d.valence >= .25, "positive", "neutral"))
    if sc == "retained_temp":
        ch = json.load(open(f"{S}/human_adapt/adapt/choices.json")); T = np.mean([r["T"] for r in find_T(ch)]); print("temperature", T)
        lp = np.log(np.clip(d[["ft_neg", "ft_neu", "ft_pos"]].values, 1e-12, 1)) / T; q = np.exp(lp - lp.max(1, keepdims=True)); q /= q.sum(1, keepdims=True); d["valence"] = q[:, 2] - q[:, 0]
    r = raw_index(); d = d.merge(r, on=KEY, how="left", validate="one_to_one")
    assert len(d) == n == 69486 and d.raw_idx.notna().all() and (d.raw_role == d.role).all() and np.allclose(d.raw_start, d.start), "raw index mismatch"
    assert not d[["valence", "arousal"]].isna().any().any()
    h = pd.read_csv("results/question_type_v2/pool_host_questions.csv", usecols=["episode_id", "host_id"], low_memory=False).drop_duplicates("episode_id").set_index("episode_id").host_id
    d["host"] = d.episode_id.map(h); un = d[d.host.isna()]
    assert len(un) == 1 and un.episode_id.str.startswith("ep_240_").all(), "unexpected unmapped host"  # single-turn episode: no transitions, below the 5-turn filter
    d["host"] = d.host.fillna("unmapped_single_turn_episode")
    return d


def find_T(o):
    out = []
    def w(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "llm2_valence": [out.append(r) for r in v.get("S6a", [])]
                else: w(v)
    w(o); assert out; return out


def spl(v, kind):
    kn = [-.75, -.25, 0, .25, .75] if kind == "v" else [.2, .4, .5, .6, .8]; lb, ub = (-1, 1) if kind == "v" else (0, 1)
    return np.asarray(dmatrix("bs(v, knots=kn, degree=3, lower_bound=lb, upper_bound=ub) - 1", {"v": np.clip(v, lb, ub), "kn": kn, "lb": lb, "ub": ub}))


def qbins(v, q=20):
    c = pd.qcut(v, q, duplicates="drop").codes if hasattr(pd.qcut(v, q, duplicates="drop"), "codes") else pd.qcut(v, q, duplicates="drop").cat.codes.values
    return np.eye(c.max() + 1)[c][:, 1:]


class Book:
    def __init__(s, sc): s.sc, s.rows, s.loho = sc, [], []
    def fit(s, test, spec, d, y, x, Z=(), fe=True, binary=False, ci=True, loho=False, note=""):
        y = d[y].values if isinstance(y, str) else y; Z = [np.asarray(z, float).reshape(len(d), -1) for z in Z]
        Z = np.column_stack(Z) if Z else np.zeros((len(d), 0)); cl = d.host.values; f = pd.factorize(cl)[0] if fe else None
        base = dict(scorer=s.sc, test=test, spec=spec, host_fe=fe, scale="risk difference" if binary else "coefficient", episodes=d.episode_id.nunique(), note=note)
        try:
            m = LinCluster(y, x, Z, cl, f); r = m.result(ci)
            if binary:
                r.update(logit_or(y, x, Z, cl, f, r["df_satt"])); r["event_n"] = int(np.sum(y)); r["event_rate"] = float(np.mean(y))
        except NotEstimable as e:
            r = dict(status=f"not estimable: {e}")
        except np.linalg.LinAlgError as e:
            r["status"] = f"logit failed: {e}"
        s.rows.append({**base, "status": "ok", **r}); print(test, spec, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ("est", "ci_lo", "ci_hi", "p_wild", "p_cr2", "OR", "hosts_identifying", "status")}, flush=True)
        if loho:
            for h in np.unique(cl)[m.share > 1e-4]:
                k = cl != h; ml = LinCluster(y[k], x[k], Z[k], cl[k], pd.factorize(cl[k])[0] if fe else None)
                s.loho.append(dict(scorer=s.sc, test=test, spec=spec, left_out=h, est=ml.beta[0] / ml.scale, p_wild=ml.p_boot()))


def cboot(d, col, keys, B=2000, seed=1):
    """rate/mean with host-cluster percentile bootstrap CI"""
    rng = np.random.default_rng(seed); out = []
    for k, g in d.groupby(keys):
        a = g.groupby("host")[col].agg(["sum", "size"]).values; ix = rng.integers(0, len(a), (B, len(a))); b = a[ix, 0].sum(1) / a[ix, 1].sum(1)
        out.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)), n=len(g), events=float(g[col].sum()), mean=g[col].mean(), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), hosts=len(a), episodes=g.episode_id.nunique()))
    return pd.DataFrame(out)


def main(sc):
    D = f"{O}/{sc}"; os.makedirs(D, exist_ok=True); B = Book(sc); d = load(sc); sdv, sda = d.valence.std(), d.arousal.std(); info = dict(scorer=sc, turns=len(d), sd_valence=sdv, sd_arousal=sda)
    tr = E.transitions(d); info.update(pairs_all=len(tr), pairs_cross=int((tr.kind == "cross").sum()), pairs_same=int((tr.kind == "same").sum()), pairs_cross_strict=int(tr.strict.sum()))
    tr["pm"], tr["rm"], tr["hostrole"] = (tr.prev_gender == "male").astype(float), (tr.gender == "male").astype(float), (tr.role == "HOST").astype(float)
    known = tr.gender.isin(["male", "female"]) & tr.prev_gender.isin(["male", "female"]); info["pairs_unknown_gender"] = int((~known).sum())
    tr = tr[known & (tr.dyad != "MALE->UNKNOWN")].copy(); X = tr[tr.kind == "cross"].copy()
    old = pd.read_csv({"retained": f"{S}/llm_model2", "llm_first": f"{S}/llm_model", "gold_tuned": S, "zero_shot": f"{S}/robustness_zeroshot"}.get(sc, f"{S}/llm_model2") + "/adjacent_pairs.csv", usecols=KEY + ["v_cur", "v_prev", "neg_step", "esc_step"], low_memory=False)
    for y, c, s_ in (("drop", "dv", -1), ("esc", "da", 1)):
        X[y] = (s_ * X[c] >= .5 * (sdv if y == "drop" else sda)).astype(int); tr[y] = (s_ * tr[c] >= .5 * (sdv if y == "drop" else sda)).astype(int)
    if sc != "retained_temp":
        m = X.merge(old, on=KEY, validate="one_to_one"); info["matches_original_pairs"] = bool(len(m) == len(X) and np.allclose(m.valence, m.v_cur, atol=1e-6) and (m["drop"] == m.neg_step).all() and (m.esc == m.esc_step).all())
    # ---------------- guest tone (episode level)
    ep = d[d.role == "GUEST"].groupby(["episode_id", "host", "dyad"]).agg(valence=("valence", "mean"), n=("valence", "size")).reset_index()
    hn = d[d.role == "HOST"].groupby("episode_id").size(); ep = ep[(ep.n >= 5) & (ep.dyad != "MALE->UNKNOWN")].copy()
    tone = pd.read_csv({"retained": f"{S}/llm_model2", "llm_first": f"{S}/llm_model", "gold_tuned": S, "zero_shot": f"{S}/robustness_zeroshot"}.get(sc, f"{S}/llm_model2") + "/episode_role_tone.csv"); keep = set(tone[(tone.role == "GUEST") & (tone.dyad != "MALE->UNKNOWN")].episode_id)
    info["guest_tone_same_episodes_as_original"] = bool(set(ep.episode_id) == keep)
    ep["gf"] = ep.dyad.str.endswith("FEMALE").astype(float); ep["hf"] = ep.dyad.str.startswith("FEMALE").astype(float)
    B.fit("guest_tone_guest_female", "no host FE, host gender", ep, "valence", ep.gf.values, [ep.hf], fe=False)
    B.fit("guest_tone_guest_female", "host FE (primary)", ep, "valence", ep.gf.values, loho=True)
    B.fit("guest_tone_guest_female", "host FE, hosts with >=10 episodes", ep[ep.groupby("host").episode_id.transform("size") >= 10], "valence", ep[ep.groupby("host").episode_id.transform("size") >= 10].gf.values)
    B.fit("guest_tone_host_female", "between hosts (primary)", ep, "valence", ep.hf.values, [ep.gf], fe=False, loho=True)
    nm = ep[ep.groupby("host").episode_id.transform("size") >= 2]; B.fit("guest_tone_host_female", "named multi-episode hosts", nm, "valence", nm.hf.values, [nm.gf], fe=False)
    r = []
    for h, g in ep.groupby("host"):
        a, b = g[g.gf == 1].valence, g[g.gf == 0].valence
        r.append(dict(host=h, host_female=int(g.hf.iloc[0]), n_episodes=len(g), n_female=len(a), n_male=len(b), mean_female=a.mean(), mean_male=b.mean(), diff=a.mean() - b.mean(), se=np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) if min(len(a), len(b)) > 1 else np.nan))
    r = pd.DataFrame(r); r[r["diff"].notna()].to_csv(f"{D}/guest_tone_by_host.csv", index=False)
    w = r[r["diff"].notna()]; sg = np.array(list(itertools.product([-1, 1], repeat=len(w)))); t0 = abs(w["diff"].mean()); info["guest_tone_host_means_exact_signflip_p"] = float((np.abs((sg * w["diff"].values).mean(1)) >= t0 - 1e-12).mean()); info["guest_tone_unweighted_host_mean_diff"] = float(w["diff"].mean()); info["guest_tone_hosts_positive"] = f"{int((w['diff'] > 0).sum())}/{len(w)}"
    # ---------------- mirroring
    for tone_, cur, prv in (("valence", "valence", "prev_valence"), ("arousal", "arousal", "prev_arousal")):
        pre = "mirror" if tone_ == "valence" else "arousal_mirror"
        for role in ("GUEST", "HOST"):
            g = X[X.role == role].copy(); v = g[prv].values; rm, pm = g.rm.values, g.pm.values; c = rm - rm.mean()
            B.fit(f"{pre}_slope_{role.lower()}", "host FE", g, cur, v, loho=tone_ == "valence")
            efe = pd.factorize(g.episode_id)[0]; from inference import demean
            q = demean(np.column_stack([g[cur].values, v]), efe); B.fit(f"{pre}_slope_{role.lower()}", "episode FE", g, q[:, 0], q[:, 1])
            if role == "GUEST":
                nm_ = f"{pre}{'_guest' if tone_ == 'valence' else ''}_by_host_gender"
                B.fit(nm_, "original terms, no host FE", g, cur, v * pm, [v, pm, rm, v * rm], fe=False)
                B.fit(nm_, "host FE (primary)", g, cur, v * pm, [v, pm, rm, v * rm], loho=tone_ == "valence")
                ig = demean(np.column_stack([g[cur].values, v * pm, v, rm, v * rm]), efe); B.fit(nm_, "episode FE", g, ig[:, 0], ig[:, 1], [ig[:, 2:]])
                st = g[g.strict]; B.fit(nm_, "host FE, strictly adjacent turns", st, cur, st[prv].values * st.pm.values, [st[prv], st.pm, st.rm, st[prv] * st.rm])
                B.fit(f"{pre}_marginal_slope", "male host, guest responding", g, cur, v * pm, [v * (1 - pm), pm, rm, v * c]); B.fit(f"{pre}_marginal_slope", "female host, guest responding", g, cur, v * (1 - pm), [v * pm, pm, rm, v * c])
                B.fit(f"{pre}_marginal_slope", "female guest responding", g, cur, v * (1 - rm), [v * rm, rm, pm, v * (pm - pm.mean())]); B.fit(f"{pre}_marginal_slope", "male guest responding", g, cur, v * rm, [v * (1 - rm), rm, pm, v * (pm - pm.mean())])
            else:
                B.fit(f"{pre}_host_by_guest_gender", "host FE", g, cur, v * pm, [v, pm, rm, v * rm], loho=tone_ == "valence"); B.fit(f"{pre}_marginal_slope", "male guest, host responding", g, cur, v * pm, [v * (1 - pm), pm, rm, v * (rm - rm.mean())]); B.fit(f"{pre}_marginal_slope", "female guest, host responding", g, cur, v * (1 - pm), [v * pm, pm, rm, v * (rm - rm.mean())])
        hs = []
        for (h, dy), g in X.groupby(["host", "dyad"]):
            for role, k in g.groupby("role"):
                if len(k) >= 30: hs.append(dict(host=h, dyad=dy, role=role, n=len(k), slope=np.polyfit(k[prv], k[cur], 1)[0], rho=k[[prv, cur]].corr(method="spearman").iloc[0, 1]))
        pd.DataFrame(hs).to_csv(f"{D}/{tone_}_slopes_by_host_dyad.csv", index=False)
        hg = X[X.role == "GUEST"].groupby("host").apply(lambda k: pd.Series(dict(n=len(k), episodes=k.episode_id.nunique(), female=int((k.prev_gender == "female").iloc[0]), slope=np.polyfit(k[prv], k[cur], 1)[0]))).reset_index(); hg.to_csv(f"{D}/{tone_}_guest_slope_by_host.csv", index=False)
        z = hg[hg.episodes >= 2]; f = z.female.values == 1; obs = z.slope.values[f].mean() - z.slope.values[~f].mean(); pr = [z.slope.values[list(c_)].mean() - np.delete(z.slope.values, list(c_)).mean() for c_ in itertools.combinations(range(len(z)), f.sum())]
        info[f"{tone_}_mirror_host_level_perm"] = dict(female_minus_male=float(obs), p_exact=float(np.mean(np.abs(pr) >= abs(obs) - 1e-12)), female_hosts=int(f.sum()), male_hosts=int((~f).sum()))
        dy = X.groupby(["dyad", "role"]).apply(lambda k: pd.Series(dict(n=len(k), slope=np.polyfit(k[prv], k[cur], 1)[0], rho=k[[prv, cur]].corr(method="spearman").iloc[0, 1]))).reset_index(); dy.to_csv(f"{D}/{tone_}_slopes_by_dyad.csv", index=False)
        bins = np.linspace(-1, 1, 11) if tone_ == "valence" else np.linspace(0, 1, 11); X["bin"] = pd.cut(X[prv], bins, include_lowest=True).astype(str); X["x"] = X[prv]
        bm = cboot(X, cur, ["role", "prev_gender", "bin"]); bm = bm.merge(X.groupby(["role", "prev_gender", "bin"]).x.mean().reset_index(), on=["role", "prev_gender", "bin"]); bm.to_csv(f"{D}/{tone_}_mirroring_binned.csv", index=False)
    # ---------------- valence drops
    if sc != "retained_temp": drops(B, X, d, sdv, D, sc)
    # ---------------- recovery
    if sc != "retained_temp": recov(B, tr, d, D, info)
    # ---------------- escalation
    if sc not in ("retained_temp", "zero_shot"): escal(B, tr, X, d, sda, D, info)
    R = pd.DataFrame(B.rows); R.to_csv(f"{D}/estimates.csv", index=False); pd.DataFrame(B.loho).to_csv(f"{D}/leave_one_host_out.csv", index=False); json.dump(info, open(f"{D}/info.json", "w"), indent=1, default=str); print(json.dumps(info, indent=1, default=str))


def drops(B, X, d, sdv, D, sc):
    v = X.prev_valence.values; sp, qb = spl(v, "v"), qbins(X.prev_valence); hr = X.hostrole.values; base = {"prev_male": X.pm.values, "resp_male": X.rm.values, "role_host": hr}
    for t, x in base.items():
        o = [z for k, z in base.items() if k != t]; n = f"valence_drop_{t}"
        B.fit(n, "original (no FE, unadjusted)", X, "drop", x, o, fe=False, binary=True); B.fit(n, "host FE, unadjusted", X, "drop", x, o, binary=True); B.fit(n, "host FE + linear v_prev", X, "drop", x, o + [v], binary=True)
        B.fit(n, "host FE + spline v_prev (primary)", X, "drop", x, o + [sp], binary=True, loho=True); B.fit(n, "host FE + 20 v_prev bins", X, "drop", x, o + [qb], binary=True)
        B.fit(n, "host FE + role-specific spline", X, "drop", x, o + [sp, sp * hr[:, None]], binary=True)
        k = v >= -1 + .5 * sdv; B.fit(n, "host FE + spline, at-risk turns only", X[k], "drop", x[k], [z[k] for z in o] + [sp[k]], binary=True)
        st = X.strict.values; B.fit(n, "host FE + spline, strictly adjacent", X[st], "drop", x[st], [z[st] for z in o] + [sp[st]], binary=True)
        for lab, th in (("0.25 SD", .25 * sdv), ("0.75 SD", .75 * sdv), ("1 SD", sdv), ("absolute 0.25", .25)): B.fit(n, f"host FE + spline, threshold {lab}", X, (X.dv <= -th).astype(int).values, x, o + [sp], binary=True, note=f"threshold {th:.3f}")
        B.fit(n, "continuous change, host FE, unadjusted", X, "dv", x, o); B.fit(n, "continuous change, host FE + spline v_prev", X, "dv", x, o + [sp])
    for role, t, x in (("HOST", "guest_male", "pm"), ("GUEST", "guest_male", "rm")):
        g = X[X.role == role]; s_ = spl(g.prev_valence.values, "v"); B.fit(f"drop_{role.lower()}_responding_{t}", "host FE + spline", g, "drop", g[x].values, [s_], binary=True)
        B.fit(f"drop_{role.lower()}_responding_{t}", "host FE, unadjusted", g, "drop", g[x].values, binary=True)
    g = X[X.role == "GUEST"]; B.fit("drop_guest_responding_host_male", "between hosts + spline", g, "drop", g.pm.values, [g.rm, spl(g.prev_valence.values, "v")], fe=False, binary=True)
    edges = [-1.0001, -.5, -.1, .1, .5, 1.0001]; X["vr"] = pd.cut(X.prev_valence, edges, labels=["-1 to -.5", "-.5 to -.1", "-.1 to .1", ".1 to .5", ".5 to 1"]).astype(str); X["prevg"] = X.prev_gender
    cboot(X, "drop", ["vr", "prevg"]).to_csv(f"{D}/drop_rate_by_prev_valence_range.csv", index=False); cboot(X, "drop", ["role"]).to_csv(f"{D}/drop_rate_by_role.csv", index=False); cboot(X, "drop", ["dyad", "role"]).to_csv(f"{D}/drop_rate_by_dyad_role.csv", index=False); cboot(X, "drop", ["prevg"]).to_csv(f"{D}/drop_rate_by_prev_gender.csv", index=False)
    for vr, g in X.groupby("vr"): B.fit("valence_drop_prev_male_within_range", f"v_prev {vr}", g, "drop", g.pm.values, [g.rm, g.hostrole], binary=True)


def recov(B, tr, d, D, info):
    rows = []
    for rule in ("label", "thr"):
        e0 = E.recovery_events(tr, rule=rule); e0["hr"] = e0.hostrole
        sets = {"original (all)": e0, "cross-speaker": e0[e0.kind == "cross"], "same-speaker": e0[e0.kind == "same"], "cross-speaker, strictly adjacent": e0[e0.strict]}
        info[f"recovery_{rule}"] = {k: dict(n=len(v), immediate=float(v.immediate.mean())) for k, v in sets.items()}
        for k, e in sets.items():
            for c_, q in (("role", ["role"]), ("gender", ["role", "gender"]), ("dyad", ["dyad", "role"])): rows.append(cboot(e, "immediate", q).assign(rule=rule, set=k, by=c_))
            b = {"role_host": e.hr.values, "resp_male": e.rm.values, "neg_male": e.pm.values}; s_ = spl(e.prev_valence.values, "v")
            for t, x in b.items():
                o = [z for n, z in b.items() if n != t]; n = {"role_host": "recovery_host"}.get(t, f"recovery_{t}"); tag = f"{k}{', threshold-only negative' if rule == 'thr' else ''}"
                if rule == "thr" and k != "cross-speaker": continue
                if k == "original (all)": B.fit(n, f"{tag}, no FE", e, "immediate", x, o, fe=False, binary=True)
                prim = k == "cross-speaker" and rule == "label"
                B.fit(n, f"{tag}, host FE" + (" (primary)" if prim else ""), e, "immediate", x, o, binary=True, loho=prim and t != "neg_male")
                if k == "cross-speaker": B.fit(n, f"{tag}, host FE + spline of negative valence", e, "immediate", x, o + [s_], binary=True)
    x = tr[tr.kind == "cross"].copy(); x["pneg"] = ((x.prev_valence_label == "negative") & (x.prev_valence <= -.25)).astype(float); x["nonneg"] = (~((x.valence_label == "negative") & (x.valence <= -.25))).astype(int)
    B.fit("recovery_excess_host", "P(next non-negative): role x previous-negative interaction, host FE", x, "nonneg", (x.pneg * x.hostrole).values, [x.pneg, x.hostrole, x.pm, x.rm], binary=True, note="is the host advantage larger after negative turns than in general?")
    x["prevneg"] = x.pneg.astype(int); cboot(x, "nonneg", ["role", "prevneg"]).to_csv(f"{D}/nonnegative_rate_by_role_and_context.csv", index=False)
    pd.concat(rows).to_csv(f"{D}/recovery_rates.csv", index=False)
    f = E.first_recoverer(d[d.dyad != "MALE->UNKNOWN"]); f["next_kind"] = np.where(f.neg_role == f.next_role, "same", "cross"); f.groupby(["neg_role", "dyad", "recoverer"]).size().rename("n").reset_index().to_csv(f"{D}/first_recoverer_counts.csv", index=False)


def escal(B, tr, X, d, sda, D, info):
    v = X.prev_arousal.values; sp = spl(v, "a"); base = {"role_host": X.hostrole.values, "prev_male": X.pm.values, "resp_male": X.rm.values}
    for t, x in base.items():
        o = [z for k, z in base.items() if k != t]; n = f"esc_{t}"
        B.fit(n, "original (no FE, unadjusted)", X, "esc", x, o, fe=False, binary=True); B.fit(n, "host FE, unadjusted", X, "esc", x, o, binary=True); B.fit(n, "host FE + spline a_prev (primary)", X, "esc", x, o + [sp], binary=True); B.fit(n, "host FE + 20 a_prev bins", X, "esc", x, o + [qbins(X.prev_arousal)], binary=True)
        st = X.strict.values; B.fit(n, "host FE + spline, strictly adjacent", X[st], "esc", x[st], [z[st] for z in o] + [sp[st]], binary=True)
        for lab, th in (("1 SD", sda), ("absolute 0.10", .10)): B.fit(n, f"host FE + spline, threshold {lab}", X, (X.da >= th).astype(int).values, x, o + [sp], binary=True)
    s_ = tr[tr.kind == "same"]; B.fit("esc_role_host", "same-speaker transitions, host FE", s_, "esc", s_.hostrole.values, [s_.rm], binary=True)
    pd.concat([cboot(tr, "esc", ["kind", "role"]).assign(by="role"), cboot(tr, "esc", ["kind", "dyad", "role"]).assign(by="dyad_role"), cboot(tr, "esc", ["kind"]).assign(by="kind")]).to_csv(f"{D}/escalation_rates.csv", index=False)
    for col, sd, sg in (("arousal", sda, 1), ("valence", d.valence.std(), -1)):
        for co in (True, False):
            r = E.runs(d, col, sd, sg, co); ep = d.groupby(["episode_id", "dyad", "host"]).size().rename("turns").reset_index().merge(r.groupby("episode_id").size().rename("runs"), left_on="episode_id", right_index=True, how="left").fillna({"runs": 0})
            ep = ep[(ep.turns >= 30) & (ep.dyad != "MALE->UNKNOWN")].copy(); ep["rate"] = 100 * ep.runs / ep.turns; tag = "cross-speaker" if co else "original (all)"
            info[f"runs_{col}_{tag}"] = int(len(r)); cboot(ep, "rate", ["dyad"]).to_csv(f"{D}/runs_{col}_{'cross' if co else 'original'}_by_dyad.csv", index=False); gf = ep.dyad.str.endswith("FEMALE").astype(float).values
            B.fit(f"runs_{col}_guest_female", f"{tag}, host FE", ep, "rate", gf); B.fit(f"runs_{col}_host_female", f"{tag}, between hosts", ep, "rate", ep.dyad.str.startswith("FEMALE").astype(float).values, [gf], fe=False)


def combine():
    sc = ["retained", "llm_first", "gold_tuned", "zero_shot"]; A = pd.concat([pd.read_csv(f"{O}/{s}/estimates.csv", low_memory=False) for s in sc + ["retained_temp"]]); bad = (A.test == "valence_drop_role_host") & (A.spec == "host FE + role-specific spline"); A.loc[bad, "status"] = "not interpretable: role coefficient is evaluated at the spline origin"; A.loc[bad, ["est", "ci_lo", "ci_hi", "p_wild", "p_cr2", "OR", "OR_lo", "OR_hi", "p_score_boot"]] = np.nan
    A.to_csv(f"{O}/all_estimates.csv", index=False)
    L = pd.concat([pd.read_csv(f"{O}/{s}/leave_one_host_out.csv") for s in sc]); L.to_csv(f"{O}/all_leave_one_host_out.csv", index=False)
    fam = {"primary_valence": [("guest_tone_guest_female", "host FE (primary)"), ("guest_tone_host_female", "between hosts (primary)"), ("mirror_guest_by_host_gender", "host FE (primary)"), ("valence_drop_prev_male", "host FE + spline v_prev (primary)"), ("recovery_host", "cross-speaker, host FE (primary)"), ("recovery_resp_male", "cross-speaker, host FE (primary)")],
           "secondary_valence": [("mirror_slope_guest", "host FE"), ("mirror_slope_host", "host FE"), ("mirror_host_by_guest_gender", "host FE"), ("valence_drop_role_host", "host FE + spline v_prev (primary)"), ("valence_drop_resp_male", "host FE + spline v_prev (primary)")],
           "exploratory_arousal": [("esc_role_host", "host FE + spline a_prev (primary)"), ("esc_prev_male", "host FE + spline a_prev (primary)"), ("esc_resp_male", "host FE + spline a_prev (primary)"), ("runs_arousal_guest_female", "cross-speaker, host FE"), ("arousal_mirror_by_host_gender", "host FE (primary)")]}
    out = []
    for f, ts in fam.items():
        for s in sc if f != "exploratory_arousal" else ["retained", "llm_first", "gold_tuned"]:
            g = pd.concat([A[(A.scorer == s) & (A.test == t) & (A.spec == q)] for t, q in ts]); assert len(g) == len(ts) and (g.status == "ok").all(), (f, s, len(g)); out.append(g.assign(family=f, p_holm=holm(g.p_wild.values), p_holm_cr2=holm(g.p_cr2.values)))
    F = pd.concat(out); k = F.family == "primary_valence"; F.loc[k, "p_holm_24"] = holm(F[k].p_wild.values); F.to_csv(f"{O}/families.csv", index=False)
    C = []
    for f in ("primary_valence", "secondary_valence"):
        for t in F[F.family == f].test.unique():
            g = F[(F.family == f) & (F.test == t)].set_index("scorer"); lo = L[(L.test == t) & (L.scorer == "retained")].est; same = len(set(np.sign(g.est))) == 1; assert len(lo) > 0, f"no leave-one-host-out fits for {t}"; ls = bool((np.sign(lo) == np.sign(g.est["retained"])).all())
            sup = g.p_holm["retained"] < .05 and same and (g.p_wild < .05).sum() >= 3 and ls; ten = g.p_wild["retained"] < .05 and same
            C.append(dict(family=f, test=t, retained_est=g.est["retained"], p_wild=g.p_wild["retained"], p_holm=g.p_holm["retained"], same_sign=same, n_scorers_p05=int((g.p_wild < .05).sum()), loho_n=len(lo), loho_min=lo.min() if len(lo) else np.nan, loho_max=lo.max() if len(lo) else np.nan, loho_sign_stable=ls, classification="supported" if sup else "tentative" if ten else "scorer_dependent" if not same else "unsupported"))
    pd.DataFrame(C).to_csv(f"{O}/classification.csv", index=False); pd.set_option("display.width", 300, "display.max_columns", 40, "display.max_rows", 300)
    print(F[["family", "scorer", "test", "est", "ci_lo", "ci_hi", "p_wild", "p_holm", "p_holm_24", "p_cr2", "OR", "hosts_identifying", "g_eff"]].round(4).to_string()); print(pd.DataFrame(C).round(4).to_string())


if __name__ == "__main__":
    warnings.filterwarnings("ignore"); combine() if sys.argv[1] == "combine" else main(sys.argv[1])
