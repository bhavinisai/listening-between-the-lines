#!/usr/bin/env python3
"""Corrected figures (300 dpi PNG) from results/sentiment/rev2026_12 and saved evaluation outputs. Historical figures are never touched.
Every plotted frame is written to figures/data/<figure>.csv so that plots and numbers can be compared."""
import os, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
O = "results/sentiment/rev2026_12"; F = f"{O}/figures"; os.makedirs(f"{F}/data", exist_ok=True); V = "results/sentiment/v3"
BLUE, ORANGE, GREEN, PURPLE, GRAY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8a63d2", "#8c8b86", "#0b0b0b"
SC = {"retained": "Deployed scorer", "llm_first": "First LLM-trained", "gold_tuned": "Human-tuned", "zero_shot": "Zero-shot"}; SCOL = dict(zip(SC, (BLUE, GREEN, PURPLE, ORANGE)))
AS = {"retained": "Deployed (previous turn in input)", "llm_first": "First LLM-trained (no context)", "gold_tuned": "Emotion proxy (no context)"}
DY = {"MALE->MALE": "M→M", "MALE->FEMALE": "M→F", "FEMALE->MALE": "F→M", "FEMALE->FEMALE": "F→F"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e", "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight", "figure.facecolor": "white"})
A = pd.read_csv(f"{O}/all_estimates.csv", low_memory=False); FM = pd.read_csv(f"{O}/families.csv", low_memory=False)
def save(fig, n, d): d.to_csv(f"{F}/data/{n}.csv", index=False); fig.savefig(f"{F}/{n}.png", dpi=300); plt.close(fig); print("wrote", n)
def legend(fig, ax, ncol, y=-.01):
    h, l = ax.get_legend_handles_labels(); u = dict(zip(l, h)); fig.legend(u.values(), u.keys(), loc="upper center", bbox_to_anchor=(.5, y), ncol=ncol)
def get(t, s, sc=SC): return A[(A.test == t) & (A.spec == s) & A.scorer.isin(list(sc))].set_index("scorer").loc[list(sc)].reset_index()
def eb(ax, x, lo, hi, y, **k): x, lo, hi = map(lambda v: np.asarray(v, float), (x, lo, hi)); ax.errorbar(x, y, xerr=[x - lo, hi - x], fmt=k.pop("fmt", "o"), capsize=2.5, ms=5, lw=1.2, **k)
def yt(ax, l): ax.set_yticks(range(len(l))); ax.set_yticklabels(l); ax.set_ylim(len(l) - .5, -.5); ax.grid(axis="y", visible=False)

# r01 guest-gender valence: scorers, leave-one-host-out, host-specific
L = pd.read_csv(f"{O}/all_leave_one_host_out.csv"); H = pd.read_csv(f"{O}/retained/guest_tone_by_host.csv"); g = get("guest_tone_guest_female", "host FE (primary)")
fig, ax = plt.subplots(1, 3, figsize=(12, 3.3)); eb(ax[0], g.est, g.ci_lo, g.ci_hi, np.arange(4), color=BLUE); yt(ax[0], list(SC.values())); ax[0].set_title("Within-host estimate by scorer", loc="left")
l = L[(L.test == "guest_tone_guest_female") & (L.scorer == "retained")].sort_values("est"); ax[1].plot(l.est, range(len(l)), "o", color=BLUE); yt(ax[1], "Without " + l.left_out); ax[1].set_title("Leave one host out (deployed scorer)", loc="left")
h = H.sort_values("diff"); from scipy import stats as st_; raw = pd.read_csv("results/sentiment/llm_model2/episode_role_tone.csv"); raw = raw[raw.role == "GUEST"]; raw["host"] = raw.episode_id.map(pd.read_csv("results/question_type_v2/pool_host_questions.csv", usecols=["episode_id", "host_id"], low_memory=False).drop_duplicates("episode_id").set_index("episode_id").host_id)
def welch(hn):
    k = raw[raw.host == hn]; a, b = k[k.dyad.str.endswith("FEMALE")].valence, k[~k.dyad.str.endswith("FEMALE")].valence
    if min(len(a), len(b)) < 2: return 0.0
    c_ = st_.ttest_ind(a, b, equal_var=False).confidence_interval(); return (c_.high - c_.low) / 2
h = h.assign(ci_half=[welch(x) for x in h.host]); ax[2].errorbar(h["diff"], range(len(h)), xerr=h.ci_half, fmt="o", color=BLUE, capsize=2.5, ms=5); yt(ax[2], [f"{a} ({f}F, {m}M)" for a, f, m in zip(h.host, h.n_female, h.n_male)]); ax[2].set_title("Host-specific difference (deployed scorer)", loc="left")
for a in ax: a.axvline(0, color=INK, lw=.8); a.set_xlabel("Valence, female − male guest")
fig.suptitle("Guest gender and model-estimated guest valence within hosts (95% CI)", fontweight="bold", fontsize=10.5); fig.tight_layout(); save(fig, "r01_guest_gender_valence", pd.concat([g[["scorer", "est", "ci_lo", "ci_hi", "p_wild"]].assign(panel="scorer"), l.assign(panel="loho"), h.assign(panel="host")]))

# r02 primary family forest (replaces fig_host_sensitivity)
P = [("guest_tone_guest_female", "Guest valence:\nfemale − male guest", "Valence difference"), ("guest_tone_host_female", "Guest valence:\nfemale − male host", "Valence difference"), ("mirror_guest_by_host_gender", "Guest mirroring slope:\nmale − female host", "Slope difference"), ("valence_drop_prev_male", "Valence drop: male − female\nprevious speaker, adjusted", "Risk difference"), ("recovery_host", "Cross-speaker recovery:\nhost − guest responder", "Risk difference"), ("recovery_resp_male", "Cross-speaker recovery:\nmale − female responder", "Risk difference")]
q = FM[FM.family == "primary_valence"]; fig, ax = plt.subplots(2, 3, figsize=(11, 5), sharey=True)
for a, (t, ti, xl) in zip(ax.ravel(), P):
    d = q[q.test == t].set_index("scorer").loc[list(SC)]; eb(a, d.est, d.ci_lo, d.ci_hi, np.arange(4), color=BLUE); a.axvline(0, color=INK, lw=.8); yt(a, list(SC.values())); a.set_title(ti, loc="left"); a.set_xlabel(xl)
fig.suptitle("Primary valence analyses across sentiment scorers (95% wild cluster bootstrap CI)", fontweight="bold", fontsize=10.5); fig.tight_layout(); save(fig, "r02_primary_family_forest", q[["scorer", "test", "est", "ci_lo", "ci_hi", "p_wild", "p_holm"]])

# r03 mirroring slopes by host gender
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.2), sharex=True); dd = []
for a, (ti, k) in zip(ax, (("Guest responding", (("male host, guest responding", "Male host", BLUE), ("female host, guest responding", "Female host", ORANGE))), ("Host responding", (("male guest, host responding", "Male guest", BLUE), ("female guest, host responding", "Female guest", ORANGE))))):
    for i, (s, lab, c) in enumerate(k): d = get("mirror_marginal_slope", s); dd.append(d); eb(a, d.est, d.ci_lo, d.ci_hi, np.arange(4) + (i - .5) * .25, color=c, label=lab)
    yt(a, list(SC.values())); a.axvline(0, color=INK, lw=.8); a.set_title(ti, loc="left"); a.set_xlabel("Slope of response valence on previous-turn valence"); a.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
fig.suptitle("Valence mirroring slopes with host fixed effects (cross-speaker turns, 95% CI)", fontweight="bold", fontsize=10.5); fig.tight_layout(); save(fig, "r03_mirroring_slopes", pd.concat(dd)[["scorer", "spec", "est", "ci_lo", "ci_hi", "n"]])

# r04 binned mirroring, host-cluster CIs
b = pd.read_csv(f"{O}/retained/valence_mirroring_binned.csv"); b = b[(b.n >= 30) & (b.hosts >= 3)].sort_values("x"); fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True)
for a, r in zip(ax, ("GUEST", "HOST")):
    for s, c in (("male", BLUE), ("female", ORANGE)):
        d = b[(b.role == r) & (b.prev_gender == s)]; a.errorbar(d.x, d["mean"], yerr=[d["mean"] - d.lo, d.hi - d["mean"]], fmt="o-", color=c, ms=4, lw=1.2, capsize=2, label=f"{s.capitalize()} previous speaker")
    a.set_title(f"{r.capitalize()} responding", loc="left"); a.set_xlabel("Previous-turn valence")
ax[0].set_ylabel("Mean response valence"); legend(fig, ax[0], 2); fig.suptitle("Response valence by previous-turn valence, deployed scorer (95% host-cluster CI)", fontweight="bold", fontsize=10.5); fig.tight_layout(); save(fig, "r04_mirroring_binned", b)

# r05 valence-drop specifications
S5 = [("original (no FE, unadjusted)", "Unadjusted"), ("host FE, unadjusted", "Host fixed effects"), ("host FE + linear v_prev", "+ previous valence (linear)"), ("host FE + spline v_prev (primary)", "+ previous valence (spline)"), ("host FE + 20 v_prev bins", "+ previous valence (20 bins)"), ("host FE + spline, at-risk turns only", "Spline, at-risk turns only"), ("host FE + spline, strictly adjacent", "Spline, strictly adjacent turns"), ("host FE + spline, threshold 1 SD", "Spline, threshold 1 SD")]
fig, ax = plt.subplots(1, 4, figsize=(12.5, 3.6), sharey=True, sharex=True); dd = []
for a, s in zip(ax, SC):
    d = A[(A.test == "valence_drop_prev_male") & (A.scorer == s)].set_index("spec").loc[[x for x, _ in S5]]; dd.append(d.reset_index()); eb(a, 100 * d.est, 100 * d.ci_lo, 100 * d.ci_hi, np.arange(len(d)), color=SCOL[s]); a.axvline(0, color=INK, lw=.8); yt(a, [x for _, x in S5]); a.set_title(SC[s], loc="left"); a.set_xlabel("Risk difference (points)")
fig.suptitle("Valence drop after a male vs female previous speaker: effect of adjusting for previous-turn valence (95% CI)", fontweight="bold", fontsize=10.5); fig.tight_layout(); save(fig, "r05_valence_drop_specifications", pd.concat(dd)[["scorer", "spec", "OR", "OR_lo", "OR_hi", "est", "ci_lo", "ci_hi", "p_wild", "n", "event_n"]])

# r06 drop rate within previous-valence ranges
R = ["-1 to -.5", "-.5 to -.1", "-.1 to .1", ".1 to .5", ".5 to 1"]; fig, ax = plt.subplots(1, 4, figsize=(12.5, 3.2), sharey=True); dd = []
for a, s in zip(ax, SC):
    d = pd.read_csv(f"{O}/{s}/drop_rate_by_prev_valence_range.csv"); dd.append(d.assign(scorer=s))
    for i, (k, c) in enumerate((("male", BLUE), ("female", ORANGE))):
        e = d[d.prevg == k].set_index("vr").loc[R]; a.errorbar(np.arange(5) + (i - .5) * .2, 100 * e["mean"], yerr=100 * np.array([e["mean"] - e.lo, e.hi - e["mean"]]), fmt="o", color=c, ms=4.5, capsize=2.5, label=f"{k.capitalize()} previous speaker")
    a.set_xticks(range(5)); a.set_xticklabels(["−1 to\n−0.5", "−0.5 to\n−0.1", "−0.1 to\n0.1", "0.1 to\n0.5", "0.5\nto 1"], fontsize=7.5); a.set_title(SC[s], loc="left"); a.set_xlabel("Previous-turn valence")
ax[0].set_ylabel("Turns with a valence drop (%)"); ax[0].set_ylim(0, 85); legend(fig, ax[0], 2); fig.suptitle("Valence-drop rate within ranges of previous-turn valence (95% host-cluster CI)", fontweight="bold", fontsize=10.5); fig.tight_layout(); save(fig, "r06_valence_drop_by_previous_valence", pd.concat(dd))

# r07 recovery rates cross vs same speaker
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True); dd = []
for a, st in zip(ax, ("cross-speaker", "same-speaker")):
    for i, (ro, c) in enumerate((("HOST", GREEN), ("GUEST", "#eda100"))):
        d = pd.concat([(lambda r: r[(r.rule == "label") & (r.set == st) & (r.by == "role") & (r.role == ro)].assign(scorer=s))(pd.read_csv(f"{O}/{s}/recovery_rates.csv")) for s in SC]); dd.append(d); x = np.arange(4) + (i - .5) * .36
        a.bar(x, 100 * d["mean"], .34, color=c, yerr=100 * np.array([d["mean"] - d.lo, d.hi - d["mean"]]), error_kw=dict(lw=1, capsize=2), label=f"{ro.capitalize()} speaks next")
        for xx, n in zip(x, d.n): a.text(xx, 2, f"{int(n):,}", ha="center", fontsize=6.5, rotation=90, color="white" if ro == "HOST" else INK)
    a.set_xticks(range(4)); a.set_xticklabels([v.replace(" ", "\n", 1) for v in SC.values()]); a.set_title({"cross-speaker": "The other speaker responds", "same-speaker": "The same speaker continues"}[st], loc="left"); a.grid(axis="x", visible=False)
ax[0].set_ylabel("Negative turns lifted on the next turn (%)"); ax[0].set_ylim(0, 100); legend(fig, ax[0], 2); fig.suptitle("Recovery after a negative turn (event counts in bars, 95% host-cluster CI)", fontweight="bold", fontsize=10.5); fig.tight_layout(); save(fig, "r07_recovery_rates", pd.concat(dd))

# r08 recovery host OR
S8 = [("original (all), no FE", "All next turns, unadjusted"), ("cross-speaker, host FE (primary)", "Cross-speaker, host fixed effects"), ("cross-speaker, host FE + spline of negative valence", "+ valence of the negative turn"), ("cross-speaker, strictly adjacent, host FE", "Strictly adjacent turns"), ("cross-speaker, threshold-only negative, host FE", "Same negative rule for all scorers")]
fig, ax = plt.subplots(1, 4, figsize=(12.5, 2.9), sharey=True, sharex=True); dd = []
for a, s in zip(ax, SC):
    d = A[(A.test == "recovery_host") & (A.scorer == s)].set_index("spec").loc[[x for x, _ in S8]]; dd.append(d.reset_index()); eb(a, 100 * d.est, 100 * d.ci_lo, 100 * d.ci_hi, np.arange(len(d)), color=SCOL[s]); a.axvline(0, color=INK, lw=.8); yt(a, [x for _, x in S8]); a.set_title(SC[s], loc="left"); a.set_xlabel("Host − guest (points)")
fig.suptitle("Recovery after a negative turn, host vs guest responder (95% CI)", fontweight="bold", fontsize=10.5); fig.tight_layout(); save(fig, "r08_recovery_host_vs_guest", pd.concat(dd)[["scorer", "spec", "est", "ci_lo", "ci_hi", "OR", "OR_lo", "OR_hi", "p_wild", "n"]])

# r09 recovery by responder role x gender (corrected fig7a)
d = pd.read_csv(f"{O}/retained/recovery_rates.csv"); d = d[(d.rule == "label") & (d.set == "cross-speaker") & (d.by == "gender")]; fig, a = plt.subplots(figsize=(5.6, 3.5))
for i, (k, c) in enumerate((("male", BLUE), ("female", ORANGE))):
    e = d[d.gender == k].set_index("role").loc[["HOST", "GUEST"]]; a.bar(np.arange(2) + (i - .5) * .38, 100 * e["mean"], .36, color=c, yerr=100 * np.array([e["mean"] - e.lo, e.hi - e["mean"]]), error_kw=dict(lw=1, capsize=2), label=f"{k.capitalize()} responder")
    for x, n in zip(np.arange(2) + (i - .5) * .38, e.n): a.text(x, 2, f"n={int(n):,}", ha="center", fontsize=7.5, color="white")
a.set_xticks([0, 1]); a.set_xticklabels(["Host responds to\nnegative guest turn", "Guest responds to\nnegative host turn"]); a.set_ylabel("Negative turns lifted (%)"); a.set_ylim(0, 100); a.grid(axis="x", visible=False); a.set_title("Cross-speaker recovery, deployed scorer (95% CI)", loc="left"); a.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2); save(fig, "r09_recovery_by_role_gender", d)

# r10 first recoverer relative to the negative speaker (corrected fig7b)
d = pd.read_csv(f"{O}/retained/first_recoverer_counts.csv"); d["share"] = 100 * d.n / d.groupby(["neg_role", "dyad"]).n.transform("sum"); fig, ax = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
for a, r in zip(ax, ("GUEST", "HOST")):
    bt = np.zeros(4)
    for k, c, lab in (("other", BLUE, "Other speaker"), ("same", "#eda100", "Same speaker"), ("none", "#d9d8d3", "No non-negative turn within 3")):
        v = d[(d.neg_role == r) & (d.recoverer == k)].set_index("dyad").reindex(DY).share.fillna(0).values; a.bar(range(4), v, .62, bottom=bt, color=c, label=lab)
        for x, (y0, y) in enumerate(zip(bt, v)):
            if y > 6: a.text(x, y0 + y / 2, f"{y:.0f}", ha="center", va="center", fontsize=8, color="white" if k == "other" else INK)
        bt += v
    n = d[d.neg_role == r].groupby("dyad").n.sum().reindex(DY); a.set_xticks(range(4)); a.set_xticklabels([f"{l}\n({int(x):,})" for l, x in zip(DY.values(), n)]); a.set_title(f"Negative {r.lower()} turn", loc="left"); a.set_xlabel("Host → guest gender (negative turns)"); a.grid(axis="x", visible=False)
ax[0].set_ylabel("Negative turns (%)"); legend(fig, ax[0], 3); fig.suptitle("Who speaks the first non-negative turn, deployed scorer", fontweight="bold", fontsize=10.5); fig.tight_layout(); save(fig, "r10_first_recoverer", d)

# r11 escalation cross-scorer OR + rates
fig, ax = plt.subplots(1, 3, figsize=(12.5, 2.9), sharey=True); dd = []
S11 = [("host FE, unadjusted", "Host fixed effects", GRAY), ("host FE + spline a_prev (primary)", "+ previous arousal (spline)", BLUE)]
for a, (t, ti) in zip(ax, (("esc_role_host", "Host vs guest"), ("esc_prev_male", "Male vs female previous speaker"), ("esc_resp_male", "Male vs female responder"))):
    for i, (s, lab, c) in enumerate(S11): d = get(t, s, AS); dd.append(d); eb(a, 100 * d.est, 100 * d.ci_lo, 100 * d.ci_hi, np.arange(3) + (i - .5) * .25, color=c, label=lab)
    a.axvline(0, color=INK, lw=.8); yt(a, list(AS.values())); a.set_title(ti, loc="left"); a.set_xlabel("Risk difference (points)")
legend(fig, ax[0], 2); fig.suptitle("Cross-speaker arousal escalation, three arousal scorers (exploratory, 95% CI)", fontweight="bold", fontsize=10.5); fig.tight_layout(); save(fig, "r11_arousal_escalation_effects", pd.concat(dd)[["scorer", "test", "spec", "est", "ci_lo", "ci_hi", "OR", "OR_lo", "OR_hi", "p_wild"]])

# r12 escalation rates by dyad and transition type
fig, ax = plt.subplots(1, 3, figsize=(12, 3.2)); dd = []
for a, s in zip(ax, AS):
    d = pd.read_csv(f"{O}/{s}/escalation_rates.csv"); d = d[(d.by == "dyad_role") & (d.kind == "cross")]; dd.append(d.assign(scorer=s))
    for i, (r, c) in enumerate((("HOST", GREEN), ("GUEST", "#eda100"))): e = d[d.role == r].set_index("dyad").loc[list(DY)]; a.bar(np.arange(4) + (i - .5) * .38, 100 * e["mean"], .36, color=c, yerr=100 * np.array([e["mean"] - e.lo, e.hi - e["mean"]]), error_kw=dict(lw=1, capsize=2), label=f"{r.capitalize()} responding")
    a.set_xticks(range(4)); a.set_xticklabels(DY.values()); a.set_title(AS[s], loc="left", fontsize=8.5); a.set_xlabel("Host → guest gender"); a.grid(axis="x", visible=False); a.set_ylim(0, 40)
ax[0].set_ylabel("Arousal rise ≥ 0.5 SD (%)"); legend(fig, ax[0], 2); fig.suptitle("Cross-speaker arousal escalation rate (exploratory, 95% host-cluster CI)", fontweight="bold", fontsize=10.5); fig.tight_layout(); save(fig, "r12_arousal_escalation_rates", pd.concat(dd))

# r13 runs, cross-speaker vs all
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2)); dd = []
for a, (col, ti) in zip(ax, (("arousal", "Arousal-rise runs"), ("valence", "Valence-fall runs"))):
    for i, (k, c, lab) in enumerate((("original", GRAY, "All consecutive turns"), ("cross", BLUE, "Alternating speakers only"))): e = pd.read_csv(f"{O}/retained/runs_{col}_{k}_by_dyad.csv").set_index("dyad").loc[list(DY)]; dd.append(e.reset_index().assign(kind=k, measure=col)); a.bar(np.arange(4) + (i - .5) * .38, e["mean"], .36, color=c, yerr=np.array([e["mean"] - e.lo, e.hi - e["mean"]]), error_kw=dict(lw=1, capsize=2), label=lab)
    a.set_xticks(range(4)); a.set_xticklabels([f"{v}\n({int(n)})" for v, n in zip(DY.values(), e.n)]); a.set_xlabel("Host → guest gender (episodes)"); a.set_title(ti, loc="left"); a.grid(axis="x", visible=False)
ax[0].set_ylabel("Runs of ≥ 3 turns per 100 turns"); legend(fig, ax[0], 2); fig.suptitle("Escalation runs, deployed scorer (95% host-cluster CI)", fontweight="bold", fontsize=10.5); fig.tight_layout(); save(fig, "r13_escalation_runs", pd.concat(dd))

# r14 arousal mirroring and shared input
d = pd.read_csv(f"{O}/arousal_context_check.csv"); k = [("context model: current on previous", "Deployed model (previous turn in input)"), ("context-free LLM model: current on previous", "First LLM-trained model (no context)"), ("context-free emotion proxy: current on previous", "Emotion proxy (no context)")]
fig, a = plt.subplots(figsize=(6.6, 2.8))
for i, (r, c) in enumerate((("GUEST", "#eda100"), ("HOST", GREEN))): e = d[d.role == r].set_index("model").loc[[x for x, _ in k]]; eb(a, e.std_slope, e.ci_lo, e.ci_hi, np.arange(3) + (i - .5) * .25, color=c, label=f"{r.capitalize()} responding")
yt(a, [x for _, x in k]); a.axvline(0, color=INK, lw=.8); a.set_xlabel("Standardised slope of current on previous arousal (95% CI)"); a.set_title("Arousal mirroring by scorer input", loc="left"); a.legend(loc="upper center", bbox_to_anchor=(.4, -.22), ncol=2); save(fig, "r14_arousal_mirroring_input", d)

# r15 episode tone by dyad (corrected fig3a/b)
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.4)); dd = []
t = pd.read_csv("results/sentiment/llm_model2/episode_role_tone.csv"); t = t[t.dyad.isin(DY)]; hm = pd.read_csv("results/question_type_v2/pool_host_questions.csv", usecols=["episode_id", "host_id"], low_memory=False).drop_duplicates("episode_id").set_index("episode_id").host_id; t["host"] = t.episode_id.map(hm); assert t.host.notna().all(); rng = np.random.default_rng(1)
for a, (c_, yl) in zip(ax, (("valence", "Mean valence (−1 to 1)"), ("arousal", "Mean arousal (0 to 1)"))):
    for i, (r, c) in enumerate((("HOST", GREEN), ("GUEST", "#eda100"))):
        m, lo, hi, n = [], [], [], []
        for q_ in DY:
            g = t[(t.dyad == q_) & (t.role == r)]; s = g.groupby("host")[c_].agg(["sum", "size"]).values; ix = rng.integers(0, len(s), (2000, len(s))); bb = s[ix, 0].sum(1) / s[ix, 1].sum(1); m.append(g[c_].mean()); lo.append(np.percentile(bb, 2.5)); hi.append(np.percentile(bb, 97.5)); n.append(len(g)); dd.append(dict(measure=c_, role=r, dyad=q_, mean=m[-1], lo=lo[-1], hi=hi[-1], episodes=len(g), hosts=len(s)))
        m, lo, hi = map(np.array, (m, lo, hi)); a.errorbar(np.arange(4) + (i - .5) * .2, m, yerr=[m - lo, hi - m], fmt="o", color=c, capsize=3, ms=6, label=f"{r.capitalize()} turns")
    a.set_xticks(range(4)); a.set_xticklabels([f"{v}\n({k_})" for v, k_ in zip(DY.values(), n)]); a.set_xlabel("Host → guest gender (episodes)"); a.set_ylabel(yl); a.set_title(c_.capitalize() + (" (exploratory)" if c_ == "arousal" else ""), loc="left")
ax[0].axhline(0, color=INK, lw=.6); ax[1].set_ylim(0, 1); legend(fig, ax[0], 2); fig.suptitle("Episode-mean model-estimated tone by dyad, deployed scorer (95% host-cluster CI)", fontweight="bold", fontsize=10.5); fig.tight_layout(); save(fig, "r15_tone_by_dyad", pd.DataFrame(dd))

# r16 human-gold confusion matrices (replaces human_adapt fig03)
C = pd.read_csv(f"{V}/eval_gold_final/confusions.csv"); Vn = ["negative", "neutral", "positive"]; ad = pd.read_csv("results/sentiment/human_adapt/adapt/oof_llm2_valence__S1b.csv"); yp = ad[["p0", "p1", "p2"]].values.argmax(1); cmA = np.array([[((ad.label == i).values & (yp == j)).sum() for j in range(3)] for i in Vn])
mats = [("Deployed scorer", "retained_llm2"), ("Deployed + tuned prior\n(cross-validated)", cmA), ("October checkpoint", "retained_frozen"), ("XLM-R large ensemble\n(not adopted)", "new_ensemble")]; fig, ax = plt.subplots(1, 4, figsize=(12.5, 3.4)); dd = []
for i_, (a, (ti, k)) in enumerate(zip(ax, mats)):
    m = k if not isinstance(k, str) else C[(C.task == "valence") & (C.reference == "human") & (C.subset == "all_400") & (C.model == k)].pivot(index="true", columns="pred", values="n").loc[Vn, Vn].values; assert m.sum() == 400; q_ = m / m.sum(1, keepdims=True); a.imshow(q_, cmap="Blues", vmin=0, vmax=1); a.grid(False); dd += [dict(model=ti, true=Vn[i], pred=Vn[j], n=int(m[i, j])) for i in range(3) for j in range(3)]
    for i in range(3):
        for j in range(3): a.text(j, i, f"{q_[i, j]:.2f}\n({m[i, j]})", ha="center", va="center", fontsize=8, color="white" if q_[i, j] > .55 else INK)
    a.set_xticks(range(3)); a.set_xticklabels([x.capitalize() for x in Vn]); a.set_yticks(range(3)); a.set_yticklabels([x.capitalize() for x in Vn] if i_ == 0 else []); a.set_title(ti, fontsize=9); a.set_xlabel("Predicted"); a.spines[:].set_visible(False)
ax[0].set_ylabel("Human label"); fig.suptitle("Valence confusion matrices on human gold (n = 400)", fontweight="bold", fontsize=10.5, y=1.06); fig.tight_layout(); save(fig, "r16_gold_confusion_valence", pd.DataFrame(dd))

# r17 paired differences (replaces fig15/fig25)
PD = pd.read_csv(f"{O}/model_paired_summary.csv"); fig, ax = plt.subplots(2, 2, figsize=(9.8, 5), sharey=True); dd = []
for i_, ev in enumerate(("Human gold, 400", "Revised BENCH, 1,206")):
    for j_, t_ in enumerate(("valence", "arousal")):
        a = ax[i_, j_]
        for o, (k, lab, c) in enumerate((("retained_llm2", "vs deployed scorer", ORANGE), ("retained_frozen", "vs October checkpoint", GREEN))):
            r = PD[(PD.evaluation == ev) & (PD.task == t_) & (PD.b == k)].iloc[0]; v = [r.d_acc, r.d_macro_f1, r.d_kappa]; lo = [r[f"d_{z}_host_lo"] for z in ("acc", "macro_f1", "kappa")]; hi = [r[f"d_{z}_host_hi"] for z in ("acc", "macro_f1", "kappa")]; eb(a, v, lo, hi, np.arange(3) + (o - .5) * .25, color=c, label=lab); dd += [dict(evaluation=ev, task=t_, b=k, metric=z, est=x, lo=l_, hi=h_) for z, x, l_, h_ in zip(("accuracy", "macro_f1", "kappa"), v, lo, hi)]
        a.axvline(0, color=INK, lw=.8); yt(a, ["Accuracy", "Macro-F1", "Cohen's κ"]); a.set_title(f"{t_.capitalize()}: {ev}", loc="left"); a.set_xlabel("XLM-R large ensemble − comparison")
legend(fig, ax[0, 0], 2); fig.suptitle("Paired model differences (95% host-cluster bootstrap CI)", fontweight="bold", fontsize=10.5); fig.tight_layout(); save(fig, "r17_paired_model_differences", pd.DataFrame(dd))

# r18 two-point scaling (replaces fig04)
cf = pd.read_csv(f"{V}/eval/dev_configs.csv").set_index("config"); fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True); dd = []
for a, t_ in zip(ax, ("valence", "arousal")):
    n = [f"A_rev_{t_}", f"B_T5k_{t_}"]; d = cf.loc[n]; a.errorbar([0, 1], d.ens_macro_f1, yerr=[d.ens_macro_f1 - d.ens_macro_f1_ci_lo, d.ens_macro_f1_ci_hi - d.ens_macro_f1], fmt="s", color=ORANGE, capsize=3, label="Three-seed ensemble, 95% CI"); a.errorbar([-.12, .88], d.macro_f1_mean, yerr=d.macro_f1_sd, fmt="o", color=BLUE, capsize=3, label="Seed mean ± SD"); a.set_xticks([0, 1]); a.set_xlim(-.5, 1.5); a.set_xticklabels(["2,000", "5,000"]); a.set_xlabel("Training examples"); a.set_title(t_.capitalize(), loc="left"); a.set_ylim(0, 1); dd.append(d.reset_index())
ax[0].set_ylabel("Macro-F1, revised DEV (n = 1,000)"); legend(fig, ax[0], 2); fig.suptitle("Two-point training-size comparison (Cardiff XLM-R base, revised labels)", fontweight="bold", fontsize=10); fig.tight_layout(); save(fig, "r18_two_point_scaling", pd.concat(dd))

# r19 gold agreement diagnostic
d = pd.read_csv(f"{O}/gold_agreement_by_50_rows.csv"); fig, a = plt.subplots(figsize=(6.8, 3.2)); rows = list(dict.fromkeys(d.rows))
for i, (r, c, lab) in enumerate((("LLM consensus (Sonnet = Opus)", BLUE, "LLM consensus (n = 368)"), ("retained corpus scorer", ORANGE, "Deployed scorer (n = 400)"))):
    e = d[d.reference == r].set_index("rows").loc[rows]; se = 1.96 * np.sqrt(e.agreement * (1 - e.agreement) / e.n); a.errorbar(np.arange(8) + (i - .5) * .15, e.agreement, yerr=se, fmt="o", color=c, capsize=2.5, label=lab)
a.set_xticks(range(8)); a.set_xticklabels(rows, rotation=25, ha="right"); a.set_ylim(0, 1); a.set_xlabel("Gold-sheet rows"); a.set_ylabel("Agreement with human valence label"); a.set_title("Agreement along the human-gold sheet (95% CI)", loc="left"); a.legend(loc="upper center", bbox_to_anchor=(.5, -.36), ncol=2); save(fig, "r19_gold_agreement_by_position", d)
# r20 model performance by reference
M = pd.read_csv(f"{O}/model_evaluation_summary.csv"); ev = [("Human gold, 400", "Human gold\n(400)"), ("Original LLM labels, 806 (valence) / 806 (arousal)", "Original LLM\nlabels (806)"), ("Revised BENCH, 1,206", "Revised LLM\nBENCH (1,206)")]; fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True); dd = []
for a, t_ in zip(ax, ("valence", "arousal")):
    for i, (k, c, lab) in enumerate((("retained_llm2", ORANGE, "Deployed scorer"), ("new_ensemble", BLUE, "XLM-R large ensemble (not adopted)"), ("majority_class", GRAY, "Majority class"))):
        e = M[(M.task == t_) & (M.model == k)].set_index("evaluation").loc[[x for x, _ in ev]]; dd.append(e.reset_index()); a.bar(np.arange(3) + (i - 1) * .27, e.macro_f1, .25, color=c, yerr=[e.macro_f1 - e.macro_f1_host_lo, e.macro_f1_host_hi - e.macro_f1], error_kw=dict(lw=1, capsize=2), label=lab)
    a.set_xticks(range(3)); a.set_xticklabels([x for _, x in ev]); a.set_title(t_.capitalize(), loc="left"); a.grid(axis="x", visible=False)
ax[0].set_ylabel("Macro-F1 (95% host-cluster CI)"); ax[0].set_ylim(0, 1); legend(fig, ax[0], 3); fig.suptitle("Model ranking depends on the reference labels", fontweight="bold", fontsize=10.5); fig.tight_layout(); save(fig, "r20_model_performance_by_reference", pd.concat(dd))
