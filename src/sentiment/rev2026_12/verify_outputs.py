#!/usr/bin/env python3
"""Post-run consistency checks on saved outputs and figure data; exits non-zero on any failure."""
import glob, json, sys, hashlib
import numpy as np, pandas as pd
from PIL import Image
from statsmodels.stats.multitest import multipletests
O = "results/sentiment/rev2026_12"; S = "results/sentiment"; bad = 0
def ck(n, c):
    global bad; print("PASS" if c else "FAIL", n); bad += not c
A = pd.read_csv(f"{O}/all_estimates.csv", low_memory=False); F = pd.read_csv(f"{O}/families.csv", low_memory=False); ok = A[A.status == "ok"]
ck("finite estimates, CIs and bootstrap p for every estimable fit", np.isfinite(ok[["est", "ci_lo", "ci_hi", "p_wild", "p_cr2"]]).all().all())
ck("estimate inside its bootstrap CI", ((ok.ci_lo <= ok.est) & (ok.est <= ok.ci_hi)).all())
z = (ok.ci_lo > 0) | (ok.ci_hi < 0); amb = (ok.p_wild - .05).abs() < .004; ck("CI excludes 0 iff bootstrap p < .05 (borderline .046-.054 exempt)", (z[~amb] == (ok.p_wild[~amb] < .05)).all())
ck("bootstrap p in [1e-4, 1]", ok.p_wild.between(1e-4, 1).all())
d = ok[ok.OR.notna()]; ck("OR inside its CI", ((d.OR_lo <= d.OR) & (d.OR <= d.OR_hi)).all()); ck("all logits converged", d.logit_converged.astype(bool).all())
g = d[(d.p_wild < .05)]; ck("risk difference and OR agree in direction when p < .05 (interaction on a ceiling outcome excluded)", (np.sign(g.est) == np.sign(np.log(g.OR)))[~g.test.isin(["recovery_excess_host"])].all())
ck("Holm matches statsmodels in every family", all(np.allclose(k.p_holm, multipletests(k.p_wild, method="holm")[1]) for _, k in F.groupby(["family", "scorer"])))
ck("family sizes 6 / 5 / 5", F.groupby(["family", "scorer"]).size().groupby("family").unique().apply(list).to_dict() == {"exploratory_arousal": [5], "primary_valence": [6], "secondary_valence": [5]})
ck("guest-gender test identified by exactly 8 hosts", set(F[F.test == "guest_tone_guest_female"].hosts_identifying) == {8})
h = pd.read_csv(f"{S}/dynamics_host_sensitivity/host_sensitivity.csv"); M = {"retained": "llm2_final", "llm_first": "llm_first", "gold_tuned": "gold_tuned", "zero_shot": "zero_shot"}
e = lambda t, s, q: A[(A.test == t) & (A.scorer == s) & (A.spec == q)].iloc[0]; o = lambda t, s, q: h[(h.test == t) & (h.scorer == s) & (h.spec == q)].iloc[0].effect
for t, n, qa, qb, c in (("guest_tone_guest_female", "guest_tone_guest_female", "host FE (primary)", "B", "est"), ("mirror_guest_by_host_gender", "mirroring_guest", "host FE (primary)", "B", "est"), ("mirror_guest_by_host_gender", "mirroring_guest", "original terms, no host FE", "A", "est"), ("valence_drop_prev_male", "valence_drop", "original (no FE, unadjusted)", "A", "OR"), ("valence_drop_prev_male", "valence_drop", "host FE, unadjusted", "B", "OR"), ("recovery_host", "recovery_host", "original (all), no FE", "A", "OR"), ("recovery_host", "recovery_host", "original (all), host FE", "B", "OR")):
    ck(f"reproduces original point estimate: {t} / {qa}", all(np.isclose(e(t, s, qa)[c], o(n, m, qb), rtol=2e-3) for s, m in M.items()))
for s in M:
    i = json.load(open(f"{O}/{s}/info.json")); r = pd.read_csv(f"{O}/{s}/recovery_rates.csv"); r = r[(r.rule == "label") & (r.by == "role")].groupby("set").n.sum(); u = i["recovery_label"]
    ck(f"{s}: 69,486 turns, 69,068 pairs = 60,448 cross + 8,620 same; original pairs and events reproduced", i["turns"] == 69486 and i["pairs_cross"] + i["pairs_same"] == i["pairs_all"] == 69068 and i["pairs_same"] == 8620 and i["matches_original_pairs"] and i["guest_tone_same_episodes_as_original"])
    old = len(pd.read_csv(f"{dict(retained=S + '/llm_model2', llm_first=S + '/llm_model', gold_tuned=S, zero_shot=S + '/robustness_zeroshot')[s]}/recovery_events.csv", usecols=["episode_id"])); ck(f"{s}: recovery denominators: cross + same = original = saved historical events", u["cross-speaker"]["n"] + u["same-speaker"]["n"] == u["original (all)"]["n"] == old and (r["cross-speaker"], r["same-speaker"]) == (u["cross-speaker"]["n"], u["same-speaker"]["n"]))
for f in sorted(glob.glob(f"{O}/figures/r*.png")): ck(f"{f.split('/')[-1]}: 300 dpi and data file", round(Image.open(f).info["dpi"][0]) == 300 and len(pd.read_csv(f.replace("/figures/", "/figures/data/").replace(".png", ".csv"))) > 0)
fd = pd.read_csv(f"{O}/figures/data/r05_valence_drop_specifications.csv").merge(A[A.test == "valence_drop_prev_male"], on=["scorer", "spec"]); ck("r05 plotted values equal saved estimates", np.allclose(fd.est_x, fd.est_y) and np.allclose(fd.ci_lo_x, fd.ci_lo_y))
fd = pd.read_csv(f"{O}/figures/data/r08_recovery_host_vs_guest.csv").merge(A[A.test == "recovery_host"], on=["scorer", "spec"]); ck("r08 plotted values equal saved estimates", np.allclose(fd.est_x, fd.est_y))
fd = pd.read_csv(f"{O}/figures/data/r02_primary_family_forest.csv").merge(F[F.family == "primary_valence"], on=["scorer", "test"]); ck("r02 plotted values equal saved families", np.allclose(fd.ci_hi_x, fd.ci_hi_y))
MD = {"turn_scores.csv": "18d1e6df3ed7a2988c33795377f365c0", "turn_scores_llm2.csv": "98a4a7b7fac6868f6f69517fef1e28ac", "turn_scores_llm.csv": "7c3c54e1c99cbc11a1705441c5b4bba4", "gold_sheet_labeled.csv": "4a8e4b62909354ba5bfbc1e5f58ce995"}
ck("predictions and human labels unchanged (md5 recorded before the revision)", all(hashlib.md5(open(f"{S}/{k}", "rb").read()).hexdigest() == v for k, v in MD.items()))
print("failures:", bad); sys.exit(bad)
