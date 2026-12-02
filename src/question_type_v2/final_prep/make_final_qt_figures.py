#!/usr/bin/env python3
"""Final question-type figures (300 dpi PNG; title, axes, legend only). Reads saved results only.
  make_final_qt_figures.py eval|gender  -> results/question_type_v2/final/figures/"""
import os, sys, glob
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.colors import LinearSegmentedColormap
F = "results/question_type_v2/final"; O = f"{F}/figures"; G = f"{F}/gender_analysis"; E = f"{F}/evaluation"
T = ["closed", "open", "leading", "personal", "professional", "challenge"]; CT = [t.capitalize() for t in T]
BLUE, ORANGE, GREEN, PURPLE, GRAY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8a63d2", "#8c8b86", "#0b0b0b"
SEQ = LinearSegmentedColormap.from_list("b", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#52514e", "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "figure.facecolor": "white"})
NM = {"ensemble": "Final ensemble", "v1": "Baseline classifier", "majority_class": "Majority class"}; COL = {"ensemble": BLUE, "v1": ORANGE, "majority_class": GRAY}
def save(fig, n): fig.savefig(f"{O}/{n}.png", dpi=300, facecolor="white"); plt.close(fig); print("wrote", n)
def below(fig, ax, ncol, y=-.02):
    h, l = ax.get_legend_handles_labels(); fig.legend(h, l, loc="upper center", bbox_to_anchor=(.5, y), ncol=ncol)
def ev():
    M = pd.read_csv(f"{E}/metrics.csv"); PC = pd.read_csv(f"{E}/per_class.csv"); CM = pd.read_csv(f"{E}/confusions.csv"); PR = pd.read_csv(f"{E}/paired_vs_v1.csv")
    sub = [("test", "all", "Held-out test (797, LLM labels)"), ("gold", "all", "Human gold (120)"), ("gold", "unseen_hosts_13", "Human gold, unseen hosts (13)")]
    mets = ["accuracy", "macro_f1", "weighted_f1", "balanced_accuracy", "kappa"]
    for d, s, ti, name in (("test", "all", "Held-out test set", "fig01_test_performance"), ("gold", "all", "Human gold set", "fig02_human_gold_performance")):
        fig, ax = plt.subplots(figsize=(7.5, 3.2)); x = np.arange(5)
        for i, k in enumerate(NM):
            r = M[(M.dataset == d) & (M.subset == s) & (M.model == k)].iloc[0]; v = np.nan_to_num(np.array([r[m] for m in mets], float))
            e = np.array([[max(0, v[j] - r[f"{m}_host_lo"]), max(0, r[f"{m}_host_hi"] - v[j])] for j, m in enumerate(mets)]).T
            ax.bar(x + (i - 1) * .27, v, .25, color=COL[k], label=NM[k], yerr=np.nan_to_num(e), error_kw=dict(lw=1, capsize=2))
            for a, b, c in zip(x + (i - 1) * .27, v, np.nan_to_num(e)[1]): ax.text(a, b + c + .015, f"{b:.2f}", ha="center", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(["Accuracy", "Macro-F1", "Weighted F1", "Balanced acc.", "Cohen's κ"]); ax.set_ylim(min(0, ax.get_ylim()[0]), 1.05); ax.set_title(ti, loc="left"); ax.grid(axis="x", visible=False); ax.set_ylabel("Score (95% CI, host clusters)")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=3); save(fig, name)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
    for ax, (d, s, ti) in zip(axs, sub[:2]):
        x = np.arange(6)
        for i, k in enumerate(("ensemble", "v1")):
            q = PC[(PC.dataset == d) & (PC.subset == s) & (PC.model == k)].set_index("cls").loc[T]; ax.bar(x + (i - .5) * .38, q.f1, .36, color=COL[k], label=NM[k])
            for a, b in zip(x + (i - .5) * .38, q.f1): ax.text(a, b + .01, f"{b:.2f}", ha="center", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels([f"{c}\n(n={n})" for c, n in zip(CT, q.support)], fontsize=7.5); ax.set_title(ti, loc="left"); ax.set_ylim(0, 1); ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("F1"); fig.tight_layout(); below(fig, axs[0], 2); save(fig, "fig03_per_class_f1")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
    for ax, (d, s, ti) in zip(axs, sub[:2]):
        x = np.arange(6); q = PC[(PC.dataset == d) & (PC.subset == s) & (PC.model == "ensemble")].set_index("cls").loc[T]
        for i, (m, c, l) in enumerate((("precision", BLUE, "Precision"), ("recall", ORANGE, "Recall"), ("f1", GREEN, "F1"))): ax.bar(x + (i - 1) * .27, q[m], .25, color=c, label=l)
        ax.set_xticks(x); ax.set_xticklabels(CT, fontsize=8); ax.set_title(ti, loc="left"); ax.set_ylim(0, 1.05); ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("Score"); fig.tight_layout(); below(fig, axs[0], 3); save(fig, "fig04_per_class_precision_recall_f1")
    for k, n in (("ensemble", "fig05_confusion_final"), ("v1", "fig06_confusion_baseline")):
        fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6))
        for ax, (d, s, ti) in zip(axs, sub[:2]):
            m = CM[(CM.dataset == d) & (CM.subset == s) & (CM.model == k)].pivot(index="true", columns="pred", values="n").loc[T, T].values; q = m / np.maximum(m.sum(1, keepdims=True), 1)
            ax.imshow(q, cmap=SEQ, vmin=0, vmax=1); ax.grid(False); ax.spines[:].set_visible(False)
            for i in range(6):
                for j in range(6): ax.text(j, i, f"{q[i, j]:.2f}\n({m[i, j]})", ha="center", va="center", fontsize=7, color="white" if q[i, j] > .55 else INK)
            ax.set_xticks(range(6)); ax.set_yticks(range(6)); ax.set_xticklabels(CT, rotation=30, ha="right"); ax.set_yticklabels(CT); ax.set_xlabel("Predicted type"); ax.set_ylabel("Reference label"); ax.set_title(ti, loc="left")
        fig.tight_layout(); save(fig, n)
    fig, axs = plt.subplots(1, 2, figsize=(8, 2.8), sharey=True)
    for ax, (d, s, ti) in zip(axs, sub[:2]):
        q = M[(M.dataset == d) & (M.subset == s)].set_index("model")
        for i, m in enumerate(("accuracy", "macro_f1", "kappa")):
            ax.plot([i] * 3, q.loc[["seed42", "seed43", "seed44"], m], "o", color=BLUE, alpha=.75, label="Single seed" if i == 0 else None); ax.plot([i], q.loc["ensemble", m], "D", color=ORANGE, ms=7, label="Ensemble" if i == 0 else None)
        ax.set_xticks(range(3)); ax.set_xticklabels(["Accuracy", "Macro-F1", "Cohen's κ"]); ax.set_title(ti, loc="left"); ax.set_xlim(-.5, 2.5)
    axs[0].set_ylabel("Score"); fig.tight_layout(); below(fig, axs[0], 2); save(fig, "fig07_seed_variability")
    fig, ax = plt.subplots(figsize=(6.6, 2.9)); y = 0; tk = []
    for d, s, ti in sub:
        for m, l, col in (("accuracy", "Accuracy", ORANGE), ("macro_f1", "Macro-F1", BLUE)):
            r = PR[(PR.dataset == d) & (PR.subset == s)].iloc[0]; v = r[f"d_{m}"]
            ax.errorbar(v, y, xerr=[[max(0, v - r[f"d_{m}_question_lo"])], [max(0, r[f"d_{m}_question_hi"] - v)]], fmt="o", color=col, capsize=3, label=l if d == "test" else None); y -= .5
        tk.append((y + .75, ti)); y -= .4
    ax.axvline(0, color=INK, lw=.8); ax.set_yticks([p for p, _ in tk]); ax.set_yticklabels([t for _, t in tk]); ax.grid(axis="y", visible=False); ax.set_xlabel("Final ensemble − baseline classifier (95% CI, question bootstrap)"); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2); save(fig, "fig08_paired_difference_vs_baseline")
    s = pd.read_csv("results/question_type_v2/enrichment_v1/analysis/summary_seed_ensemble.csv").set_index("exp")
    ks = [("E1", "Original data, single seed"), ("B0 seed-ensemble", "Original data, 3 seeds"), ("E1+E5", "Base + large with context"), ("B2 seed-ensemble", "Enriched + early stopping, 3 seeds"), ("B1 seed-ensemble", "Enriched, 3 seeds (final)")]
    fig, ax = plt.subplots(figsize=(6.6, 3)); y_ = np.arange(len(ks))[::-1]
    ax.plot(s.loc[[k for k, _ in ks], "accuracy"], y_, "D", color=ORANGE, label="Accuracy"); ax.plot(s.loc[[k for k, _ in ks], "macro_f1"], y_, "o", color=BLUE, label="Macro-F1"); ax.plot(s.loc[[k for k, _ in ks], "weighted_f1"], y_, "s", color=GREEN, label="Weighted F1")
    ax.set_yticks(y_); ax.set_yticklabels([l for _, l in ks]); ax.set_xlabel("Host-grouped cross-validation score (2,719 questions)"); ax.set_title("Development model comparison", loc="left"); ax.set_ylim(-.6, len(ks) - .4); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3); save(fig, "fig09_development_model_comparison")
def gen():
    ci = pd.read_csv(f"{G}/shares_guest_bootci.csv"); a = pd.read_csv(f"{G}/adjusted_p.csv"); h = pd.read_csv(f"{G}/hostfe_hostcluster.csv").set_index("type").loc[T]; L1 = pd.read_csv(f"{G}/leave_one_host_out.csv"); S = pd.read_csv(f"{G}/subsets.csv")
    y = np.arange(6)[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for g, c, o in (("female", BLUE, .17), ("male", ORANGE, -.17)):
        s = ci[ci.group == g].set_index("type").loc[T]; ax.errorbar(s.share * 100, y + o, xerr=[(s.share - s.lo) * 100, (s.hi - s.share) * 100], fmt="o", color=c, capsize=3, label=f"{g.capitalize()} guests")
    ax.set_yticks(y); ax.set_yticklabels(CT); ax.set_xlabel("Share of host questions (%, 95% CI, episode bootstrap)"); ax.set_title("Question types by guest gender", loc="left"); ax.grid(axis="y", visible=False); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2); save(fig, "fig11_type_shares_by_guest_gender")
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for m, c, o, l in (("M1_episode_cluster", GRAY, .25, "Unadjusted (episode clusters)"), ("M2_hostFE_episode_cluster", BLUE, 0, "Host fixed effects (episode clusters)")):
        s = a[a.model == m].set_index("type").loc[T]; ax.errorbar(s.OR, y + o, xerr=[s.OR - s.lo, s.hi - s.OR], fmt="o", color=c, capsize=3, label=l)
    ax.errorbar(h.OR, y - .25, xerr=[h.OR - h.lo, h.hi - h.OR], fmt="s", color=ORANGE, capsize=3, label="Host fixed effects (host clusters)")
    ax.axvline(1, color=INK, lw=.8); ax.set_xscale("log"); ax.set_xticks([.5, .75, 1, 1.5, 2]); ax.set_xticklabels(["0.5", "0.75", "1", "1.5", "2"]); ax.xaxis.set_minor_locator(plt.NullLocator()); ax.set_yticks(y); ax.set_yticklabels(CT); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Odds ratio, female vs male guest (95% CI)"); ax.set_title("Guest-gender effect by question type", loc="left"); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=1); save(fig, "fig12_host_adjusted_odds_ratios")
    so = pd.read_csv(f"{G}/sens_soft.csv").set_index("type"); mi = pd.read_csv(f"{G}/sens_mi.csv").set_index("type"); th = pd.read_csv(f"{G}/sens_threshold.csv")
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, t in zip(axs, ("personal", "open", "professional")):
        rows = []; s = a[(a.type == t)].set_index("model")
        rows += [("Unadjusted, episode clusters", s.loc["M1_episode_cluster"]), ("Host fixed effects", s.loc["M2_hostFE_episode_cluster"]), ("Host FE, host clusters", h.loc[t]), ("Host clusters, no FE", s.loc["M3_host_cluster"])]
        rows += [(f"Confidence ≥ {q:g}", th[(th.type == t) & (th.threshold == q)].iloc[0]) for q in (.5, .6, .7)] + [("Soft labels", so.loc[t]), ("Multiple imputation", mi.loc[t] if t in mi.index else None)]
        rows += [(l, S[(S.subset == k) & (S.type == t)].iloc[0]) for k, l in (("development_hosts", "Development hosts only"), ("test_hosts", "Test hosts only"), ("not_in_labelled_sets", "Unlabelled questions only"))]
        yy = np.arange(len(rows))[::-1]
        for p, (l, r) in zip(yy, rows):
            if r is not None: ax.errorbar(r.OR, p, xerr=[[r.OR - r.lo], [r.hi - r.OR]], fmt="o", color=BLUE, capsize=3)
        ax.axvline(1, color=INK, lw=.8); ax.set_xscale("log"); ax.xaxis.set_minor_formatter(plt.NullFormatter()); ax.xaxis.set_minor_locator(plt.NullLocator()); ax.set_xticks([.25, .5, 1, 2, 4]); ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"]); ax.set_yticks(yy); ax.set_yticklabels([l for l, _ in rows]); ax.set_title(t.capitalize(), loc="left"); ax.set_xlabel("Odds ratio, female vs male guest (95% CI)"); ax.grid(axis="y", visible=False)
    fig.tight_layout(); save(fig, "fig13_robustness_personal_open_professional")
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    for i, t in enumerate(T):
        v = L1[(L1.type == t) & L1.ok.astype(str).eq("True")]; ax.plot(v.OR, [y[i]] * len(v), "o", color=BLUE, alpha=.6, ms=4, label="One host left out" if i == 0 else None); ax.plot(a[(a.type == t) & (a.model == "M2_hostFE_episode_cluster")].OR, [y[i]], "D", color=ORANGE, ms=7, label="All hosts" if i == 0 else None)
    ax.axvline(1, color=INK, lw=.8); ax.set_yticks(y); ax.set_yticklabels(CT); ax.set_xlabel("Odds ratio, female vs male guest (host fixed effects)"); ax.set_title("Leave-one-host-out estimates", loc="left"); ax.grid(axis="y", visible=False); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2); save(fig, "fig14_leave_one_host_out")
    w = pd.read_csv(f"{G}/within_host.csv"); hosts = w.drop_duplicates("host").sort_values("n_ep_female", ascending=False).host.tolist(); fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, t in zip(axs, ("personal", "open", "professional")):
        s = w[w.type == t].set_index("host").loc[hosts]; yy = np.arange(len(hosts))[::-1]; ax.errorbar(s["diff"] * 100, yy, xerr=[(s["diff"] - s.lo) * 100, (s.hi - s["diff"]) * 100], fmt="o", color=BLUE, capsize=3); ax.axvline(0, color=INK, lw=.8); ax.set_yticks(yy); ax.set_yticklabels([f"{x} ({int(r.n_ep_female)}F/{int(r.n_ep_male)}M)" for x, r in s.iterrows()]); ax.set_title(t.capitalize(), loc="left"); ax.grid(axis="y", visible=False); ax.set_xlabel("Female − male guests (pp, 95% CI)")
    fig.tight_layout(); save(fig, "fig15_within_host_differences")
    c = pd.read_csv(f"{G}/sens_corrected.csv").set_index("type").loc[T]; fig, ax = plt.subplots(figsize=(6.8, 3.6))
    for col, o, l, k, lo, hi in ((GRAY, .17, "Classifier output", "observed_diff", "obs_lo", "obs_hi"), (BLUE, -.17, "Corrected for classifier error", "corrected_diff", "cor_lo", "cor_hi")): ax.errorbar(c[k] * 100, y + o, xerr=[(c[k] - c[lo]) * 100, (c[hi] - c[k]) * 100], fmt="o", color=col, capsize=3, label=l)
    ax.axvline(0, color=INK, lw=.8); ax.set_yticks(y); ax.set_yticklabels(CT); ax.set_xlabel("Female − male guests, host-standardised (pp, 95% CI)"); ax.set_title("Correction for classifier error", loc="left"); ax.grid(axis="y", visible=False); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2); save(fig, "fig16_error_corrected_differences")
os.makedirs(O, exist_ok=True); {"eval": ev, "gender": gen}[sys.argv[1]]()
