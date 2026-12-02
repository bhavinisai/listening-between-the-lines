#!/usr/bin/env python3
"""Final sentiment figures (300 dpi PNG; title, axes, legend only -- caveats belong in captions). Reads saved results only.
  make_final_figures.py data|dev|gold|bench    -> results/sentiment/v3/figures_final/ (existing files are replaced only by this script)"""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.colors import LinearSegmentedColormap
V = "results/sentiment/v3"; F = f"{V}/figures_final"
BLUE, ORANGE, GREEN, PURPLE, GRAY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8a63d2", "#8c8b86", "#0b0b0b"
SEQ = LinearSegmentedColormap.from_list("b", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
CLS = {"valence": ["negative", "neutral", "positive"], "arousal": ["low", "medium", "high"]}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#52514e", "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "figure.facecolor": "white"})
MODEL = {"new_ensemble": "XLM-R large, 5k (3-seed ensemble)", "retained_llm2": "Retained corpus scorer", "retained_frozen": "Retained frozen checkpoint", "majority_class": "Majority class"}
COL = {"new_ensemble": BLUE, "retained_llm2": ORANGE, "retained_frozen": GREEN, "majority_class": GRAY}


def save(fig, n):
    fig.savefig(f"{F}/{n}.png", dpi=300, facecolor="white"); plt.close(fig); print("wrote", n)


def legend_below(fig, ax, ncol, y=-0.02):
    h, l = ax.get_legend_handles_labels(); fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol)


def data():
    a = pd.read_csv(f"{V}/eval_bench/adjudication_audit.csv"); nm = {"DEV": "Development", "T2k": "Train (first 1,900)", "T5k": "Train (next 2,182)", "BENCH": "Benchmark"}
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.0)); x = np.arange(4)
    for ax, k, ti in ((axs[0], "agreement", "Agreement between passes"), (axs[1], "kappa", "Cohen's κ between passes")):
        for i, (t, c) in enumerate((("valence", BLUE), ("arousal", ORANGE))):
            v = a[a.task == t].set_index("set").loc[list(nm), k]; ax.bar(x + (i - .5) * .38, v, .36, color=c, label=t.capitalize())
            for xx, vv in zip(x + (i - .5) * .38, v): ax.text(xx, vv + .01, f"{vv:.2f}", ha="center", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels(["Development", "Train A", "Train B", "Benchmark"], rotation=20, ha="right"); ax.set_ylim(0, 1.08); ax.set_title(ti, loc="left"); ax.grid(axis="x", visible=False)
    for i, (t, c) in enumerate((("valence", BLUE), ("arousal", ORANGE))):
        d = a[a.task == t].set_index("set").loc[list(nm)]; v = d.chose_B_opus / d.n_disagree
        axs[2].bar(x + (i - .5) * .38, v, .36, color=c, label=t.capitalize())
        for xx, vv in zip(x + (i - .5) * .38, v): axs[2].text(xx, vv + .01, f"{vv:.2f}", ha="center", fontsize=7.5)
    axs[2].axhline(.5, color=INK, lw=.8, ls="--"); axs[2].set_ylim(0, 1.08); axs[2].set_xticks(x); axs[2].set_xticklabels(["Development", "Train A", "Train B", "Benchmark"], rotation=20, ha="right")
    axs[2].set_title("Adjudications siding with pass B", loc="left"); axs[2].grid(axis="x", visible=False)
    fig.tight_layout(); legend_below(fig, axs[0], 2); save(fig, "fig01_annotation_agreement")
    ds = {"Train (5,000)": "train_T5k_{t}_revised", "Development": "dev_{t}"}
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.1))
    for ax, t in zip(axs, CLS):
        rows = {k: pd.read_csv(f"{V}/large/datasets/{f.format(t=t)}.csv", low_memory=False).label.value_counts(normalize=True) for k, f in ds.items()}
        rows["Benchmark"] = pd.read_csv(f"{V}/eval_bench/bench_final.csv", low_memory=False)[t].value_counts(normalize=True)
        rows["Human gold"] = pd.read_csv("results/sentiment/gold_sheet_labeled.csv")[t].value_counts(normalize=True)
        xx = np.arange(len(rows))
        for i, (c, col) in enumerate(zip(CLS[t], (ORANGE, GRAY, BLUE) if t == "valence" else (GREEN, GRAY, PURPLE))):
            v = [rows[k].get(c, 0) * 100 for k in rows]; ax.bar(xx + (i - 1) * .27, v, .25, color=col, label=c.capitalize())
            for a_, b_ in zip(xx + (i - 1) * .27, v): ax.text(a_, b_ + 1, f"{b_:.1f}", ha="center", fontsize=7)
        ax.set_xticks(xx); ax.set_xticklabels(rows, fontsize=8); ax.set_ylabel("Share of turns (%)"); ax.set_ylim(0, 108); ax.set_title(t.capitalize(), loc="left"); ax.grid(axis="x", visible=False)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=3)
    fig.tight_layout(); save(fig, "fig02_class_distributions")
    y = pd.read_csv(f"{V}/pilot/yield_and_agreement_by_stratum.csv").set_index("stratum"); m = pd.read_csv(f"{V}/large/manifest.csv", low_memory=False)
    st = ["random", "neg", "aro_high", "aro_low", "pos", "disagree"]; lab = ["Random", "Likely negative", "Likely high arousal", "Likely low arousal", "Likely positive", "Scorer disagreement"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.1), sharey=True); yy = np.arange(len(st))
    for ax, cols in ((axs[0], (("final_negative", ORANGE, "Negative"), ("final_positive", BLUE, "Positive"))), (axs[1], (("final_high", PURPLE, "High arousal"), ("final_low", GREEN, "Low arousal")))):
        for i, (c, col, l) in enumerate(cols):
            v = y.loc[st, c] * 100; ax.barh(yy + (i - .5) * .38, v, .36, color=col, label=l)
            for p_, q_ in zip(yy + (i - .5) * .38, v): ax.text(q_ + .5, p_, f"{q_:.0f}", va="center", fontsize=7.5)
        ax.set_xlabel("Share of final labels (%)"); ax.grid(axis="y", visible=False); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2); ax.set_title("Valence" if cols[0][2] == "Negative" else "Arousal", loc="left")
    axs[0].set_yticks(yy); axs[0].set_yticklabels(lab); axs[0].invert_yaxis(); fig.suptitle("Minority-class yield by sampling stratum (annotation pilot)", x=.02, ha="left", fontweight="bold", fontsize=10.5); fig.tight_layout(); save(fig, "fig03_minority_enrichment")


def dev():
    cf = pd.read_csv(f"{V}/eval/dev_configs.csv").set_index("config"); pr = pd.read_csv(f"{V}/eval/dev_paired.csv").set_index("config")
    # learning curve: 2k vs 5k (Cardiff base recipe)
    pts = {"valence": [(2000, "A_rev_valence"), (5000, "B_T5k_valence")], "arousal": [(2000, "A_rev_arousal"), (5000, "B_T5k_arousal")]}
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.1))
    for ax, t in zip(axs, pts):
        x = [p[0] for p in pts[t]]; n = [p[1] for p in pts[t]]
        ax.errorbar(x, cf.loc[n, "macro_f1_mean"], yerr=cf.loc[n, "macro_f1_sd"], fmt="o-", color=BLUE, capsize=3, label="Seed mean ± SD")
        ax.errorbar(x, cf.loc[n, "ens_macro_f1"], yerr=[cf.loc[n, "ens_macro_f1"] - cf.loc[n, "ens_macro_f1_ci_lo"], cf.loc[n, "ens_macro_f1_ci_hi"] - cf.loc[n, "ens_macro_f1"]], fmt="s--", color=ORANGE, capsize=3, label="Ensemble, 95% CI")
        ax.set_xlim(1200, 5800); ax.set_xticks(x); ax.set_xticklabels(["2,000", "5,000"]); ax.set_xlabel("Training examples"); ax.set_ylabel("Macro-F1 (development)"); ax.set_title(t.capitalize(), loc="left")
    fig.tight_layout(); legend_below(fig, axs[0], 2); save(fig, "fig04_learning_curve")
    def bars(sets, name, title):
        fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4))
        for ax, t in zip(axs, CLS):
            ks = [(f"{c}_{t}", l) for c, l in sets if f"{c}_{t}" in cf.index]; y_ = np.arange(len(ks))[::-1]
            d = cf.loc[[k for k, _ in ks]]; ax.errorbar(d.ens_macro_f1, y_, xerr=[d.ens_macro_f1 - d.ens_macro_f1_ci_lo, d.ens_macro_f1_ci_hi - d.ens_macro_f1], fmt="o", color=BLUE, capsize=3, label="Macro-F1, seed ensemble, 95% CI")
            ax.plot(d.ens_acc, y_, "D", color=ORANGE, ms=5, label="Accuracy, seed ensemble")
            ax.set_yticks(y_); ax.set_yticklabels([f"{l} ({int(s)})" for (_, l), s in zip(ks, d.seeds)]); ax.set_ylim(-.6, len(ks) - .4); ax.set_title(t.capitalize(), loc="left"); ax.set_xlabel("Score (development)")
        fig.suptitle(title, x=.02, ha="left", fontweight="bold", fontsize=10.5); fig.tight_layout(); legend_below(fig, axs[0], 2); save(fig, name)
    bars([("retained_llm2", "Retained scorer"), ("B_T5k", "Cardiff XLM-R base"), ("D_lr3e5_T5k", "Cardiff XLM-R base, lr 3e-5"), ("D_ctx_T5k", "Cardiff + context"), ("D_xlmrbase_T5k", "XLM-R base"), ("L_T5k", "XLM-R large"), ("Lctx_T5k", "XLM-R large + context")], "fig05_architectures", "Architecture comparison, 5,000 examples (seeds in brackets)")
    bars([("C_ce", "Cross-entropy"), ("C_wcesqrt", "Sqrt-weighted CE"), ("C_wce_inv", "Inverse-weighted CE"), ("C_focal", "Focal"), ("C_balsamp", "Balanced sampling")], "fig06_losses", "Loss-function comparison, 2,000 examples (seeds in brackets)")
    keep = [("retained_llm2", "Retained scorer"), ("A_orig", "2k, original labels"), ("A_rev", "2k, revised labels"), ("B_T5k", "5k, Cardiff base"), ("L_T5k", "5k, XLM-R large")]
    fig, axs = plt.subplots(2, 2, figsize=(9.5, 5.2))
    for r, (met, lab) in enumerate((("ens_acc", "Accuracy"), ("ens_macro_f1", "Macro-F1"))):
        for c, t in enumerate(CLS):
            ax = axs[r, c]; ks = [(f"{k}_{t}", l) for k, l in keep if f"{k}_{t}" in cf.index]; v = cf.loc[[k for k, _ in ks], met].values; y_ = np.arange(len(ks))[::-1]
            ax.barh(y_, v, .6, color=BLUE)
            for p_, q_ in zip(y_, v): ax.text(q_ + .01, p_, f"{q_:.3f}", va="center", fontsize=8)
            ax.set_yticks(y_); ax.set_yticklabels([l for _, l in ks]); ax.set_xlim(0, 1.1); ax.grid(axis="y", visible=False); ax.set_xlabel(f"{lab} (development)"); ax.set_title(t.capitalize(), loc="left")
    fig.tight_layout(); save(fig, "fig07_development_accuracy_macro_f1")
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.2))
    for ax, t in zip(axs, CLS):
        x = np.arange(9); w = .26
        for k, (cfg, l, col) in enumerate(((f"retained_llm2_{t}", "Retained scorer", ORANGE), (f"B_T5k_{t}", "Cardiff base, 5k", GREEN), (f"L_T5k_{t}", "XLM-R large, 5k", BLUE))):
            if cfg in cf.index: ax.bar(x + (k - 1) * w, [cf.loc[cfg, f"ens_{m}_{c}"] for c in CLS[t] for m in ("P", "R", "F1")], w * .95, color=col, label=l)
        ax.set_xticks(x); ax.set_xticklabels([f"{c}\n{m}" if m == "R" else m for c in CLS[t] for m in ("P", "R", "F1")]); ax.set_ylim(0, 1.02); ax.set_ylabel("Score (development)"); ax.set_title(t.capitalize(), loc="left"); ax.grid(axis="x", visible=False)
    fig.tight_layout(); legend_below(fig, axs[0], 3); save(fig, "fig08_development_per_class")
    rr = pd.read_csv(f"{V}/eval/dev_runs.csv"); rr = rr[(rr.reference == "revised")]
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.2))
    for ax, t in zip(axs, CLS):
        ks = [k for k in ("B_T5k", "D_xlmrbase_T5k", "D_ctx_T5k", "L_T5k", "Lctx_T5k") if f"{k}_{t}" in set(rr.config)]
        for i, k in enumerate(ks):
            v = rr[rr.config == f"{k}_{t}"].macro_f1.values; ax.plot([i] * len(v), v, "o", color=BLUE, alpha=.7, label="Seed" if i == 0 else None); ax.plot([i - .2, i + .2], [v.mean()] * 2, color=ORANGE, lw=2, label="Mean" if i == 0 else None)
        ax.set_xticks(range(len(ks))); ax.set_xticklabels([{"B_T5k": "Cardiff\nbase", "D_xlmrbase_T5k": "XLM-R\nbase", "D_ctx_T5k": "Cardiff +\ncontext", "L_T5k": "XLM-R\nlarge", "Lctx_T5k": "Large +\ncontext"}[k] for k in ks]); ax.set_ylabel("Macro-F1 (development)"); ax.set_title(t.capitalize(), loc="left"); ax.set_xlim(-.6, len(ks) - .4)
    fig.tight_layout(); legend_below(fig, axs[0], 2); save(fig, "fig09_seed_variability")


def final(which):
    O = f"{V}/eval_{which}_final"; M = pd.read_csv(f"{O}/metrics.csv"); CM = pd.read_csv(f"{O}/confusions.csv"); CAL = pd.read_csv(f"{O}/calibration_bins.csv"); PR = pd.read_csv(f"{O}/paired.csv")
    ref, main = ("human", "all_400") if which == "gold" else ("revised", "all_1206"); pre = "fig1" if which == "gold" else "fig2"; order = list(MODEL)
    def fsub(t, sub, r=ref): return M[(M.task == t) & (M.reference == r) & (M.subset == sub)].set_index("model")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, t in zip(axs, CLS):
        s = fsub(t, main).loc[order]; x = np.arange(3); w = .19
        for i, k in enumerate(order):
            v = s.loc[k, ["accuracy", "macro_f1", "kappa"]].values.astype(float); e = np.array([[max(v[j] - s.loc[k, f"{n}_host_lo"], 0), max(s.loc[k, f"{n}_host_hi"] - v[j], 0)] for j, n in enumerate(("acc", "macro_f1", "kappa"))]).T
            ax.bar(x + (i - 1.5) * w, np.nan_to_num(v), w * .93, color=COL[k], label=MODEL[k], yerr=np.nan_to_num(e), error_kw=dict(lw=1, capsize=2))
        ax.set_xticks(x); ax.set_xticklabels(["Accuracy", "Macro-F1", "Cohen's κ"]); ax.set_ylim(min(0, ax.get_ylim()[0]), 1.05); ax.set_title(t.capitalize(), loc="left"); ax.grid(axis="x", visible=False); ax.set_ylabel("Score (95% CI, host clusters)")
    fig.tight_layout(); legend_below(fig, axs[0], 2); save(fig, f"{pre}0_{which}_performance")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, t in zip(axs, CLS):
        s = fsub(t, main); x = np.arange(9)
        for i, k in enumerate(order[:3]): ax.bar(x + (i - 1) * .27, [s.loc[k, f"{m}_{c}"] for c in CLS[t] for m in ("P", "R", "F1")], .25, color=COL[k], label=MODEL[k])
        ax.set_xticks(x); ax.set_xticklabels([f"{c}\nR (n={int(s.loc['new_ensemble', 'n_' + c])})" if m == "R" else m for c in CLS[t] for m in ("P", "R", "F1")], fontsize=8); ax.set_ylim(0, 1.05); ax.set_title(t.capitalize(), loc="left"); ax.grid(axis="x", visible=False); ax.set_ylabel("Score")
    fig.tight_layout(); legend_below(fig, axs[0], 3); save(fig, f"{pre}1_{which}_per_class")
    fig, axs = plt.subplots(2, 3, figsize=(9.5, 6.2))
    for r, t in enumerate(CLS):
        for c, k in enumerate(order[:3]):
            ax = axs[r, c]; m = CM[(CM.task == t) & (CM.reference == ref) & (CM.subset == main) & (CM.model == k)].pivot(index="true", columns="pred", values="n").loc[CLS[t], CLS[t]].values
            q = m / np.maximum(m.sum(1, keepdims=True), 1); ax.imshow(q, cmap=SEQ, vmin=0, vmax=1); ax.grid(False)
            for i in range(3):
                for j in range(3): ax.text(j, i, f"{q[i, j]:.2f}\n({m[i, j]})", ha="center", va="center", fontsize=8, color="white" if q[i, j] > .55 else INK)
            ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels([x.capitalize() for x in CLS[t]]); ax.set_yticklabels([x.capitalize() for x in CLS[t]] if c == 0 else [])
            ax.set_title({"new_ensemble": "XLM-R large ensemble", "retained_llm2": "Retained corpus scorer", "retained_frozen": "Retained frozen checkpoint"}[k], fontsize=9); ax.spines[:].set_visible(False)
            if c == 0: ax.set_ylabel(f"{t.capitalize()}: reference label")
            if r == 1: ax.set_xlabel("Predicted label")
    fig.tight_layout(); save(fig, f"{pre}2_{which}_confusion")
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.7))
    for ax, t in zip(axs, CLS):
        ax.plot([.3, 1], [.3, 1], color=GRAY, lw=1, ls="--", label="Perfect calibration"); s = fsub(t, main)
        for k in order[:3]:
            d = CAL[(CAL.task == t) & (CAL.reference == ref) & (CAL.subset == main) & (CAL.model == k) & (CAL.n >= 5)]; ax.plot(d.conf, d.acc, "o-", color=COL[k], ms=4, label=f"{MODEL[k]}"); 
        ax.set_xlabel("Mean confidence"); ax.set_ylabel("Accuracy"); ax.set_title(f"{t.capitalize()}", loc="left"); ax.set_ylim(0, 1.03); ax.set_xlim(.3, 1.02)
    fig.tight_layout(); legend_below(fig, axs[0], 2); save(fig, f"{pre}3_{which}_calibration")
    subs = [s for s in M[(M.reference == ref)].subset.unique()]
    nm = {"all_400": "All 400", "rows_0_249": "Rows 0–249", "rows_250_399": "Rows 250–399", "all_1206": "All 1,206", "passes_agreed": "Passes\nagreed", "random_200": "Random\nstratum", "relabelled_test_turns": "Relabelled\nturns"}
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
    for ax, t in zip(axs, CLS):
        x = np.arange(len(subs))
        for i, k in enumerate(order[:3]):
            v = [fsub(t, s).loc[k, "macro_f1"] for s in subs]; e = [[max(0, fsub(t, s).loc[k, "macro_f1"] - fsub(t, s).loc[k, "macro_f1_episode_lo"]) for s in subs], [max(0, fsub(t, s).loc[k, "macro_f1_episode_hi"] - fsub(t, s).loc[k, "macro_f1"]) for s in subs]]
            ax.bar(x + (i - 1) * .27, v, .25, color=COL[k], yerr=e, error_kw=dict(lw=1, capsize=2), label=MODEL[k])
        ax.set_xticks(x); ax.set_xticklabels([nm[s] for s in subs]); ax.set_ylabel("Macro-F1 (95% CI, episode clusters)"); ax.set_title(t.capitalize(), loc="left"); ax.set_ylim(0, 1.02); ax.grid(axis="x", visible=False)
    fig.tight_layout(); legend_below(fig, axs[0], 3); save(fig, f"{pre}4_{which}_subsets")
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 2.8), sharey=True)
    for ax, t in zip(axs, CLS):
        d = PR[(PR.task == t) & (PR.reference == ref) & (PR.subset == main) & (PR.b != "majority_class")].set_index("b"); y_ = 0; ticks = []
        for met, l in (("acc", "Accuracy"), ("macro_f1", "Macro-F1"), ("kappa", "Cohen's κ")):
            for k in ("retained_llm2", "retained_frozen"):
                v = d.loc[k, f"d_{met}"]; ax.errorbar(v, -y_, xerr=[[max(v - d.loc[k, f"d_{met}_host_lo"], 0)], [max(d.loc[k, f"d_{met}_host_hi"] - v, 0)]], fmt="o", color=COL[k], capsize=3, label=f"vs {MODEL[k].lower()}" if met == "acc" else None); ticks.append((-y_, l)); y_ += 1
        ax.axvline(0, color=INK, lw=.8); ax.set_yticks([p for p, _ in ticks]); ax.set_yticklabels([l for _, l in ticks]); ax.set_xlabel("New ensemble − retained (95% CI, host clusters)"); ax.set_title(t.capitalize(), loc="left"); ax.grid(axis="y", visible=False)
    fig.tight_layout(); legend_below(fig, axs[0], 2); save(fig, f"{pre}5_{which}_paired_differences")


def summary():
    """macro-F1 and kappa by reference-label source; consolidated table"""
    D = pd.read_csv(f"{V}/eval/dev_configs.csv").set_index("config"); g = pd.read_csv(f"{V}/eval_gold_final/metrics.csv"); b = pd.read_csv(f"{V}/eval_bench_final/metrics.csv")
    src = [("Human labels\n(400)", g, "human", "all_400"), ("Original LLM labels\n(806)", b, "original", "relabelled_test_turns"), ("Revised LLM labels\n(same 806)", b, "revised", "relabelled_test_turns"), ("Revised LLM labels\n(1,206)", b, "revised", "all_1206")]
    for met, lab in (("macro_f1", "Macro-F1"), ("kappa", "Cohen's κ")):
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
        for ax, t in zip(axs, CLS):
            x = np.arange(len(src))
            for i, k in enumerate(list(MODEL)[:3]):
                v, e = [], [[], []]
                for _, m, r, s in src:
                    q = m[(m.task == t) & (m.reference == r) & (m.subset == s) & (m.model == k)].iloc[0]; v.append(q[met]); e[0].append(max(0, q[met] - q[f"{met}_episode_lo"])); e[1].append(max(0, q[f"{met}_episode_hi"] - q[met]))
                ax.bar(x + (i - 1) * .27, v, .25, color=COL[k], label=MODEL[k], yerr=e, error_kw=dict(lw=1, capsize=2))
            ax.axhline(0, color=INK, lw=.6); ax.set_xticks(x); ax.set_xticklabels([s[0] for s in src], fontsize=7.5); ax.set_title(t.capitalize(), loc="left"); ax.set_ylabel(f"{lab} (95% CI, episode clusters)"); ax.grid(axis="x", visible=False)
        fig.tight_layout(); legend_below(fig, axs[0], 3); save(fig, f"fig30_reference_source_{met}")
    rows = []
    for t in CLS:
        for k, c in (("new_ensemble", f"L_T5k_{t}"), ("retained_llm2", f"retained_llm2_{t}")):
            if c in D.index: rows.append(dict(task=t, model=MODEL[k], evaluation="development (revised LLM, 1,000)", accuracy=D.loc[c, "ens_acc"], macro_f1=D.loc[c, "ens_macro_f1"], balanced_accuracy=D.loc[c, "ens_bal_acc"], kappa=D.loc[c, "ens_kappa"], log_loss=D.loc[c, "ens_log_loss"], ece=D.loc[c, "ens_ece"], **{f"F1_c{i}": D.loc[c, f"ens_F1_{x}"] for i, x in enumerate(CLS[t])}))
        for l, m, r, s in src:
            for k in MODEL:
                q = m[(m.task == t) & (m.reference == r) & (m.subset == s) & (m.model == k)].iloc[0]
                rows.append(dict(task=t, model=MODEL[k], evaluation=l.replace("\n", " "), **{z: q[z] for z in ("accuracy", "macro_f1", "balanced_accuracy", "kappa", "log_loss", "ece")}, **{f"F1_c{i}": q[f"F1_{x}"] for i, x in enumerate(CLS[t])}))
    pd.DataFrame(rows).to_csv(f"{V}/final_model_comparison.csv", index=False)


if __name__ == "__main__":
    os.makedirs(F, exist_ok=True)
    {"data": data, "dev": dev, "gold": lambda: final("gold"), "bench": lambda: final("bench"), "summary": summary}[sys.argv[1]]()
