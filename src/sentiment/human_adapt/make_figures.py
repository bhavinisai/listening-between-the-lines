#!/usr/bin/env python3
"""
Figures for the CPU human-adaptation experiments (300 dpi PNG; title, legend and axis labels
only; caveats go in captions). Reads results/sentiment/human_adapt/{adapt,analysis}; writes
results/sentiment/human_adapt/figures/ and refuses to overwrite.

fig01 performance comparison   fig02 per-class P/R/F1     fig03 confusion matrices
fig04 reliability diagrams     fig05 human vs LLM labels  fig06 host-fold variability
fig07 predicted class distributions
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

H = os.environ.get("HUMAN_ADAPT_DIR", "results/sentiment/human_adapt")  # override only for smoke tests
A, AN = f"{H}/adapt", f"{H}/analysis"
FIG = os.environ.get("FIG_DIR", f"{H}/figures")   # revised set: FIG_DIR=.../figures_rev1 (layout fixes only)
V = ["negative", "neutral", "positive"]
C1, C2, C3, C4, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#666666"
CK = {"valence_1783_seed2": ("Selected checkpoint", C1), "llm2_valence": ("Corpus scorer", C2)}
METH = {"S0": "As is", "S1a": "Prior correction (fixed)", "S1b": "Prior correction (tuned)",
        "S2a": "Temperature scaling", "S2b": "Vector scaling", "S4a": "Logistic regression on representations",
        "S6a": "Temperature + prior correction", "S6b": "Logistic regression + model scores"}
BASE = {"baseline_majority": "Majority class", "baseline_zeroshot_cardiff_xlmr_multi": "Zero-shot model",
        "baseline_first_llm_cardiff": "First LLM-trained model", "baseline_llm2_seed0_trainonly": "LLM-trained model, seed 0"}
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "figure.facecolor": "white"})


def label(n):
    if n in BASE:
        return BASE[n]
    ck, m = n.split("__")
    return f"{CK[ck][0]}: {METH[m]}"


def save(fig, name):
    p = f"{FIG}/{name}.png"
    if os.path.exists(p):
        raise SystemExit(f"refusing to overwrite {p}")
    fig.savefig(p, facecolor="white"); plt.close(fig); print("wrote", p)


def color(n):
    return GRAY if n in BASE else CK[n.split("__")[0]][1]


def main():
    os.makedirs(FIG, exist_ok=True)
    met = pd.read_csv(f"{AN}/metrics.csv", index_col=0)
    ci = pd.read_csv(f"{AN}/metric_ci.csv")
    pf = pd.read_csv(f"{AN}/per_fold.csv")
    lm = pd.read_csv(f"{AN}/llm_label_metrics.csv")
    order = list(BASE) + [f"{c}__{m}" for c in CK for m in METH]
    order = [n for n in order if n in met.index]
    best = {c: met.loc[[f"{c}__{m}" for m in METH if f"{c}__{m}" in met.index], "macro_f1"].idxmax() for c in CK}

    # fig01: macro-F1 and accuracy with host-cluster CIs
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 5.2), sharey=True)
    yy = np.arange(len(order))
    for ax, m, t in [(axes[0], "macro_f1", "Macro-F1"), (axes[1], "accuracy", "Accuracy")]:
        c = ci[(ci.cluster == "host") & (ci.metric == m)].set_index("model").loc[order]
        ax.errorbar(c.value, yy, xerr=[c.value - c.lo, c.hi - c.value], fmt="none", ecolor="#999999", lw=1, capsize=2)
        ax.scatter(c.value, yy, c=[color(n) for n in order], s=30, zorder=3)
        ax.axvline(met.loc["baseline_majority", m], color=GRAY, ls="--", lw=0.9)
        ax.set_title(t); ax.set_xlabel(f"{t} (95% host-bootstrap CI)")
    axes[0].set_yticks(yy, [label(n) for n in order]); axes[0].invert_yaxis()
    hs = [plt.Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in
          [("Baselines", GRAY), (CK["valence_1783_seed2"][0], C1), (CK["llm2_valence"][0], C2)]]
    hs.append(plt.Line2D([], [], ls="--", color=GRAY, label="Majority class"))
    fig.legend(handles=hs, loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.04))
    fig.suptitle("Valence performance on human labels (cross-validated)", y=1.0, fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); save(fig, "fig01_performance_comparison")

    # fig02: per-class P/R/F1 for key models
    key = ["baseline_zeroshot_cardiff_xlmr_multi", "baseline_llm2_seed0_trainonly",
           "valence_1783_seed2__S0", best["valence_1783_seed2"], "llm2_valence__S0", best["llm2_valence"]]
    key = list(dict.fromkeys(key))
    cols = [GRAY, "#999999", C1, "#84b9f3", C2, "#f9b48f"][:len(key)]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.2), sharey=True)
    w = 0.8 / len(key)
    for ax, cl in zip(axes, V):
        for i, n in enumerate(key):
            ax.bar(np.arange(3) + (i - len(key) / 2 + 0.5) * w, [met.loc[n, f"{cl}_{s}"] for s in "PRF"[:2]] +
                   [met.loc[n, f"{cl}_F1"]], w, color=cols[i], label=label(n))
        ax.set_xticks(range(3), ["Precision", "Recall", "F1"]); ax.set_title(cl.capitalize()); ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Score on human labels")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12), fontsize=7.5)
    fig.suptitle("Per-class precision, recall and F1", y=1.02, fontsize=11); fig.tight_layout(); save(fig, "fig02_per_class_prf")

    # fig03: confusion matrices (row-normalised)
    shown = ["valence_1783_seed2__S0", best["valence_1783_seed2"], "llm2_valence__S0", best["llm2_valence"]]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.0))
    for ax, n in zip(axes, shown):
        d = pd.read_csv(f"{A}/oof_{n}.csv")
        yt = d.label.map({v: i for i, v in enumerate(V)}).values; yp = d[["p0", "p1", "p2"]].values.argmax(1)
        cm = np.zeros((3, 3))
        for a, b in zip(yt, yp):
            cm[a, b] += 1
        r = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(r, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{r[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=7,
                        color="white" if r[i, j] > 0.55 else "#191919")
        ax.set_xticks(range(3), [v.capitalize() for v in V], fontsize=7); ax.set_yticks(range(3), [v.capitalize() for v in V], fontsize=7)
        ax.set_title(label(n).replace(": ", "\n"), fontsize=8); ax.grid(False); ax.set_xlabel("Predicted", fontsize=7.5)
    axes[0].set_ylabel("Human label", fontsize=7.5)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Share of human label")
    fig.suptitle("Confusion matrices on human labels", y=1.06, fontsize=11); save(fig, "fig03_confusion_matrices")

    # fig04: reliability diagrams
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.5), sharey=True)
    for ax, ck in zip(axes, CK):
        for m, c in zip(["S0", "S2a", "S2b", "S4a"], [GRAY, C1, C2, C3]):
            d = pd.read_csv(f"{A}/oof_{ck}__{m}.csv")
            p = d[["p0", "p1", "p2"]].values; yt = d.label.map({v: i for i, v in enumerate(V)}).values
            conf, ok = p.max(1), p.argmax(1) == yt
            edges = np.linspace(0, 1, 11); xs, ys = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                mm = (conf > lo) & (conf <= hi)
                if mm.sum() >= 5:
                    xs.append(conf[mm].mean()); ys.append(ok[mm].mean())
            ax.plot(xs, ys, "o-", color=c, ms=4, lw=1.3, label=f"{METH[m]} (ECE {met.loc[f'{ck}__{m}', 'ece']:.2f})")
        ax.plot([0, 1], [0, 1], color="#191919", lw=0.8, ls=":")
        ax.set_xlim(0.3, 1); ax.set_ylim(0, 1); ax.set_title(CK[ck][0]); ax.set_xlabel("Mean confidence")
        ax.legend(fontsize=6.5, loc="lower right")
    axes[0].set_ylabel("Accuracy on human labels")
    fig.suptitle("Calibration reliability (bins with at least 5 turns)", y=1.02, fontsize=11); fig.tight_layout()
    save(fig, "fig04_reliability_diagrams")

    # fig05: human vs LLM-label performance
    t = lm[lm.set == "llmtest"].set_index("model")
    # color = checkpoint, marker = method; no point labels (they overlap); legend explains both
    mk = {"S0": "o", "S1a": "v", "S1b": "^", "S2a": "D", "S2b": "X", "S4a": "s", "S6a": "P", "S6b": "*"}
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for n in order:
        if n in t.index:
            m = mk[n.split("__")[1]] if "__" in n else "h"
            ax.scatter(t.loc[n, "macro_f1"], met.loc[n, "macro_f1"], color=color(n), marker=m, s=46, zorder=3,
                       edgecolor="white", linewidth=0.6, alpha=0.9)
    h1 = [plt.Line2D([], [], marker="o", ls="", color=c, label=l) for l, c in
          [(CK["valence_1783_seed2"][0], C1), (CK["llm2_valence"][0], C2), ("LLM-trained model, seed 0", GRAY)]]
    h2 = [plt.Line2D([], [], marker=v, ls="", color="#444444", label=METH[k]) for k, v in mk.items()]
    leg = ax.legend(handles=h1, loc="upper left", fontsize=7, title="Model", title_fontsize=7.5)
    ax.add_artist(leg)
    ax.legend(handles=h2, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, title="Adaptation", title_fontsize=7.5)
    ax.set_xlabel("Macro-F1 on LLM-majority test labels"); ax.set_ylabel("Macro-F1 on human labels (cross-validated)")
    ax.set_title("Agreement with human versus LLM labels"); save(fig, "fig05_human_vs_llm")

    # fig06: per-fold variability
    show = ["baseline_zeroshot_cardiff_xlmr_multi", "valence_1783_seed2__S0", best["valence_1783_seed2"],
            "llm2_valence__S0", best["llm2_valence"]]
    show = list(dict.fromkeys(show))
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    fl = pf[pf.model == show[0]].sort_values("fold")
    for i, n in enumerate(show):
        d = pf[pf.model == n].sort_values("fold")
        ax.plot(d.fold + (i - 2) * 0.08, d.macro_f1, "o-" if "__" in n else "s--", color=[GRAY, C1, "#84b9f3", C2, "#f9b48f"][i],
                ms=5, lw=1, label=label(n))
    ax.set_xticks(range(5), [f"{h.split(',')[0][:18]}{'…' if ',' in h else ''}\n(n={k})" for h, k in zip(fl.hosts, fl.n_turns)], fontsize=7)
    ax.set_ylabel("Macro-F1 on human labels"); ax.set_ylim(0, 1); ax.legend(fontsize=7, ncol=2, loc="lower left")
    ax.set_title("Variability across host folds"); save(fig, "fig06_host_fold_variability")

    # fig07: predicted class distributions (gold, out-of-fold) vs human labels
    rows = ["human"] + show
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    yv = np.arange(len(rows))
    hum = pd.read_csv(f"{A}/oof_{show[0]}.csv").label.value_counts(normalize=True).reindex(V).values
    shares = [hum] + [met.loc[n, [f"pred_share_{v}" for v in V]].values for n in show]
    left = np.zeros(len(rows))
    for j, (v, c) in enumerate(zip(V, ["#ec4647", "#c8c8c8", "#00b894"])):
        vals = np.array([s[j] for s in shares])
        ax.barh(yv, vals, left=left, color=c, height=0.6, label=v.capitalize(), edgecolor="white", linewidth=1)
        left += vals
    ax.set_yticks(yv, ["Human labels"] + [label(n) for n in show], fontsize=7.5); ax.invert_yaxis()
    ax.set_xlabel("Share of gold turns"); ax.set_xlim(0, 1); ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.38))
    ax.set_title("Predicted valence distribution on the human-labeled sample"); ax.grid(axis="y", visible=False)
    save(fig, "fig07_predicted_distribution")


if __name__ == "__main__":
    main()
