#!/usr/bin/env python3
"""
Enrichment v1: report figures (300 dpi PNG, paper style: sentence-case title,
legend, axis labels; caveats belong in captions, not in the figure).

Reads saved results only (no training). Writes
results/question_type_v2/enrichment_v1/figures/ and refuses to overwrite.

    --part labeling   fig01 retrieval yield, fig02 class distribution, fig03 agreement
    --part models     fig04 accuracy / macro-F1, fig05 per-class F1, fig06 seed and fold
                      variability, fig07 confusion matrices, fig08 paired differences,
                      fig09 per-host macro-F1   (needs analysis/ from analyze_b0_b2.py)
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

D = "results/question_type_v2"
E = os.environ.get("ENRICH_DIR", f"{D}/enrichment_v1")  # override only for smoke tests
FIG = f"{E}/figures"
A = f"{E}/analysis"
LABELS = ["closed", "open", "leading", "personal", "professional", "challenge"]
CLS = [l.capitalize() for l in LABELS]
C1, C2, C3, GRAY = "#257de0", "#f47230", "#00b894", "#666666"
EXP_NAME = {"B0": "Baseline", "B1": "Enriched", "B2": "Enriched + early stopping"}
EXP_COL = {"B0": C1, "B1": C2, "B2": C3}
EXP_MK = {"B0": "o", "B1": "s", "B2": "D"}
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.labelsize": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                     "xtick.color": "#444444", "ytick.color": "#444444", "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "figure.facecolor": "white", "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, name):
    path = f"{FIG}/{name}.png"
    if os.path.exists(path):
        raise SystemExit(f"refusing to overwrite {path}")
    fig.savefig(path, facecolor="white"); plt.close(fig); print("wrote", path)


SIG_NAME = {"proto": "Prototype similarity", "score": "Combined ranking", "combo": "Combined ranking",
            "v1": "Earlier classifier confidence", "lex": "Lexical cues", "knn": "Nearest labeled neighbors"}


def labeling():
    ys = pd.read_csv(f"{E}/yield_by_stratum.csv")
    pil = pd.read_csv(f"{D}/enrichment_pilot/pilot_yield_by_stratum.csv")

    # fig01: professional yield by signal (pilot vs full batch), challenge yield (pilot)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 3.4), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.9})
    order = ["proto", "combo", "v1", "lex", "knn"]
    p = ys[(ys.source == "pilot") & ys.stratum.str.match(r"professional_\w+_top$")].copy()
    p["sig"] = p.stratum.str.extract(r"professional_(\w+?)_top")[0]
    f_ = ys[ys.source == "full"].copy()
    f_ = f_[f_.stratum.str.contains("rank1-400")]
    f_["sig"] = f_.stratum.str.split("_").str[0].replace({"score": "combo"})
    ypos = np.arange(len(order))
    for df, off, col, mk, lab in [(p, -0.14, C1, "o", "Pilot (25 per signal)"), (f_, 0.14, C2, "s", "Full batch")]:
        d = df.set_index("sig").reindex(order)
        ok = d.yield_.notna().values
        a1.errorbar(d.yield_[ok], ypos[ok] + off, xerr=[(d.yield_ - d.ci_lo)[ok], (d.ci_hi - d.yield_)[ok]],
                    fmt=mk, color=col, ms=6, capsize=2, lw=1.2, label=lab)
    rc = ys[(ys.source == "pilot") & (ys.stratum == "control_random")].iloc[0]
    a1.axvline(rc.yield_, color=GRAY, ls="--", lw=1, label="Random sample (pilot)")
    a1.set_yticks(ypos, [SIG_NAME[s] for s in order]); a1.invert_yaxis()
    a1.set_xlabel("Share confirmed professional (95% CI)"); a1.set_xlim(-0.03, 0.8)
    a1.set_title("Professional questions")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=7.5)
    c = pil[(pil.class_ == "challenge") & (pil.target.isin(["challenge", "none"]))].copy()
    c["sig"] = c.stratum.str.extract(r"challenge_(\w+?)_(?:top|mid)")[0].fillna("random")
    c = c[c.stratum.str.endswith("_top") | (c.stratum == "control_random")]
    order2 = ["proto", "combo", "v1", "lex", "knn", "random"]
    d = c.set_index("sig").reindex(order2)
    a2.errorbar(d.yield_, np.arange(len(order2)), xerr=[d.yield_ - d.ci_lo, d.ci_hi - d.yield_], fmt="o",
                color=C1, ms=6, capsize=2, lw=1.2)
    a2.set_yticks(np.arange(len(order2)), [SIG_NAME.get(s, "Random sample") for s in order2]); a2.invert_yaxis()
    a2.set_xlabel("Share confirmed challenge (95% CI)"); a2.set_xlim(-0.015, 0.4); a2.set_title("Challenge questions (pilot)")
    fig.suptitle("Candidate retrieval yield by signal", fontsize=11, y=1.02)
    save(fig, "fig01_retrieval_yield")

    # fig02: class distribution before / after
    cd = pd.read_csv(f"{E}/class_distribution.csv", index_col=0).reindex(LABELS)
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    x = np.arange(6); w = 0.38
    b1 = ax.bar(x - w / 2, cd.original_dev, w, color=C1, label="Original training data")
    b2 = ax.bar(x + w / 2, cd.enriched_total, w, color=C2, label="After enrichment")
    for b, v in zip(b2, cd.enrichment_added):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 12, f"+{v}", ha="center", fontsize=7.5, color="#444444")
    ax.set_xticks(x, CLS); ax.set_ylabel("Labeled questions"); ax.legend(loc="upper right")
    ax.set_title("Training class distribution before and after enrichment"); ax.grid(axis="x", visible=False)
    save(fig, "fig02_class_distribution")

    # fig03: agreement
    ag = pd.read_csv(f"{E}/agreement_by_class.csv")
    rep = json.load(open(f"{E}/labeling_report.json"))
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(9.2, 3.1), gridspec_kw={"width_ratios": [1.3, 1.3, 1], "wspace": 0.55})
    for i, (s, col, mk, lab) in enumerate([("pilot (A vs B)", C1, "o", "Pilot batch"), ("new (A vs B)", C2, "s", "Full batch")]):
        d = ag[ag.set == s].set_index("cls").reindex(LABELS)
        a1.plot(d.agree_when_either, x + (i - 0.5) * 0.2, mk, color=col, ms=6, label=lab, ls="none")
    a1.set_yticks(x, CLS); a1.invert_yaxis(); a1.set_xlim(0.5, 1.02)
    a1.set_xlabel("Agreement between passes"); a1.set_title("Between labeling passes")
    a1.legend(loc="lower left", fontsize=7.5)
    pc = rep["ref"]["per_class_resolved_vs_orig"]
    a2.barh(x, [pc[l] for l in LABELS], color=C1, height=0.55)
    a2.set_yticks(x, CLS); a2.invert_yaxis(); a2.set_xlim(0, 1)
    a2.set_xlabel("Share matching original label"); a2.set_title("Hidden reference questions")
    a2.grid(axis="y", visible=False)
    qd = rep["qc"]["resolved_dist"]
    keys = ["professional", "personal", "open", "closed", "challenge"]
    a3.bar(np.arange(len(keys)), [qd.get(k, 0) for k in keys], color=[C2] + [GRAY] * 4, width=0.6)
    a3.set_xticks(np.arange(len(keys)), [k.capitalize() for k in keys], rotation=35, ha="right")
    a3.set_ylabel("Questions"); a3.set_title("Re-check of single-pass\nprofessional labels"); a3.grid(axis="x", visible=False)
    fig.suptitle("Labeling consistency", fontsize=11, y=1.1)
    save(fig, "fig03_labeling_agreement")


def models():
    ps = pd.read_csv(f"{A}/per_seed.csv"); se = pd.read_csv(f"{A}/summary_seed_ensemble.csv", index_col=0)
    pf = pd.read_csv(f"{A}/per_fold.csv"); pdf = pd.read_csv(f"{A}/paired_differences.csv")
    ph = pd.read_csv(f"{A}/per_host.csv")
    exps = ["B0", "B1", "B2"]

    # fig04: accuracy and macro-F1
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=False)
    for ax, m, t in [(axes[0], "macro_f1", "Macro-F1"), (axes[1], "accuracy", "Accuracy")]:
        for i, e in enumerate(exps):
            v = ps[ps.exp == e][m].values
            ax.scatter(np.full(3, i) - 0.12, v, color=EXP_COL[e], marker=EXP_MK[e], s=28, zorder=3,
                       label="Single seeds" if i == 0 else None)
            ax.errorbar(i - 0.12, v.mean(), yerr=v.std(ddof=1), fmt="_", color="#191919", ms=14, capsize=3, zorder=4,
                        label="Mean ± SD over seeds" if i == 0 else None)
            ax.scatter(i + 0.14, se.loc[f"{e} seed-ensemble", m], color=EXP_COL[e], marker="*", s=90, zorder=3,
                       edgecolor="#191919", linewidth=0.5, label="Seed ensemble" if i == 0 else None)
        ax.axhline(se.loc["E1", m], color=GRAY, ls="--", lw=1, label="Previous best single model")
        ax.axhline(se.loc["E1+E5", m], color=GRAY, ls=":", lw=1.2, label="Previous two-model ensemble")
        ax.set_xticks(range(3), [EXP_NAME[e].replace(" + ", "\n+ ") for e in exps]); ax.set_title(t)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Score (cross-validation)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12), fontsize=7.5)
    fig.suptitle("Cross-validated accuracy and macro-F1", fontsize=11, y=1.02)
    fig.tight_layout(); save(fig, "fig04_accuracy_macro_f1")

    # fig05: per-class F1 (mean over seeds +- SD)
    fig, ax = plt.subplots(figsize=(7.0, 3.0)); x = np.arange(6); w = 0.26
    for i, e in enumerate(exps):
        d = ps[ps.exp == e]
        ax.bar(x + (i - 1) * w, [d[f"{l}_F1"].mean() for l in LABELS], w, yerr=[d[f"{l}_F1"].std(ddof=1) for l in LABELS],
               color=EXP_COL[e], label=EXP_NAME[e], capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(x, CLS); ax.set_ylabel("F1 (mean ± SD over seeds)"); ax.set_ylim(0, 1)
    ax.legend(ncol=3, loc="upper right", fontsize=7.5); ax.grid(axis="x", visible=False)
    ax.set_title("Per-class F1"); save(fig, "fig05_per_class_f1")

    # fig06: seed and fold variability
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    fn = {0: "Fold 1", 1: "Fold 2", 2: "Fold 3", 3: "Fold 4", 4: "Fold 5"}
    for i, e in enumerate(exps):
        d = pf[pf.exp == e].sort_values("fold")
        for s in [42, 43, 44]:
            ax.plot(d.fold + (i - 1) * 0.18, d[f"seed{s}"], EXP_MK[e], color=EXP_COL[e], ms=5, alpha=0.85,
                    label=EXP_NAME[e] if s == 42 else None)
    ax.set_xticks(range(5), [f"{fn[f]}\n(n={int(pf[(pf.exp == 'B0') & (pf.fold == f)].n.iloc[0])})" for f in range(5)])
    ax.set_ylabel("Macro-F1 (one point per seed)"); ax.legend(ncol=3, fontsize=7.5, loc="lower left")
    ax.set_title("Seed and fold variability"); ax.grid(axis="x", visible=False)
    save(fig, "fig06_seed_fold_variability")

    # fig07: confusion matrices (seed ensemble, row-normalized)
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3))
    for ax, e in zip(axes, exps):
        cm = pd.read_csv(f"{A}/confusion_{e}_ensemble.csv", index_col=0).values
        r = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(r, cmap="Blues", vmin=0, vmax=1)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{r[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if r[i, j] > 0.55 else "#191919")
        ax.set_xticks(range(6), CLS, rotation=40, ha="right", fontsize=7); ax.set_yticks(range(6), CLS, fontsize=7)
        ax.set_title(EXP_NAME[e], fontsize=9.5); ax.grid(False); ax.set_xlabel("Predicted label", fontsize=8)
    axes[0].set_ylabel("True label", fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Share of true label")
    fig.suptitle("Confusion matrices (seed ensemble, row-normalized)", fontsize=11, y=1.04)
    save(fig, "fig07_confusion_matrices")

    # fig08: paired differences (host bootstrap CI)
    comps = ["B1 - B0", "B2 - B1", "B2 - B0", "B1 - E1", "B2 - E1"]
    cname = {"B1 - B0": "Enriched − baseline", "B2 - B1": "Early stopping − enriched",
             "B2 - B0": "Enriched + early stopping − baseline", "B1 - E1": "Enriched − previous best",
             "B2 - E1": "Enriched + early stopping − previous best"}
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.9), sharey=True)
    for ax, m, t in zip(axes, ["macro_f1", "professional_f1", "challenge_f1"], ["Macro-F1", "Professional F1", "Challenge F1"]):
        d = pdf[(pdf.metric == m) & pdf.comparison.isin(comps)].set_index("comparison").loc[comps]
        yy = np.arange(len(comps))
        ax.errorbar(d["diff"], yy, xerr=[d["diff"] - d.ci_lo, d.ci_hi - d["diff"]], fmt="o", color=C1, capsize=2, ms=5)
        ax.axvline(0, color="#191919", lw=0.8); ax.axvline(0.02, color=GRAY, ls=":", lw=1)
        ax.set_title(t); ax.set_xlabel("Difference (95% host-bootstrap CI)")
    axes[0].set_yticks(yy, [cname[c] for c in comps]); axes[0].invert_yaxis()
    fig.suptitle("Paired differences in cross-validation", fontsize=11, y=1.03)
    fig.tight_layout(); save(fig, "fig08_paired_differences")

    # fig09: per-host macro-F1
    ph = ph.sort_values("n", ascending=False)
    fig, ax = plt.subplots(figsize=(7.0, 3.0)); x = np.arange(len(ph)); w = 0.26
    for i, e in enumerate(exps):
        ax.bar(x + (i - 1) * w, ph[f"{e}_macro_f1"], w, color=EXP_COL[e], label=EXP_NAME[e])
    ax.set_xticks(x, [f"{h}\n(n={n})" for h, n in zip(ph.host.str.replace(" (pooled)", "", regex=False), ph.n)], fontsize=7)
    ax.set_ylabel("Macro-F1 (mean over seeds)"); ax.set_ylim(0, 1); ax.legend(ncol=3, fontsize=7.5, loc="upper right")
    ax.set_title("Macro-F1 by host"); ax.grid(axis="x", visible=False)
    save(fig, "fig09_per_host_macro_f1")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", choices=["labeling", "models"], required=True)
    os.makedirs(FIG, exist_ok=True)
    labeling() if ap.parse_args().part == "labeling" else models()
