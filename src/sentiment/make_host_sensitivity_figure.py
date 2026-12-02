#!/usr/bin/env python3
"""
Forest plot of the host-adjusted sensitivity analysis (300 dpi PNG). Reads
results/sentiment/dynamics_host_sensitivity/host_sensitivity.csv; writes
fig_host_sensitivity.png in the same folder (refuses to overwrite).
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

D = "results/sentiment/dynamics_host_sensitivity"
SC = {"llm2_final": "Retained scorer", "llm_first": "Earlier LLM-trained scorer",
      "gold_tuned": "Gold-tuned scorer", "zero_shot": "Zero-shot scorer"}
SPEC = {"A": ("Original (episode clusters)", "#666666", "o"), "B": ("Host fixed effects", "#257de0", "s"),
        "C": ("Host fixed effects, host clusters", "#f47230", "D")}
PANELS = [("guest_tone_guest_female", "Guest valence, female vs male guest", "Difference in mean valence", 0),
          ("mirroring_guest", "Guest mirroring of host tone,\nmale vs female host", "Difference in slope", 0),
          ("valence_drop", "Valence drop after a male\nvs female previous speaker", "Odds ratio", 1),
          ("recovery_host", "Recovery after a negative turn,\nhost vs guest responder", "Odds ratio", 1)]
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "figure.facecolor": "white"})


def main():
    out = f"{D}/fig_host_sensitivity_rev2.png"   # rev2: plain, uncrowded odds-ratio ticks (earlier renders kept)
    if os.path.exists(out):
        raise SystemExit("refusing to overwrite")
    h = pd.read_csv(f"{D}/host_sensitivity.csv")
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), sharey=True)
    y = np.arange(len(SC))
    for ax, (test, title, xl, null) in zip(axes, PANELS):
        for k, (sp, (lab, col, mk)) in enumerate(SPEC.items()):
            d = h[(h.test == test) & (h.spec == sp)].set_index("scorer").reindex(list(SC))
            ax.errorbar(d.effect, y + (k - 1) * 0.22, xerr=[d.effect - d.ci_lo, d.ci_hi - d.effect], fmt=mk, color=col,
                        ms=4.5, capsize=2, lw=1, label=lab)
        ax.axvline(null, color="#191919", lw=0.8)
        ax.set_title(title, fontsize=8.5); ax.set_xlabel(xl)
        if null == 1:
            ax.set_xscale("log")
            lo, hi = ax.get_xlim()
            cand = (0.8, 0.85, 0.9, 0.95, 1.0) if hi / lo < 1.6 else (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
            ticks = [t for t in cand if lo <= t <= hi]
            ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
            ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{t:g}" for t in ticks]))
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.tick_params(axis="x", labelsize=7)
    axes[0].set_yticks(y, list(SC.values())); axes[0].invert_yaxis()
    h1, l1 = axes[0].get_legend_handles_labels()
    fig.legend(h1, l1, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Sentiment dynamics findings across scorers and host adjustment (95% CI)", y=1.04, fontsize=10.5)
    fig.savefig(out, facecolor="white"); print("wrote", out)


if __name__ == "__main__":
    main()
