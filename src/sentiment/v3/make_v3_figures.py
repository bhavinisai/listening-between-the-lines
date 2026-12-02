#!/usr/bin/env python3
"""Figures for sentiment v3 preparation (300 dpi, paper style: title, axes, legend only)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
B = "results/sentiment/v3"; O = f"{B}/figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
a = pd.read_csv(f"{B}/gold_dev/agreement_by_sheet_block.csv")
names = {"P3a_sonnet": "Revised, Sonnet", "P3a_opus": "Revised, Opus", "P3b_sonnet": "Revised + context, Sonnet",
         "P3b_opus": "Revised + context, Opus", "v1": "Earlier LLM labels", "S0": "Retained scorer"}
fig, ax = plt.subplots(figsize=(6.5, 3))
x = np.arange(len(names)); w = 0.38
for i, (blk, lab, c) in enumerate([("rows_0_249", "Sheet rows 0–249", "#3b6ea5"), ("rows_250_399", "Sheet rows 250–399", "#d08c3a")]):
    v = [a[(a.block == blk) & (a.source == s)].kappa.iloc[0] for s in names]
    ax.bar(x + (i - 0.5) * w, v, w, label=lab, color=c)
ax.axhline(0, color="k", lw=0.6); ax.set_xticks(x); ax.set_xticklabels(names.values(), rotation=25, ha="right")
ax.set_ylabel("Cohen's κ with human labels"); ax.set_title("Agreement with human valence labels by gold-sheet position (gold-dev half)")
ax.set_ylim(-0.05, 0.5); ax.legend(frameon=False, ncol=2, loc="upper center"); fig.savefig(f"{O}/fig01_gold_agreement_by_sheet_block.png"); plt.close(fig)
y = pd.read_csv(f"{B}/pilot/yield_and_agreement_by_stratum.csv").set_index("stratum")
st = ["random", "neg", "pos", "neu", "aro_high", "aro_low", "aro_med", "disagree", "relabel_old_unanimous", "relabel_old_split"]
lab = ["Random", "Likely negative", "Likely positive", "Likely neutral", "Likely high arousal", "Likely low arousal",
       "Likely medium arousal", "Scorer disagreement", "Relabel (unanimous)", "Relabel (split)"]
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.2), sharey=True)
yy = np.arange(len(st))
axs[0].barh(yy - 0.2, y.loc[st, "val_agree"], 0.4, label="Valence", color="#3b6ea5")
axs[0].barh(yy + 0.2, y.loc[st, "aro_agree"], 0.4, label="Arousal", color="#7aa36b")
axs[0].set_xlim(0.5, 1); axs[0].set_xlabel("Agreement between passes"); axs[0].set_title("Pass agreement"); axs[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
for col, c, l in [("final_negative", "#b5473a", "Negative"), ("final_low", "#8f7bb5", "Low arousal"), ("final_high", "#d08c3a", "High arousal")]:
    pass
axs[1].barh(yy - 0.27, y.loc[st, "final_negative"], 0.27, label="Negative", color="#b5473a")
axs[1].barh(yy, y.loc[st, "final_high"], 0.27, label="High arousal", color="#d08c3a")
axs[1].barh(yy + 0.27, y.loc[st, "final_low"], 0.27, label="Low arousal", color="#8f7bb5")
axs[1].set_xlabel("Share of final labels"); axs[1].set_title("Minority-class yield"); axs[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
axs[0].set_yticks(yy); axs[0].set_yticklabels(lab); axs[0].invert_yaxis()
fig.suptitle("Annotation pilot by sampling stratum (918 turns)", y=1.04); fig.savefig(f"{O}/fig02_pilot_agreement_and_yield.png"); plt.close(fig)
