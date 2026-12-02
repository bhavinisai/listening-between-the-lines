#!/usr/bin/env python3
"""Pilot adjudication input: rows where the two blind passes disagree on valence or arousal.
The two candidate labels are shown in random order as label_x / label_y (no model identity)."""
import numpy as np, pandas as pd
B = "results/sentiment/v3/pilot"; rng = np.random.default_rng(11)
r = pd.read_csv(f"{B}/pilot_labels_resolved.csv")
d = r[~(r.val_agree & r.aro_agree)].copy()
sw = rng.random(len(d)) < 0.5
for t in ("valence", "arousal"):
    a, b = d[f"{t}_A"].values, d[f"{t}_B"].values
    d[f"{t}_x"], d[f"{t}_y"] = np.where(sw, b, a), np.where(sw, a, b)
d[["item_id", "prev_text", "text", "valence_x", "valence_y", "arousal_x", "arousal_y"]].to_csv(f"{B}/adjudication_input.csv", index=False)
print(len(d))
