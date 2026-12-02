#!/usr/bin/env python3
"""Opaque-ID annotation inputs for the 194 gold-heldout turns (no labels), same format as gold_dev."""
import os, pandas as pd
B = "results/sentiment/v3/gold_heldout"; os.makedirs(f"{B}/chunks_base", exist_ok=True)
g = pd.read_csv("results/sentiment/gold_sheet_labeled.csv").merge(pd.read_csv("results/sentiment/gold_dev_heldout_split.csv"), on="gold_id")
h = g[g.split == "heldout"].sample(frac=1, random_state=20261128).reset_index(drop=True)
h["item_id"] = [f"gh_{i:03d}" for i in range(1, len(h) + 1)]
h[["item_id", "gold_id"]].to_csv(f"{B}/key.csv", index=False)
for j, i in enumerate(range(0, len(h), 97)):
    h.iloc[i:i + 97][["item_id", "prev_text", "text"]].to_csv(f"{B}/chunks_base/chunk_{j:02d}.csv", index=False)
print(len(h))
