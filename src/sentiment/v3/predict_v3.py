#!/usr/bin/env python3
"""
Score saved v3 checkpoints on a named evaluation set (GPU or CPU). Used only for pre-registered
candidates after model selection on DEV.

  python predict_v3.py --set gold  --runs L_T5k_valence_s0 L_T5k_valence_s1 ... --out results/sentiment/v3/eval/gold_<name>.csv
  sets: gold (400 human-labeled turns; reused development data), bench (sealed revised-label benchmark),
        llmtest (sealed original LLM test set) -- bench/llmtest require --unseal (user approval).
Context for context-aware runs is taken from each run's config.json.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEV = "cuda" if torch.cuda.is_available() else "cpu"
R = "results/sentiment/v3/runs"


def load_set(name):
    if name == "gold":
        g = pd.read_csv("results/sentiment/gold_sheet_labeled.csv")
        g["prev_text"] = g.prev_text.fillna("").astype(str).str.split().str[-100:].str.join(" ")
        return g.rename(columns={"gold_id": "item_id"})
    if name == "bench":
        return pd.concat([pd.read_csv(f"results/sentiment/v3/large/datasets/bench_{t}.csv") for t in ("valence",)])
    if name == "llmtest":
        t = pd.read_csv("results/sentiment/llm_ft2/labels_majority_split.csv")
        t = t[t.split == "test"].copy()
        t["prev_text"] = t.prev_text.fillna("").astype(str).str.split().str[-100:].str.join(" ")
        return t.rename(columns={"turn_id": "item_id"})
    raise ValueError(name)


@torch.no_grad()
def predict(ckpt, df, ctx, max_len):
    tok = AutoTokenizer.from_pretrained(ckpt)
    mdl = AutoModelForSequenceClassification.from_pretrained(ckpt).to(DEV).eval()
    out = np.zeros((len(df), 3), dtype=np.float32)
    order = np.argsort(df.text.astype(str).str.len().values)
    for i in range(0, len(df), 64):
        idx = order[i:i + 64]
        sub = df.iloc[idx]
        if ctx == "prev":
            e = tok(sub.text.astype(str).tolist(), sub.prev_text.fillna("").astype(str).tolist(), truncation="longest_first",
                    max_length=max_len, padding=True, return_tensors="pt")
        else:
            e = tok(sub.text.astype(str).tolist(), truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        e = {k: v.to(DEV) for k, v in e.items()}
        with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
            out[idx] = torch.softmax(mdl(**e).logits.float(), -1).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["gold", "bench", "llmtest"])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--unseal", action="store_true")
    a = ap.parse_args()
    if a.set != "gold":
        assert a.unseal, "sealed set: requires explicit --unseal after user approval"
    df = load_set(a.set)
    rows = []
    for r in a.runs:
        cfg = json.load(open(f"{R}/{r}/config.json"))
        p = predict(f"{R}/{r}/ckpt", df, cfg["context"], cfg["max_len"])
        rows.append(pd.DataFrame(p, columns=["p0", "p1", "p2"]).assign(item_id=df.item_id.values, run=r, task=cfg["task"]))
        print(r, "done", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    pd.concat(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
