#!/usr/bin/env python3
"""
S0: score existing checkpoints (no training) on the human gold sheet and the
LLM-majority test / validation sets, and save the classifier-head representation
used by S4a. CPU (Slurm job); nothing existing is modified.

Checkpoints and inputs (matching how each was trained):
    valence_1783_seed2  models/llm_scaling/valence_1783_seed2   text only, max_len 256
    llm2_valence        models/llm2_valence (corpus scorer)      text only, max_len 256
    arousal_5000_seed2  models/llm_scaling/arousal_5000_seed2   text + previous turn (last 100 words), exploratory
    llm2_arousal        models/llm2_arousal (corpus scorer)      text + previous turn (last 100 words), exploratory
Label order for all heads: valence (negative, neutral, positive); arousal (low, medium, high).

Caveats recorded with the outputs: llm2_* were trained on train + validation, so their
LLM-validation scores are in-sample; valence_1783_seed2's epoch was selected on that
validation set (optimistic). The LLM test set is clean for both.

Outputs (results/sentiment/human_adapt/s0/):
    probs_<ckpt>_<set>.csv   id, label, p0, p1, p2
    feat_<ckpt>_<set>.npy    head representation tanh(dense(h_<s>)), valence checkpoints only
    s0_log.json
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

S = "results/sentiment"
OUT = f"{S}/human_adapt/s0"
CKPT = {"valence_1783_seed2": ("models/llm_scaling/valence_1783_seed2", "valence", False),
        "llm2_valence": ("models/llm2_valence", "valence", False),
        "arousal_5000_seed2": ("models/llm_scaling/arousal_5000_seed2", "arousal", True),
        "llm2_arousal": ("models/llm2_arousal", "arousal", True)}
LAB = {"valence": ["negative", "neutral", "positive"], "arousal": ["low", "medium", "high"]}


def cap_prev(s, n=100):
    w = str(s).split() if isinstance(s, str) else []
    return " ".join(w[-n:])


def datasets(limit=None):
    g = pd.read_csv(f"{S}/gold_sheet_labeled.csv").rename(columns={"gold_id": "id"})
    lab = pd.read_csv(f"{S}/llm_ft2/labels_majority_split.csv").rename(columns={"turn_id": "id"})
    d = {"gold": g.assign(valence_label=g.valence, arousal_label=g.arousal)}
    for sp in ["test", "val"]:
        x = lab[lab.split == sp]
        d[f"llm{sp}"] = x.assign(valence_label=x.valence_maj, arousal_label=x.arousal_maj)
    for k in d:
        d[k] = d[k].assign(prev_text=d[k].prev_text.map(cap_prev)).reset_index(drop=True)
        if limit:
            d[k] = d[k].head(limit)
    return d


@torch.no_grad()
def score(tok, mdl, df, ctx, bs=32):
    order = np.argsort(df.text.astype(str).str.len().values)
    P, F = np.zeros((len(df), 3)), np.zeros((len(df), mdl.config.hidden_size))
    head = mdl.classifier
    for i in range(0, len(df), bs):
        idx = order[i:i + bs]
        x = df.iloc[idx]
        if ctx:
            enc = tok(x.text.astype(str).tolist(), x.prev_text.astype(str).tolist(), truncation="longest_first",
                      max_length=256, padding=True, return_tensors="pt")
        else:
            enc = tok(x.text.astype(str).tolist(), truncation=True, max_length=256, padding=True, return_tensors="pt")
        h = mdl.roberta(**enc).last_hidden_state[:, 0, :]
        feat = torch.tanh(head.dense(h))
        logits = head.out_proj(feat)
        P[idx] = torch.softmax(logits, -1).numpy()
        F[idx] = feat.numpy()
    return P, F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="smoke test on the first N rows per set")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    data = datasets(a.limit)
    log = {"n": {k: len(v) for k, v in data.items()}, "threads": torch.get_num_threads(), "runs": []}
    for name, (path, task, ctx) in CKPT.items():
        tok = AutoTokenizer.from_pretrained(path)
        mdl = AutoModelForSequenceClassification.from_pretrained(path).eval()
        # Valence heads carry correct names. Arousal heads keep the base model's stale names
        # (negative/neutral/positive); their index order is low/medium/high by construction
        # (CLASSES in llm_pipeline.py / scaling_retrain.py map label -> index in that order).
        if task == "valence":
            assert [mdl.config.id2label[i] for i in range(3)] == LAB[task], (name, mdl.config.id2label)
        assert mdl.config.num_labels == 3
        for setn, df in data.items():
            y = df[f"{task}_label"]
            keep = y.notna().values
            t0 = time.time()
            P, F = score(tok, mdl, df[keep].reset_index(drop=True), ctx)
            out = pd.DataFrame({"id": df.id[keep].values, "label": y[keep].values})
            out[["p0", "p1", "p2"]] = P
            out.to_csv(f"{a.out}/probs_{name}_{setn}.csv", index=False)
            if task == "valence":
                np.save(f"{a.out}/feat_{name}_{setn}.npy", F.astype(np.float32))
            log["runs"].append(dict(ckpt=name, set=setn, n=int(keep.sum()), seconds=round(time.time() - t0, 1)))
            print(log["runs"][-1], flush=True)
        del mdl
    json.dump(log, open(f"{a.out}/s0_log.json", "w"), indent=2)


if __name__ == "__main__":
    main()
