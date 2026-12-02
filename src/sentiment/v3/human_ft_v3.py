#!/usr/bin/env python3
"""
Sentiment v3, stage 2 (GPU; prepared, not yet run): human-label adaptation of an LLM-supervised
valence checkpoint with NESTED host-grouped cross-validation on the 400 human-gold turns.

Outer loop: the 5 frozen host-grouped folds of results/sentiment/human_adapt/gold_folds.csv.
For each outer fold k:
  inner loop over the remaining 4 folds (leave-one-fold-out) chooses the adaptation configuration
  from a small pre-declared grid (mode x lr x epochs), by pooled inner out-of-fold macro-F1;
  the chosen configuration is refit on all 4 training folds and predicts fold k once.
Outer-fold labels are never used for any choice. Output: pooled out-of-fold probabilities for the 400
turns, per-fold choices, and the grid's inner scores, for comparison with the retained scorer.

Modes: full (all layers), head (classifier only), top4 (top 4 encoder layers + head);
class weighting (n/(3*count))**0.5 always on (the gold set has 36 negatives).
"""
import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

VAL = ["negative", "neutral", "positive"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
GRID = dict(mode=["head", "top4", "full"], lr=[1e-5, 3e-5], epochs=[2, 4])


def enc(tok, df, ctx, max_len=256):
    if ctx == "prev":
        return tok(df.text.astype(str).tolist(), df.prev_text.fillna("").astype(str).tolist(), truncation="longest_first",
                   max_length=max_len, padding=True, return_tensors="pt")
    return tok(df.text.astype(str).tolist(), truncation=True, max_length=max_len, padding=True, return_tensors="pt")


def set_trainable(mdl, mode):
    base = getattr(mdl, mdl.base_model_prefix)
    for p in mdl.parameters():
        p.requires_grad = mode == "full"
    if mode in ("head", "top4"):
        for p in mdl.classifier.parameters():
            p.requires_grad = True
    if mode == "top4":
        for layer in base.encoder.layer[-4:]:
            for p in layer.parameters():
                p.requires_grad = True


def fit_predict(ckpt, tr, te, cfg, ctx, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    tok = AutoTokenizer.from_pretrained(ckpt)
    mdl = AutoModelForSequenceClassification.from_pretrained(ckpt).to(DEV)
    set_trainable(mdl, cfg["mode"])
    y = torch.tensor(tr.y.values, device=DEV)
    E = enc(tok, tr, ctx)
    cnt = np.bincount(tr.y, minlength=3)
    w = torch.tensor((len(tr) / (3 * np.maximum(cnt, 1))) ** 0.5, dtype=torch.float, device=DEV)
    bs = 16
    steps = cfg["epochs"] * int(np.ceil(len(tr) / bs))
    opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    for _ in range(cfg["epochs"]):
        mdl.train()
        perm = torch.randperm(len(tr))
        for i in range(0, len(tr), bs):
            idx = perm[i:i + bs]
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                lg = mdl(**{k: v[idx].to(DEV) for k, v in E.items()}).logits.float()
            loss = torch.nn.functional.cross_entropy(lg, y[idx.to(DEV)], weight=w)
            loss.backward(); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
    mdl.eval()
    with torch.no_grad():
        out = []
        for i in range(0, len(te), 64):
            e = {k: v.to(DEV) for k, v in enc(tok, te.iloc[i:i + 64], ctx).items()}
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                out.append(torch.softmax(mdl(**e).logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="stage-1 checkpoint directory (pre-registered candidate)")
    ap.add_argument("--context", choices=["none", "prev"], default="none")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    g = pd.read_csv("results/sentiment/gold_sheet_labeled.csv")
    g = g[g.valence.isin(VAL)].merge(pd.read_csv("results/sentiment/human_adapt/gold_folds.csv")[["gold_id", "fold"]], on="gold_id")
    g["y"] = g.valence.map(VAL.index)
    g["prev_text"] = g.prev_text.fillna("").astype(str).str.split().str[-100:].str.join(" ")
    cfgs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    oof = np.zeros((len(g), 3)); choices, inner_rows = {}, []
    for k in sorted(g.fold.unique()):
        trk = g[g.fold != k]
        scores = []
        for c in cfgs:
            pin = np.zeros((len(trk), 3))
            for j in sorted(trk.fold.unique()):
                m = (trk.fold != j).values
                pin[~m] = fit_predict(a.ckpt, trk[m].reset_index(drop=True), trk[~m].reset_index(drop=True), c, a.context, a.seed)
            f = f1_score(trk.y, pin.argmax(1), average="macro", labels=[0, 1, 2], zero_division=0)
            scores.append(f); inner_rows.append(dict(outer_fold=int(k), **c, inner_macro_f1=f))
        best = cfgs[int(np.argmax(scores))]
        choices[int(k)] = best
        te = g.fold == k
        oof[te.values] = fit_predict(a.ckpt, trk.reset_index(drop=True), g[te].reset_index(drop=True), best, a.context, a.seed)
        print(k, best, max(scores), flush=True)
    pd.DataFrame(oof, columns=["p0", "p1", "p2"]).assign(gold_id=g.gold_id.values, label=g.valence.values, fold=g.fold.values) \
        .to_csv(f"{a.out_dir}/oof_probs.csv", index=False)
    pd.DataFrame(inner_rows).to_csv(f"{a.out_dir}/inner_scores.csv", index=False)
    json.dump(dict(vars(a), grid=GRID, choices=choices,
                   pooled_oof_macro_f1=float(f1_score(g.y, oof.argmax(1), average="macro", labels=[0, 1, 2]))),
              open(f"{a.out_dir}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
