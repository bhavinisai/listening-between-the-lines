#!/usr/bin/env python3
"""
Sentiment v3, stage 1 (GPU; prepared, not yet run): train a valence or arousal classifier on LLM
labels with a configurable recipe, select the epoch on a DEVELOPMENT set only, and save probabilities
for any number of named prediction sets.

Never reads the sealed LLM test set or the human gold labels; predictions on those sets are produced
later, once, by a separate evaluation step for the pre-registered candidates.

Training CSV columns: item_id, episode_id, host, text, prev_text, label (hard) and optionally
p_negative/p_neutral/p_positive (or p_low/p_medium/p_high) for soft targets, and weight.
Dev CSV: same columns (label required).

Recipe options
  --base        models/hf_converted/<name> (cardiff_xlmr_multi, xlmr_large, tabularis_multi, ...) or a path
  --context     none | prev  (pair input: text, prev_text)
  --loss        ce | wce_sqrt | wce_inv | focal   (--gamma for focal)
  --sampler     none | balanced (class-balanced sampling with replacement)
  --soft        use soft targets from p_* columns (KL / soft cross-entropy)
  --freeze      number of lower encoder layers frozen (embeddings frozen if > 0)
  --lr, --epochs, --patience, --bs, --max_len, --warmup, --wd, --seed
Outputs: <out_dir>/{config.json, history.csv, dev_probs.csv, pred_<name>.csv}; checkpoint with --save.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

CLASSES = {"valence": ["negative", "neutral", "positive"], "arousal": ["low", "medium", "high"]}
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def enc(tok, df, ctx, max_len):
    if ctx == "prev":
        return tok(df.text.astype(str).tolist(), df.prev_text.fillna("").astype(str).tolist(), truncation="longest_first", max_length=max_len, padding=True, return_tensors="pt")
    return tok(df.text.astype(str).tolist(), truncation=True, max_length=max_len, padding=True, return_tensors="pt")


@torch.no_grad()
def predict(tok, mdl, df, ctx, max_len, bs=64):
    mdl.eval()
    order = np.argsort(df.text.astype(str).str.len().values)
    out = np.zeros((len(df), 3), dtype=np.float32)
    for i in range(0, len(df), bs):
        idx = order[i:i + bs]
        e = {k: v.to(DEV) for k, v in enc(tok, df.iloc[idx], ctx, max_len).items()}
        with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
            out[idx] = torch.softmax(mdl(**e).logits.float(), -1).cpu().numpy()
    return out


def freeze_lower(mdl, n):
    if n <= 0:
        return
    base = getattr(mdl, mdl.base_model_prefix)
    for p in base.embeddings.parameters():
        p.requires_grad = False
    for layer in base.encoder.layer[:n]:
        for p in layer.parameters():
            p.requires_grad = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["valence", "arousal"], required=True)
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--dev_csv", required=True)
    ap.add_argument("--predict", nargs="*", default=[], help="name=path pairs (never the sealed test or gold)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--base", default="cardiff_xlmr_multi")
    ap.add_argument("--context", choices=["none", "prev"], default="none")
    ap.add_argument("--loss", choices=["ce", "wce_sqrt", "wce_inv", "focal"], default="wce_sqrt")
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--sampler", choices=["none", "balanced"], default="none")
    ap.add_argument("--soft", action="store_true")
    ap.add_argument("--freeze", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    for bad in ("test", "gold"):
        assert not any(bad in p.split("=")[0].lower() for p in a.predict), "sealed sets are scored by the evaluation step only"
    os.makedirs(a.out_dir, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    C = CLASSES[a.task]
    tr, dv = pd.read_csv(a.train_csv), pd.read_csv(a.dev_csv)
    assert not set(tr.episode_id) & set(dv.episode_id), "train/dev episode overlap"
    tr["y"], dv["y"] = tr.label.map(C.index), dv.label.map(C.index)
    tr, dv = tr[tr.y.notna()].reset_index(drop=True), dv[dv.y.notna()].reset_index(drop=True)
    tr["y"], dv["y"] = tr.y.astype(int), dv.y.astype(int)
    path = a.base if os.path.isdir(a.base) else f"models/hf_converted/{a.base}"
    tok = AutoTokenizer.from_pretrained(path)
    mdl = AutoModelForSequenceClassification.from_pretrained(path, num_labels=3, ignore_mismatched_sizes=True).to(DEV)
    mdl.config.id2label = dict(enumerate(C)); mdl.config.label2id = {c: i for i, c in enumerate(C)}
    freeze_lower(mdl, a.freeze)

    cnt = np.bincount(tr.y, minlength=3).astype(float)
    w = {"ce": np.ones(3), "focal": np.ones(3), "wce_sqrt": (len(tr) / (3 * np.maximum(cnt, 1))) ** 0.5,
         "wce_inv": len(tr) / (3 * np.maximum(cnt, 1))}[a.loss]
    wt = torch.tensor(w, dtype=torch.float, device=DEV)
    soft = None
    if a.soft:
        soft = torch.tensor(tr[[f"p_{c}" for c in C]].values, dtype=torch.float, device=DEV)
    row_w = torch.tensor(tr["weight"].values if "weight" in tr else np.ones(len(tr)), dtype=torch.float, device=DEV)
    y = torch.tensor(tr.y.values, device=DEV)
    E = {k: v for k, v in enc(tok, tr, a.context, a.max_len).items()}
    steps_per_ep = int(np.ceil(len(tr) / a.bs))
    opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
    sch = get_linear_schedule_with_warmup(opt, int(a.warmup * a.epochs * steps_per_ep), a.epochs * steps_per_ep)
    samp_p = None
    if a.sampler == "balanced":
        samp_p = (1.0 / cnt)[tr.y.values]; samp_p /= samp_p.sum()

    hist, best, best_state, bad, t0 = [], (-1.0, -1), None, 0, time.time()
    for ep in range(a.epochs):
        mdl.train()
        perm = (np.random.choice(len(tr), len(tr), p=samp_p) if samp_p is not None else np.random.permutation(len(tr)))
        tot = 0.0
        for i in range(0, len(tr), a.bs):
            idx = torch.tensor(perm[i:i + a.bs])
            batch = {k: v[idx].to(DEV) for k, v in E.items()}
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                logits = mdl(**batch).logits.float()
            yi, rw = y[idx.to(DEV)], row_w[idx.to(DEV)]
            if soft is not None:
                lp = torch.log_softmax(logits, -1)
                loss = -(soft[idx.to(DEV)] * lp * wt).sum(-1)
            elif a.loss == "focal":
                lp = torch.log_softmax(logits, -1).gather(1, yi[:, None]).squeeze(1)
                loss = -((1 - lp.exp()) ** a.gamma) * lp
            else:
                loss = torch.nn.functional.cross_entropy(logits, yi, weight=wt, reduction="none")
            loss = (loss * rw).sum() / rw.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            tot += float(loss) * len(idx)
        p = predict(tok, mdl, dv, a.context, a.max_len)
        f1 = f1_score(dv.y, p.argmax(1), average="macro", labels=[0, 1, 2], zero_division=0)
        hist.append(dict(epoch=ep + 1, train_loss=tot / len(tr), dev_macro_f1=f1, minutes=(time.time() - t0) / 60))
        print(hist[-1], flush=True)
        if f1 > best[0] + 1e-9:
            best, bad = (f1, ep + 1), 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in mdl.state_dict().items()}
            np.save(f"{a.out_dir}/_dev_best.npy", p)
        else:
            bad += 1
            if bad >= a.patience:
                break
    mdl.load_state_dict(best_state)
    pd.DataFrame(hist).to_csv(f"{a.out_dir}/history.csv", index=False)
    pdv = np.load(f"{a.out_dir}/_dev_best.npy"); os.remove(f"{a.out_dir}/_dev_best.npy")
    pd.DataFrame(pdv, columns=["p0", "p1", "p2"]).assign(item_id=dv.item_id, y=dv.y).to_csv(f"{a.out_dir}/dev_probs.csv", index=False)
    for spec in a.predict:
        name, pth = spec.split("=", 1)
        df = pd.read_csv(pth)
        pp = predict(tok, mdl, df, a.context, a.max_len)
        pd.DataFrame(pp, columns=["p0", "p1", "p2"]).assign(item_id=df.item_id).to_csv(f"{a.out_dir}/pred_{name}.csv", index=False)
    json.dump(dict(vars(a), best_epoch=best[1], best_dev_macro_f1=best[0], n_train=len(tr), n_dev=len(dv),
                   train_dist=dict(zip(C, cnt.astype(int).tolist())), device=DEV, minutes=(time.time() - t0) / 60),
              open(f"{a.out_dir}/config.json", "w"), indent=1)
    if a.save:
        mdl.save_pretrained(f"{a.out_dir}/ckpt"); tok.save_pretrained(f"{a.out_dir}/ckpt")


if __name__ == "__main__":
    main()
