#!/usr/bin/env python3
"""
Enrichment v1: controlled host-grouped CV experiments B0-B2 (one seed per run).

    B0  E1 recipe, original dev data                     (--extra_csv omitted)
    B1  E1 recipe, original + enrichment rows            (--extra_csv given)
    B2  B1 + early stopping on an inner host-grouped split (--early_stop)

Fairness rules enforced here (asserted, not assumed):
    * folds are FROZEN: every original row keeps the fold it had in E1
      (experiments/E1_base_nocontext_cw/oof_predictions.csv); train_v2.py's greedy
      host_folds() is not called, because added rows would reshuffle it.
    * each enrichment row inherits the fold of its host; a host is in exactly one fold.
    * evaluation (OOF) is computed ONLY on the original 2,719 rows with their
      original v2 labels; enrichment rows are never scored.
    * when fold f is evaluated, no row (original or enrichment) from a fold-f host
      is used for training, inner validation or early stopping.

Recipe identical to E1 (train_v2.py fit()): xlm-roberta-base, no context,
max_length 128, lr 2e-5, batch 16, AdamW wd 0.01, 10% linear warmup,
inverse-frequency class weights (computed on the run's training rows), grad clip 1.0,
bf16 autocast, 5 epochs (B0/B1).

B2 early stopping (per outer fold): hold out whole training hosts as an inner
validation set (greedy random hosts until >= 15% of the outer-training ORIGINAL rows,
skipping any host that would push it past 30%; fixed per fold, identical across
seeds). Train on the rest for up to 8 epochs, score inner macro-F1 (original rows of
the inner hosts) after each epoch, stop after 2 epochs without improvement, take
the best epoch e*. Then REFIT on the full outer-training set for e* epochs (schedule
over e* epochs), so B2 trains on the same rows as B1 and differs only in epoch count.

Outputs in --out_dir: config.json, oof_predictions.csv (original rows only),
metrics.json, fold_log.json (train sizes, class counts, B2 inner curves / e*).
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

LABELS = ["closed", "open", "leading", "personal", "professional", "challenge"]
L2I = {l: i for i, l in enumerate(LABELS)}
D = "results/question_type_v2"


class DS(torch.utils.data.Dataset):
    def __init__(self, enc, y):
        self.enc, self.y = enc, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        d = {k: v[i] for k, v in self.enc.items()}
        d["labels"] = int(self.y[i])
        return d


def collate(tok):
    def f(batch):
        y = torch.tensor([b.pop("labels") for b in batch])
        out = tok.pad(batch, return_tensors="pt")
        out["labels"] = y
        return out
    return f


def loader(tok, df, args, shuffle, seed=None):
    enc = tok(df.text.astype(str).tolist(), truncation=True, max_length=args.max_length)
    ds = DS(enc, df.label.map(L2I).values)
    g = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(ds, batch_size=args.batch_size if shuffle else 64, shuffle=shuffle,
                      collate_fn=collate(tok), generator=g)


@torch.no_grad()
def predict(model, dl, device):
    model.eval()
    out = []
    for b in dl:
        b = {k: v.to(device) for k, v in b.items() if k != "labels"}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            out.append(torch.softmax(model(**b).logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def train(args, tok, tr, device, epochs, seed, eval_df=None, patience=None):
    """E1 fit() with an optional per-epoch evaluation hook (for inner early stopping)."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I).to(device)
    y = tr.label.map(L2I).values
    dl = loader(tok, tr, args, True, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(dl) * epochs
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    cnt = np.bincount(y, minlength=len(LABELS)).clip(min=1)
    w = torch.tensor(len(y) / (len(LABELS) * cnt), dtype=torch.float).to(device)
    lossf = nn.CrossEntropyLoss(weight=w)
    curve, best, best_ep, bad = [], -1.0, 0, 0
    edl = loader(tok, eval_df, args, False) if eval_df is not None else None
    for ep in range(epochs):
        model.train()
        for b in dl:
            b = {k: v.to(device) for k, v in b.items()}
            lab = b.pop("labels")
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(**b).logits
            loss = lossf(logits.float(), lab)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
        if edl is not None:
            p = predict(model, edl, device).argmax(1)
            f = f1_score(eval_df.label.map(L2I).values, p, labels=range(len(LABELS)), average="macro", zero_division=0)
            curve.append(float(f))
            if f > best:
                best, best_ep, bad = f, ep + 1, 0
            else:
                bad += 1
                if patience is not None and bad >= patience:
                    break
    return model, curve, best_ep


def inner_hosts(tr_orig, fold, frac=0.15, cap=0.30):
    rng = np.random.default_rng(1000 + fold)
    sizes = tr_orig.groupby("host_id").size()
    total, chosen, n = sizes.sum(), [], 0
    for h in rng.permutation(sizes.index.values):
        if n >= frac * total:
            break
        if n + sizes[h] > cap * total:
            continue
        chosen.append(h); n += sizes[h]
    return chosen


def score(y, probs):
    p = probs.argmax(1)
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=range(len(LABELS)), zero_division=0)
    return {"n": int(len(y)), "accuracy": float(accuracy_score(y, p)), "macro_f1": float(f1.mean()),
            "weighted_f1": float(f1_score(y, p, labels=range(len(LABELS)), average="weighted", zero_division=0)),
            "per_class": {l: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]),
                              "support": int(sup[i])} for i, l in enumerate(LABELS)},
            "confusion_matrix": confusion_matrix(y, p, labels=range(len(LABELS))).tolist(), "labels_order": LABELS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--extra_csv", default=None)
    ap.add_argument("--early_stop", action="store_true")
    ap.add_argument("--model", default="xlm-roberta-base")
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max_epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--check_only", action="store_true", help="validate data/folds/inner splits, no training")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = False

    orig = pd.read_csv(f"{D}/train_dev.csv")
    fm = pd.read_csv(f"{D}/experiments/E1_base_nocontext_cw/oof_predictions.csv", usecols=["qid", "fold"])
    orig = orig.merge(fm, on="qid", validate="one_to_one")
    assert len(orig) == 2719 and orig.label.isin(LABELS).all()
    host_fold = orig.groupby("host_id").fold.agg(lambda s: s.unique().tolist())
    assert host_fold.map(len).max() == 1, "a host spans two folds"
    host_fold = host_fold.map(lambda v: v[0])
    extra = None
    if args.extra_csv:
        extra = pd.read_csv(args.extra_csv)
        assert extra.label.isin(LABELS).all() and extra.qid.is_unique
        assert not set(extra.qid) & set(orig.qid), "enrichment row duplicates an original dev row"
        assert extra.host_id.isin(host_fold.index).all(), "enrichment host not in dev folds"
        extra["fold"] = extra.host_id.map(host_fold).astype(int)
    tok = AutoTokenizer.from_pretrained(args.model)
    json.dump(vars(args) | {"device": device, "n_orig": len(orig), "n_extra": 0 if extra is None else len(extra)},
              open(f"{args.out_dir}/config.json", "w"), indent=2)

    oof = np.zeros((len(orig), len(LABELS)))
    log = []
    for f in range(5):
        ev = orig.fold == f
        tr_o = orig[~ev]
        tr = pd.concat([tr_o, extra[extra.fold != f]], ignore_index=True) if extra is not None else tr_o.copy()
        assert not set(tr.host_id) & set(orig[ev].host_id), "eval-fold host in training"
        entry = {"fold": f, "n_eval": int(ev.sum()), "n_train": len(tr), "n_train_extra": len(tr) - len(tr_o),
                 "train_class_counts": tr.label.value_counts().reindex(LABELS, fill_value=0).astype(int).to_dict()}
        epochs = args.epochs
        if args.check_only:
            ih = inner_hosts(tr_o, f)
            print(json.dumps(entry | {"inner_hosts": ih, "n_inner_val": int(tr_o.host_id.isin(ih).sum())}))
            continue
        if args.early_stop:
            ih = inner_hosts(tr_o, f)
            in_val = tr_o[tr_o.host_id.isin(ih)]
            in_tr = tr[~tr.host_id.isin(ih)]
            assert not set(in_tr.host_id) & set(ih)
            _, curve, best_ep = train(args, tok, in_tr, device, args.max_epochs, args.seed,
                                      eval_df=in_val, patience=args.patience)
            epochs = max(best_ep, 1)
            entry |= {"inner_hosts": ih, "n_inner_val": len(in_val), "n_inner_train": len(in_tr),
                      "inner_curve": curve, "best_epoch": epochs}
            torch.cuda.empty_cache()
        model, _, _ = train(args, tok, tr, device, epochs, args.seed)
        oof[ev.values] = predict(model, loader(tok, orig[ev], args, False), device)
        fm_ = score(orig[ev].label.map(L2I).values, oof[ev.values])
        entry |= {"epochs_used": epochs, "eval_macro_f1": fm_["macro_f1"], "eval_accuracy": fm_["accuracy"]}
        log.append(entry)
        print(json.dumps({k: entry[k] for k in ("fold", "n_train", "n_train_extra", "epochs_used", "eval_macro_f1")}), flush=True)
        del model; torch.cuda.empty_cache()

    if args.check_only:
        return
    res = score(orig.label.map(L2I).values, oof)
    json.dump(res, open(f"{args.out_dir}/metrics.json", "w"), indent=2)
    json.dump(log, open(f"{args.out_dir}/fold_log.json", "w"), indent=2, default=int)
    out = orig[["qid", "host_id", "label", "fold"]].copy()
    for i, l in enumerate(LABELS):
        out[f"p_{l}"] = oof[:, i]
    out.to_csv(f"{args.out_dir}/oof_predictions.csv", index=False)
    print(f"[CV] acc={res['accuracy']:.3f} macroF1={res['macro_f1']:.3f} weightedF1={res['weighted_f1']:.3f}")


if __name__ == "__main__":
    main()
