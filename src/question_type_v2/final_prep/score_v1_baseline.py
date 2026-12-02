#!/usr/bin/env python3
"""Per-item predictions of the v1 classifier on the sealed test (797) and human gold (120); checked against the saved v1 metrics."""
import json, os
import numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
L = ["closed", "open", "leading", "personal", "professional", "challenge"]
O = "results/question_type_v2/final/v1_baseline"; os.makedirs(O, exist_ok=True)
M = "models/xlmr_question_type"
tok = AutoTokenizer.from_pretrained(M); mdl = AutoModelForSequenceClassification.from_pretrained(M).eval()
cols = [mdl.config.label2id[l] for l in L]
saved = json.load(open("results/question_type_v2/experiments/A_v1_baseline/metrics.json"))
for name, key, path in (("test", "test_llm", "results/question_type_v2/final_prep/test_llm_usable.csv"), ("gold", "gold", "results/question_type_v2/gold.csv")):
    d = pd.read_csv(path); P = []
    with torch.no_grad():
        for i in range(0, len(d), 64):
            e = tok(d.text.astype(str).tolist()[i:i + 64], truncation=True, max_length=64, padding=True, return_tensors="pt")
            P.append(torch.softmax(mdl(**e).logits, -1).numpy()[:, cols])
    P = np.concatenate(P); o = d[["qid", "label"]].copy(); o[[f"p_{l}" for l in L]] = P
    o.to_csv(f"{O}/predictions_{name}.csv", index=False)
    acc = float((np.array(L)[P.argmax(1)] == d.label.values).mean())
    print(name, "acc", acc, "saved", saved[key]["accuracy"], "match", abs(acc - saved[key]["accuracy"]) < 0.005)
