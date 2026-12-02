#!/usr/bin/env python3
"""Score one frozen checkpoint on the 1,206 BENCH turns (text from manifest.csv; labels are never read here).
  predict_bench.py <name>   name = v3 run (L_T5k_*) or valence_1783_seed2 / arousal_5000_seed2
Output: results/sentiment/v3/eval_bench/probs_<name>.csv (item_id, p0, p1, p2)"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict_v3 import predict, R
name = sys.argv[1]
m = pd.read_csv("results/sentiment/v3/large/manifest.csv", low_memory=False, usecols=["item_id", "set", "prev_text", "text_full", "text"])
m = m[m.set == "BENCH"].reset_index(drop=True)
assert len(m) == 1206 and m.item_id.is_unique and m.text.notna().all()
m["prev_text"] = m.prev_text.fillna("")
if os.path.isdir(f"{R}/{name}"):
    cfg = json.load(open(f"{R}/{name}/config.json")); ck, ctx, ml = f"{R}/{name}/ckpt", cfg["context"], cfg["max_len"]
else:
    ck, ctx, ml = f"models/llm_scaling/{name}", "prev" if name.startswith("arousal") else "none", 256
    m["prev_text"] = m.prev_text.astype(str).str.split().str[-100:].str.join(" ")
out = f"results/sentiment/v3/eval_bench/probs_{name}.csv"
os.makedirs(os.path.dirname(out), exist_ok=True)
assert not os.path.exists(out)
p = predict(ck, m, ctx, ml)
pd.DataFrame(p, columns=["p0", "p1", "p2"]).assign(item_id=m.item_id).to_csv(out, index=False); print(name, len(m), "done")
