#!/usr/bin/env python3
"""
Epoch count for the final question-type model if B2 (enriched + early stopping) is chosen.

train_v2.py --mode final has no early stopping, so the epoch count must be fixed in advance
from development data only. Pre-specified rule: the median of the 15 inner-validation
best epochs (5 outer folds x 3 seeds) recorded in the B2 fold logs, rounded half-up.
Uses only cross-validation logs; never reads the test or gold sets.

If B1 (fixed 5 epochs) or B0 is chosen, the answer is 5 (the E1 recipe).
"""

import argparse
import glob
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b2_glob", default="results/question_type_v2/enrichment_v1/experiments/B2_seed*/fold_log.json")
    a = ap.parse_args()
    files = sorted(glob.glob(a.b2_glob))
    if not files:
        raise SystemExit("no B2 fold logs yet (job 22178741 not finished)")
    eps = [r["best_epoch"] for f in files for r in json.load(open(f))]
    med = float(np.median(eps))
    print(json.dumps({"files": files, "best_epochs": eps, "median": med, "final_epochs": int(np.floor(med + 0.5))}))


if __name__ == "__main__":
    main()
