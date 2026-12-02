#!/usr/bin/env python3
"""
Build the `true,pred` table that gender_analysis.py --confusion expects (sensitivity S4,
misclassification correction), from a held-out prediction file.

Accepted inputs (one or more, rows are concatenated):
    predictions_<name>.csv from train_v2.py --mode final   (qid, label, p_<class>)
    any CSV with qid, label and either p_<class> columns or a `pred` column
Rows whose reference label is missing (unresolved) are dropped and counted.

Usage (after final training only):
    python src/question_type_v2/final_prep/make_confusion_table.py \
        --pred <final_run>/predictions_test.csv --out <final_run>/confusion_true_pred_test.csv
"""

import argparse
import json

import numpy as np
import pandas as pd

LABELS = ["closed", "open", "leading", "personal", "professional", "challenge"]


def to_true_pred(df):
    if all(f"p_{l}" in df for l in LABELS):
        pred = np.array(LABELS)[df[[f"p_{l}" for l in LABELS]].values.argmax(1)]
    elif "pred" in df:
        pred = df["pred"].values
    else:
        raise SystemExit("input needs p_<class> columns or a pred column")
    out = pd.DataFrame({"qid": df.qid.values, "true": df.label.values, "pred": pred})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = pd.concat([to_true_pred(pd.read_csv(p)) for p in a.pred], ignore_index=True)
    n0 = len(t)
    t = t[t.true.notna()]
    assert t.qid.is_unique, "duplicate qid across inputs"
    assert t.true.isin(LABELS).all() and t.pred.isin(LABELS).all(), "label outside the six classes"
    t[["true", "pred"]].to_csv(a.out, index=False)
    print(json.dumps({"rows_in": n0, "dropped_missing_reference": n0 - len(t), "rows_out": len(t), "out": a.out}))


if __name__ == "__main__":
    main()
