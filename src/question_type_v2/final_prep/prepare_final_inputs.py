#!/usr/bin/env python3
"""
Question-type final model: prepare input files (no training, no evaluation).

Writes results/question_type_v2/final_prep/:
    test_llm_usable.csv           sealed host-held-out test rows with a resolved v2 label
                                  (drops label_source == unresolved; original test_llm.csv untouched)
    train_dev_plus_enrichment.csv original 2,719 dev rows + 790 enrichment rows (v2 labels),
                                  columns required by train_v2.py --mode final, plus `origin`
    prep_manifest.json            counts, SHA-256 of every input and output, structural checks

Only structure is checked (row counts, columns, label vocabulary, duplicates, host
separation). Test labels are not tabulated or compared with any prediction.
"""

import hashlib
import json
import os

import pandas as pd

D = "results/question_type_v2"
OUT = f"{D}/final_prep"
LABELS = ["closed", "open", "leading", "personal", "professional", "challenge"]
COLS = ["qid", "text", "label", "host_id", "episode_id", "prev_sentence", "prev_turn_tail"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    src = {"test": f"{D}/test_llm.csv", "dev": f"{D}/train_dev.csv",
           "enrich": f"{D}/enrichment_v1/data/enrichment_rows.csv", "hosts": f"{D}/host_split.csv"}
    test, dev, enr = pd.read_csv(src["test"]), pd.read_csv(src["dev"]), pd.read_csv(src["enrich"])
    hs = pd.read_csv(src["hosts"]).set_index("host_id").split
    chk = {}

    usable = test[test.label.notna() & (test.label_source != "unresolved")].copy()
    chk["test_rows_in"] = len(test)
    chk["test_rows_unresolved_dropped"] = int(len(test) - len(usable))
    chk["test_rows_out"] = len(usable)
    chk["test_labels_in_vocab"] = bool(usable.label.isin(LABELS).all())
    chk["test_qid_unique"] = bool(usable.qid.is_unique)
    chk["test_all_test_hosts"] = bool(usable.host_id.map(hs).eq("test").all())
    chk["test_columns_ok"] = all(c in usable for c in ["qid", "text", "label", "prev_sentence", "prev_turn_tail"])
    assert chk["test_rows_out"] == 797 and chk["test_labels_in_vocab"] and chk["test_qid_unique"] \
        and chk["test_all_test_hosts"] and chk["test_columns_ok"], chk
    usable.to_csv(f"{OUT}/test_llm_usable.csv", index=False)

    comb = pd.concat([dev[COLS].assign(origin="original_dev"), enr[COLS].assign(origin="enrichment_v1")],
                     ignore_index=True)
    chk["train_rows"] = len(comb)
    chk["train_by_origin"] = comb.origin.value_counts().to_dict()
    chk["train_labels_in_vocab"] = bool(comb.label.isin(LABELS).all())
    chk["train_qid_unique"] = bool(comb.qid.is_unique)
    chk["train_text_duplicates"] = int(comb.text.str.lower().str.strip().duplicated().sum())
    chk["train_all_dev_hosts"] = bool(comb.host_id.map(hs).eq("dev").all())
    chk["train_test_qid_overlap"] = int(comb.qid.isin(test.qid).sum())
    chk["train_test_host_overlap"] = int(len(set(comb.host_id) & set(test.host_id)))
    chk["train_class_counts"] = comb.label.value_counts().reindex(LABELS).astype(int).to_dict()
    assert chk["train_rows"] == 3509 and chk["train_labels_in_vocab"] and chk["train_qid_unique"] \
        and chk["train_all_dev_hosts"] and chk["train_test_qid_overlap"] == 0 and chk["train_test_host_overlap"] == 0, chk
    comb.to_csv(f"{OUT}/train_dev_plus_enrichment.csv", index=False)

    man = {"inputs": {k: {"path": p, "sha256": sha(p)} for k, p in src.items()},
           "outputs": {n: {"path": f"{OUT}/{n}", "sha256": sha(f"{OUT}/{n}")}
                       for n in ["test_llm_usable.csv", "train_dev_plus_enrichment.csv"]},
           "checks": chk}
    json.dump(man, open(f"{OUT}/prep_manifest.json", "w"), indent=2, default=int)
    print(json.dumps(chk, indent=2, default=int))


if __name__ == "__main__":
    main()
