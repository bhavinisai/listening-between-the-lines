#!/usr/bin/env python3
"""
Enrichment v1: independent integrity checks on the training additions
(results/question_type_v2/enrichment_v1/data/enrichment_rows.csv). CPU only.
Every check is an assertion; results are written to integrity_checks.json.

    1. hosts: every row is from a dev host; no test host
    2. episodes: no row from an episode that contains a gold question
    3. identity: no qid in labeling_manifest (v2 dev/test/gold sampling), train_dev, test_llm
    4. exact duplicates: normalised text not equal to any test-host, gold or labeled question
    5. near duplicates: MiniLM cosine to every test-host / gold / dev question < 0.92
       (recomputed here from scratch, not taken from the retrieval cache)
    6. hidden reference rows are not in the additions
    7. folds: each row carries its host's frozen E1 fold; every host is in exactly one fold
    8. no row duplicated within the additions (qid and normalised text)
"""

import json
import re

import numpy as np
import pandas as pd

D = "results/question_type_v2"
E = f"{D}/enrichment_v1"


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(t).lower())).strip()


def main():
    add = pd.read_csv(f"{E}/data/enrichment_rows.csv")
    pool = pd.read_csv(f"{D}/pool_host_questions.csv", low_memory=False)
    hs = pd.read_csv(f"{D}/host_split.csv").set_index("host_id").split
    man = pd.read_csv(f"{D}/labeling_manifest.csv", usecols=["qid"])
    dev = pd.read_csv(f"{D}/train_dev.csv"); test = pd.read_csv(f"{D}/test_llm.csv")
    gold = pd.read_csv("gold_work/gold_full.csv")
    bm = pd.read_csv(f"{E}/labeling/batch_manifest.csv")
    folds = pd.read_csv(f"{D}/experiments/E1_base_nocontext_cw/oof_predictions.csv", usecols=["qid", "host_id", "fold"])
    pool["split"] = pool.host_id.map(hs)
    gold_norm = set(gold.text.map(norm))
    gold_eps = set(pool.loc[pool.text_norm.isin(gold_norm), "episode_id"])
    add["text_norm"] = add.text.map(norm)
    chk = {"n_rows": len(add)}

    chk["1_all_dev_hosts"] = bool(add.host_id.map(hs).eq("dev").all())
    chk["1_test_host_rows"] = int(add.host_id.map(hs).eq("test").sum())
    chk["2_gold_episode_rows"] = int(add.episode_id.isin(gold_eps).sum())
    chk["3_qid_in_manifest_or_dev_or_test"] = int(add.qid.isin(set(man.qid) | set(dev.qid) | set(test.qid)).sum())
    ref_norm = set(pool.loc[pool.split == "test", "text_norm"]) | gold_norm | set(dev.text.map(norm)) | \
        set(test.text.map(norm)) | set(pool.loc[pool.qid.isin(man.qid), "text_norm"])
    chk["4_exact_dup_rows"] = int(add.text_norm.isin(ref_norm).sum())

    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu"); st.max_seq_length = 64
    ref_txt = pd.concat([pool.loc[pool.split == "test", "text"], gold.text, dev.text]).astype(str).tolist()
    A = st.encode(add.text.astype(str).tolist(), batch_size=128, normalize_embeddings=True)
    R = st.encode(ref_txt, batch_size=128, normalize_embeddings=True)
    mx = (A @ R.T).max(1)
    chk["5_max_cosine_to_reference"] = float(mx.max())
    chk["5_near_dup_rows_ge_0.92"] = int((mx >= 0.92).sum())
    chk["6_hidden_reference_rows_in_additions"] = int(add.qid.isin(bm[bm.role == "ref"].qid).sum())
    chk["6_qc_rows_in_additions"] = int(add.qid.isin(bm[bm.role == "qc"].qid).sum())
    hf = folds.groupby("host_id").fold.nunique()
    chk["7_hosts_spanning_two_folds"] = int((hf > 1).sum())
    host_fold = folds.drop_duplicates("host_id").set_index("host_id").fold
    chk["7_fold_mismatch_rows"] = int((add.host_id.map(host_fold) != add.fold).sum())
    chk["8_duplicate_qid"] = int(add.qid.duplicated().sum())
    chk["8_duplicate_text"] = int(add.text_norm.duplicated().sum())
    ok = (chk["1_all_dev_hosts"] and not any(chk[k] for k in chk if k[0] in "234678" and k != "n_rows")
          and chk["5_near_dup_rows_ge_0.92"] == 0)
    chk["ALL_PASS"] = bool(ok)
    json.dump(chk, open(f"{E}/integrity_checks.json", "w"), indent=2)
    print(json.dumps(chk, indent=2))
    assert ok, "integrity check failed"


if __name__ == "__main__":
    main()
