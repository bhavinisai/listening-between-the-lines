#!/usr/bin/env python3
"""
Enrichment v1, step 1: draw the full professional-targeted labeling batch
(frozen v2 rules), the hidden reference rows and the label-quality (QC) rows,
and write blinded chunks for two independent LLM passes.

Reads (never modifies):
    results/question_type_v2/enrichment_pilot/{eligible_scored.csv, pilot_manifest.csv, emb_cache_eligible_*.npy}
    results/question_type_v2/{train_dev.csv, pass1_merged.csv}
    results/question_type_v2/experiments/E1_base_nocontext_cw/oof_predictions.csv   (frozen folds)

Rows (column `role` in the manifest, never shown to labelers):
    new   N_NEW new professional-targeted candidates from the pilot's eligible
          pool (dev hosts only, gold episodes / test hosts / near-duplicates
          already excluded), drawn in priority order of the retrieval signal:
              prototype top 400 -> combined top 400 -> v1 top 400 -> lexical top 400,
              then (only to fill N_NEW) the same order over ranks 401-800
          (the order was chosen from the pilot yields; see METHODS.md), pilot
          rows excluded, diversity limits: <= 4 rows per episode across pilot +
          new, <= 35% from one host, no pair with MiniLM cosine > 0.85.
    ref   N_REF existing dev rows with reliable v2 labels (two_pass_agree or
          adjudicated), 10 per class, spread over folds; used ONLY to measure
          labeling-style consistency with the original v2 labels. They are not
          added to training (they are already in train_dev).
    qc    every dev row labeled professional from a single pass (235): one extra
          blind pass (pass A only) for the optional label-quality experiment.
          Original labels are never overwritten.

Pass A sees new + ref + qc, pass B sees new + ref. Both are shuffled
independently; labelers see only qid, text, prev_sentence, prev_turn_tail.

Writes results/question_type_v2/enrichment_v1/labeling/:
    batch_manifest.csv, A_chunk_k.csv, B_chunk_k.csv, select_log.json
"""

import glob
import hashlib
import json
import os

import numpy as np
import pandas as pd

D = "results/question_type_v2"
PIL = f"{D}/enrichment_pilot"
OUT = f"{D}/enrichment_v1/labeling"
GUIDE = "documentation/question_type_labeling_v2.md"
SEED = 20261126
N_NEW, N_REF_PER_CLASS = 450, 10
PRIORITY = ["professional_proto", "professional_score", "professional_v1", "professional_lex"]
LABELS = ["closed", "open", "leading", "personal", "professional", "challenge"]
CHUNK_A, CHUNK_B = 107, 102


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    el = pd.read_csv(f"{PIL}/eligible_scored.csv")
    # The pilot cached embeddings BEFORE its near-duplicate filter; re-apply that filter
    # (max cosine to test/gold/dev reference questions < 0.92) to align rows.
    E = np.load(glob.glob(f"{PIL}/emb_cache_eligible_*.npy")[0])
    R = np.load(glob.glob(f"{PIL}/emb_cache_reference_*.npy")[0])
    maxsim = np.concatenate([(E[i:i + 2000] @ R.T).max(1) for i in range(0, len(E), 2000)])
    E = E[maxsim < 0.92]
    assert len(E) == len(el), "embedding cache does not match eligible_scored.csv"
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    st.max_seq_length = 64
    probe = rng.choice(len(el), 20, replace=False)
    chk = st.encode(el.text.iloc[probe].astype(str).tolist(), normalize_embeddings=True)
    assert np.allclose((chk * E[probe]).sum(1), 1, atol=1e-3), "embedding rows misaligned"
    pilot = pd.read_csv(f"{PIL}/pilot_manifest.csv")
    dev = pd.read_csv(f"{D}/train_dev.csv")
    p1 = pd.read_csv(f"{D}/pass1_merged.csv", usecols=["qid", "alt1"])
    folds = pd.read_csv(f"{D}/experiments/E1_base_nocontext_cw/oof_predictions.csv", usecols=["qid", "fold"])
    dev = dev.merge(folds, on="qid", validate="one_to_one")

    # ---- new candidates
    pos = {q: i for i, q in enumerate(el.qid)}
    chosen = [pos[q] for q in pilot.qid]           # pilot rows count toward diversity limits
    ep_n = pilot.episode_id.value_counts().to_dict()
    host_n, rows = {}, []
    for lo, hi in [(0, 400), (400, 800)]:          # round 2 only if round 1 cannot fill N_NEW
      for sig in PRIORITY:
        top = el[el[sig] > 0] if sig.endswith(("_v1", "_lex")) else el
        top = top.iloc[rng.permutation(len(top))].sort_values(sig, ascending=False, kind="stable").iloc[lo:hi]
        for q in top.qid:
            if len(rows) == N_NEW:
                break
            i = pos[q]
            if i in chosen or ep_n.get(el.episode_id[i], 0) >= 4 or host_n.get(el.host_id[i], 0) >= 0.35 * N_NEW:
                continue
            if (E[chosen] @ E[i]).max() > 0.85:
                continue
            chosen.append(i); rows.append(dict(qid=q, role="new", stratum=f"{sig.split('_')[1]}_rank{lo + 1}-{hi}"))
            ep_n[el.episode_id[i]] = ep_n.get(el.episode_id[i], 0) + 1
            host_n[el.host_id[i]] = host_n.get(el.host_id[i], 0) + 1
    new = pd.DataFrame(rows).merge(el, on="qid")
    assert len(new) == N_NEW, len(new)

    # ---- hidden reference rows (reliable v2 labels), 10 per class, round-robin over folds
    rel = dev[dev.label_source.isin(["two_pass_agree", "adjudicated"])]
    ref = []
    for lab in LABELS:
        g = rel[rel.label == lab].sample(frac=1, random_state=SEED)
        g = g.assign(_r=g.groupby("fold").cumcount()).sort_values(["_r", "fold"])
        ref.append(g.head(N_REF_PER_CLASS))
    ref = pd.concat(ref).drop(columns="_r").assign(role="ref", stratum="reference")

    # ---- QC rows: every single-pass professional dev row
    qc = dev[(dev.label == "professional") & (dev.label_source == "single_pass")].assign(role="qc", stratum="qc_single_pass")
    assert not set(ref.qid) & set(qc.qid)

    keep = ["qid", "role", "stratum", "episode_id", "host_id", "fold", "text", "prev_sentence", "prev_turn_tail"]
    old = pd.concat([ref, qc]).rename(columns={"label": "orig_label", "label_source": "orig_label_source"})
    old = old.merge(p1, on="qid", how="left")
    man = pd.concat([new[keep], old[keep + ["orig_label", "orig_label_source", "alt1"]]], ignore_index=True)
    assert man.qid.is_unique
    man.to_csv(f"{OUT}/batch_manifest.csv", index=False)

    vis = ["qid", "text", "prev_sentence", "prev_turn_tail"]
    for tag, roles, size, s in [("A", ["new", "ref", "qc"], CHUNK_A, 1), ("B", ["new", "ref"], CHUNK_B, 2)]:
        sh = man[man.role.isin(roles)][vis].sample(frac=1, random_state=SEED + s).reset_index(drop=True)
        for k in range(0, len(sh), size):
            sh.iloc[k:k + size].to_csv(f"{OUT}/{tag}_chunk_{k // size}.csv", index=False)
    log = dict(seed=SEED, guideline=GUIDE, guideline_sha256=hashlib.sha256(open(GUIDE, "rb").read()).hexdigest(),
               n_new=len(new), new_by_stratum=new.stratum.value_counts().to_dict(),
               new_hosts=new.host_id.value_counts().to_dict(), new_folds=new.fold.value_counts().sort_index().to_dict(),
               n_ref=len(ref), ref_by_class=ref.label.value_counts().to_dict(),
               ref_folds=ref.fold.value_counts().sort_index().to_dict(), n_qc=len(qc),
               qc_folds=qc.fold.value_counts().sort_index().to_dict(),
               pass_A_rows=int(man.role.isin(["new", "ref", "qc"]).sum()), pass_B_rows=int(man.role.isin(["new", "ref"]).sum()))
    json.dump(log, open(f"{OUT}/select_log.json", "w"), indent=2, default=int)
    print(json.dumps(log, indent=2, default=int))


if __name__ == "__main__":
    main()
