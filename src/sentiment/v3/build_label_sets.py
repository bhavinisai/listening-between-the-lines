#!/usr/bin/env python3
"""
Sentiment v3 large-scale labeling: frozen episode-disjoint partitions, full leakage checks and nested,
resumable annotation chunks (CPU; no training).

Partitions (episode-disjoint; frozen before any training):
  TRAIN  pool episodes (not LLM-test, not LLM-val, not human-gold episodes)
  DEV    the 18 LLM-validation episodes: all 256 previously labeled val turns (relabeled) + new turns
  BENCH  the 35 LLM-test episodes: the 806 previously labeled test turns (relabeled) + new turns.
         SEALED revised-label benchmark: never used for model selection.
Human-gold episodes are excluded from all three. Leakage checks: exact normalised-text duplicates and
MiniLM cosine >= 0.92 between every TRAIN turn and every DEV/BENCH/gold turn (full pool, no sampling).

Nested training sets (stage order = labeling order):
  T2k  = 100 pilot relabel turns + 1,900 other previously labeled train turns   (Experiment A: old vs revised labels on identical turns)
  T5k  = T2k + remaining pilot turns + new turns (minority-enriched strata + random + all female-host turns)
  T10k = T5k + remaining previously labeled + new;  T14k = T10k + new;  Tmax = all eligible
Every row carries its stratum and inclusion probability within its stage so natural shares can be restored.
Chunks: <OUT>/chunks/<set>/chunk_XXX.csv (item_id, prev_text, text); labels go to labels/<set>/<pass>/.
Outputs: results/sentiment/v3/large/
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_pool_and_errors import KEY, MIN_WORDS, NEAR_DUP, norm, tag  # noqa: E402

S = "results/sentiment"
OUT = f"{S}/v3/large"
SEED = 20261128
CH = 150
VAL = ["negative", "neutral", "positive"]
ARO = ["low", "medium", "high"]


def condense_fn():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("models/llm2_valence")

    def condense(text, max_tok=250):
        n = lambda s: len(tok(s)["input_ids"])
        if n(text) <= max_tok:
            return text, False
        w = text.split(); lo, hi = 2, len(w)
        while lo < hi:
            k = (lo + hi + 1) // 2
            s = " ".join(w[:(k + 1) // 2]) + " [...] " + " ".join(w[-(k // 2):])
            lo, hi = (k, hi) if n(s) <= max_tok else (lo, k - 1)
        return " ".join(w[:(lo + 1) // 2]) + " [...] " + " ".join(w[-(lo // 2):]), True
    return condense


def stratified(df, quotas, rng, taken, ep_cap=None, ep_n=None):
    """Draw quotas {stratum: (mask, n)} sequentially without replacement; returns rows with stratum + incl_prob."""
    out = []
    for name, (mask, n) in quotas.items():
        c = df[mask & ~df.index.isin(taken)]
        c = c.sample(frac=1, random_state=int(rng.integers(1e9)))
        got = []
        for i, r in c.iterrows():
            if len(got) >= n:
                break
            if ep_cap and ep_n.get(r.episode_id, 0) >= ep_cap:
                continue
            got.append(i); taken.add(i)
            if ep_n is not None:
                ep_n[r.episode_id] = ep_n.get(r.episode_id, 0) + 1
        out.append(pd.DataFrame({"idx": got, "stratum": name, "incl_prob": len(got) / max(len(c), 1), "stratum_pool": len(c)}))
    return pd.concat(out, ignore_index=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    t = pd.read_csv(f"{S}/sentiment_turns.csv", low_memory=False).sort_values(KEY).reset_index(drop=True)
    g = t.groupby("episode_id")
    t["prev_text"] = g.text.shift(1).fillna("").astype(str).str.split().str[-100:].str.join(" ")
    host = (pd.read_csv("results/question_type_v2/pool_host_questions.csv", usecols=["episode_id", "host_id"], low_memory=False)
            .drop_duplicates("episode_id").set_index("episode_id").host_id)
    t["host"] = t.episode_id.map(host).fillna("unmapped")
    sc = pd.read_csv(f"{S}/turn_scores_llm2.csv", usecols=KEY + ["ft_neg", "ft_neu", "ft_pos", "ar_low", "ar_med", "ar_high", "zs_valence"])
    gt = pd.read_csv(f"{S}/turn_scores.csv", usecols=KEY + ["ft_neg", "ft_neu", "ft_pos"]).rename(columns=lambda c: c.replace("ft_", "gt_"))
    t = t.merge(sc, on=KEY, how="left").merge(gt, on=KEY, how="left")
    t["llm2_val"] = np.array(VAL)[t[["ft_neg", "ft_neu", "ft_pos"]].fillna(0).values.argmax(1)]
    t["gt_val"] = np.array(VAL)[t[["gt_neg", "gt_neu", "gt_pos"]].fillna(0).values.argmax(1)]
    t["llm2_aro"] = np.array(ARO)[t[["ar_low", "ar_med", "ar_high"]].fillna(0).values.argmax(1)]
    t = pd.concat([t, tag(t)], axis=1)
    t["n_words"] = t.text.astype(str).str.split().str.len()
    t["host_gender"] = t.dyad.str.split("->").str[0]

    maj = pd.read_csv(f"{S}/llm_ft2/labels_majority_split.csv", low_memory=False)
    lab3 = pd.read_csv(f"{S}/llm_labels3/labels_new_all.csv", low_memory=False)
    gold = pd.read_csv(f"{S}/gold_sheet_labeled.csv")
    test_eps, val_eps, gold_eps = set(maj[maj.split == "test"].episode_id), set(maj[maj.split == "val"].episode_id), set(gold.episode_id)
    assert not (test_eps & val_eps) and not (test_eps & gold_eps) and not (val_eps & gold_eps), "split overlap"
    t["part"] = np.select([t.episode_id.isin(gold_eps), t.episode_id.isin(test_eps), t.episode_id.isin(val_eps)],
                          ["gold_excluded", "BENCH", "DEV"], "TRAIN")
    old = pd.concat([maj[KEY + ["valence_maj", "arousal_maj", "valence_all3", "split"]],
                     lab3[KEY + ["valence_maj", "arousal_maj", "valence_all3"]].assign(split="train3")]).drop_duplicates(KEY)
    t = t.merge(old.rename(columns={"valence_maj": "old_valence", "arousal_maj": "old_arousal", "valence_all3": "old_valence_all3",
                                    "split": "old_split"}), on=KEY, how="left")
    t["prev_labeled"] = t.old_valence.notna()

    # ---- leakage: exact + embedding near-duplicates, TRAIN vs (DEV, BENCH, gold turns)
    t["norm"] = t.text.map(norm)
    refs = t[t.part.isin(["DEV", "BENCH"]) & (t.n_words >= MIN_WORDS)]
    ref_norm = set(refs.norm) | set(gold.text.map(norm))
    t["exact_dup_eval"] = (t.part == "TRAIN") & t.norm.isin(ref_norm) & (t.n_words >= MIN_WORDS)
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu"); st.max_seq_length = 128
    er = st.encode(pd.concat([refs.text, gold.text]).astype(str).tolist(), batch_size=256, normalize_embeddings=True)
    tr_idx = t.index[(t.part == "TRAIN") & (t.n_words >= MIN_WORDS)]
    et = st.encode(t.loc[tr_idx, "text"].astype(str).tolist(), batch_size=256, normalize_embeddings=True)
    mx = np.concatenate([(et[i:i + 4096] @ er.T).max(1) for i in range(0, len(et), 4096)])
    t["max_cos_eval"] = np.nan
    t.loc[tr_idx, "max_cos_eval"] = mx
    t["near_dup_eval"] = t.max_cos_eval >= NEAR_DUP
    t["eligible"] = (t.n_words >= MIN_WORDS) & ~t.exact_dup_eval & ~t.near_dup_eval.fillna(False)

    # ---- pilot rows (already labeled) belong to TRAIN
    pil = pd.read_csv(f"{S}/v3/pilot/pilot_labels_resolved.csv", usecols=["item_id"] + KEY + ["stratum"])
    t = t.merge(pil.rename(columns={"item_id": "pilot_item_id", "stratum": "pilot_stratum"}), on=KEY, how="left")
    assert (t[t.pilot_item_id.notna()].part == "TRAIN").all()

    tr = t[(t.part == "TRAIN") & t.eligible]
    dv = t[(t.part == "DEV") & t.eligible]
    bn = t[(t.part == "BENCH") & t.eligible]
    taken = set(t.index[t.pilot_item_id.notna()])
    sets = []

    # ---- DEV: all previously labeled val turns + new (40% random, 60% enriched)
    d_old = dv[dv.prev_labeled & (dv.old_split == "val")]
    sets.append(pd.DataFrame({"idx": d_old.index, "stratum": "relabel_old", "incl_prob": 1.0, "stratum_pool": len(d_old), "set": "DEV"}))
    taken |= set(d_old.index)
    nd = 1000 - len(d_old)
    q = {"random": (pd.Series(True, index=dv.index), int(nd * 0.4)),
         "neg": ((dv.ft_neg >= 0.3) | (dv.gt_neg >= 0.3), int(nd * 0.15)),
         "pos": (dv.ft_pos >= 0.5, int(nd * 0.1)),
         "aro_high": (dv.ar_high >= 0.1, int(nd * 0.12)),
         "aro_low": (dv.ar_low >= 0.1, int(nd * 0.12)),
         "disagree": (dv.llm2_val != dv.gt_val, nd - int(nd * 0.4) - int(nd * 0.15) - int(nd * 0.1) - 2 * int(nd * 0.12))}
    sets.append(stratified(dv, q, rng, taken).assign(set="DEV"))
    # ---- BENCH: all previously labeled test turns + 400 new (50% random, 50% enriched)
    b_old = bn[bn.prev_labeled & (bn.old_split == "test")]
    sets.append(pd.DataFrame({"idx": b_old.index, "stratum": "relabel_old", "incl_prob": 1.0, "stratum_pool": len(b_old), "set": "BENCH"}))
    taken |= set(b_old.index)
    q = {"random": (pd.Series(True, index=bn.index), 200), "neg": ((bn.ft_neg >= 0.3) | (bn.gt_neg >= 0.3), 60),
         "aro_high": (bn.ar_high >= 0.1, 50), "aro_low": (bn.ar_low >= 0.1, 50), "pos": (bn.ft_pos >= 0.5, 40)}
    sets.append(stratified(bn, q, rng, taken).assign(set="BENCH"))

    # ---- T2k: 100 pilot relabel turns (already labeled) + 1,900 previously labeled train turns
    olds = tr[tr.prev_labeled & tr.pilot_item_id.isna() & ~tr.index.isin(taken)]
    o = olds.sample(1900, random_state=SEED)
    sets.append(pd.DataFrame({"idx": o.index, "stratum": "relabel_old", "incl_prob": 1900 / len(olds), "stratum_pool": len(olds), "set": "T2k"}))
    taken |= set(o.index)
    # ---- T5k additions: 2,182 new (all remaining female-host turns first, then enriched + random)
    fh = tr[tr.host_gender.eq("FEMALE") & ~tr.index.isin(taken)]
    fh_take = fh.sample(min(len(fh), 500), random_state=SEED)
    sets.append(pd.DataFrame({"idx": fh_take.index, "stratum": "female_host", "incl_prob": len(fh_take) / max(len(fh), 1), "stratum_pool": len(fh), "set": "T5k"}))
    taken |= set(fh_take.index)
    ep_n = {}
    n5 = 2182 - len(fh_take)
    q = {"neg": ((tr.ft_neg >= 0.3) | (tr.gt_neg >= 0.3), int(n5 * 0.22)), "aro_high": (tr.ar_high >= 0.1, int(n5 * 0.15)),
         "aro_low": (tr.ar_low >= 0.1, int(n5 * 0.15)), "pos": (tr.ft_pos >= 0.5, int(n5 * 0.10)),
         "disagree": ((tr.llm2_val != tr.gt_val) & (tr.n_words >= 6), int(n5 * 0.13)),
         "male_female": (tr.dyad.eq("MALE->FEMALE"), int(n5 * 0.10))}
    q["random"] = (pd.Series(True, index=tr.index), n5 - sum(v[1] for v in q.values()))
    sets.append(stratified(tr, q, rng, taken, ep_cap=40, ep_n=ep_n).assign(set="T5k"))
    # ---- T10k additions: remaining previously labeled + new to 5,000
    rest_old = tr[tr.prev_labeled & tr.pilot_item_id.isna() & ~tr.index.isin(taken)]
    sets.append(pd.DataFrame({"idx": rest_old.index, "stratum": "relabel_old", "incl_prob": 1.0, "stratum_pool": len(rest_old), "set": "T10k"}))
    taken |= set(rest_old.index)
    n10 = 5000 - len(rest_old)
    q = {"neg": ((tr.ft_neg >= 0.3) | (tr.gt_neg >= 0.3), int(n10 * 0.2)), "aro_high": (tr.ar_high >= 0.1, int(n10 * 0.12)),
         "aro_low": (tr.ar_low >= 0.1, int(n10 * 0.12)), "disagree": ((tr.llm2_val != tr.gt_val) & (tr.n_words >= 6), int(n10 * 0.1))}
    q["random"] = (pd.Series(True, index=tr.index), n10 - sum(v[1] for v in q.values()))
    sets.append(stratified(tr, q, rng, taken).assign(set="T10k"))
    # ---- T14k additions and Tmax (all remaining eligible)
    sets.append(stratified(tr, {"random": (pd.Series(True, index=tr.index), 4000)}, rng, taken).assign(set="T14k"))
    rest = tr[~tr.index.isin(taken)]
    sets.append(pd.DataFrame({"idx": rest.index, "stratum": "remaining", "incl_prob": 1.0, "stratum_pool": len(rest), "set": "Tmax"}))

    S_ = pd.concat(sets, ignore_index=True)
    assert not S_.idx.duplicated().any()
    m = t.loc[S_.idx].reset_index(drop=True)
    m = pd.concat([m, S_.drop(columns="idx").reset_index(drop=True)], axis=1)
    condense = condense_fn()
    cd = [condense(str(x)) for x in m.text]
    m["text_full"], m["text"], m["truncated"] = m.text, [c[0] for c in cd], [c[1] for c in cd]
    m = m.sample(frac=1, random_state=SEED).reset_index(drop=True)
    m["item_id"] = [f"v3L_{i:05d}" for i in range(1, len(m) + 1)]
    order = {"DEV": 0, "T2k": 1, "BENCH": 2, "T5k": 3, "T10k": 4, "T14k": 5, "Tmax": 6}
    m["set_order"] = m.set.map(order)
    keep = ["item_id", "set", "set_order", "stratum", "incl_prob", "stratum_pool"] + KEY + ["host", "dyad", "host_gender", "role", "gender",
            "n_words", "lang", "truncated", "max_cos_eval", "ft_neg", "ft_neu", "ft_pos", "ar_low", "ar_med", "ar_high", "gt_neg", "gt_neu",
            "gt_pos", "zs_valence", "llm2_val", "llm2_aro", "gt_val", "old_valence", "old_arousal", "old_valence_all3", "old_split",
            "prev_text", "text", "text_full"]
    m[keep].to_csv(f"{OUT}/manifest.csv", index=False)
    for sname in order:
        x = m[m.set == sname]
        os.makedirs(f"{OUT}/chunks/{sname}", exist_ok=True)
        for j, i in enumerate(range(0, len(x), CH)):
            x.iloc[i:i + CH][["item_id", "prev_text", "text"]].to_csv(f"{OUT}/chunks/{sname}/chunk_{j:03d}.csv", index=False)
    # ---- report
    rep = dict(seed=SEED, chunk_size=CH, near_dup_threshold=NEAR_DUP, min_words=MIN_WORDS,
               partitions={p: dict(episodes=int(t[t.part == p].episode_id.nunique()), turns=int((t.part == p).sum()),
                                   eligible=int(((t.part == p) & t.eligible).sum())) for p in ["TRAIN", "DEV", "BENCH", "gold_excluded"]},
               leakage=dict(train_exact_dup_eval=int(t.exact_dup_eval.sum()), train_near_dup_eval=int(t.near_dup_eval.fillna(False).sum()),
                            train_max_cos_eval=float(np.nanmax(t.max_cos_eval)), episode_overlap_train_dev=0, episode_overlap_train_bench=0),
               sets={s: dict(n=int((m.set == s).sum()), chunks=int(np.ceil((m.set == s).sum() / CH)),
                             strata=m[m.set == s].stratum.value_counts().to_dict(),
                             dyad=m[m.set == s].dyad.value_counts().to_dict(), role=m[m.set == s].role.value_counts().to_dict(),
                             gender=m[m.set == s].gender.value_counts().to_dict(), lang=m[m.set == s].lang.value_counts().to_dict(),
                             hosts=int(m[m.set == s].host.nunique()), episodes=int(m[m.set == s].episode_id.nunique()),
                             llm2_val=m[m.set == s].llm2_val.value_counts().to_dict(), llm2_aro=m[m.set == s].llm2_aro.value_counts().to_dict())
                     for s in order},
               train_pool_dyad=tr.dyad.value_counts().to_dict(), train_pool_hosts=int(tr.host.nunique()),
               pilot_rows_in_train=int(t.pilot_item_id.notna().sum()),
               manifest_sha256=hashlib.sha256(open(f"{OUT}/manifest.csv", "rb").read()).hexdigest())
    json.dump(rep, open(f"{OUT}/build_report.json", "w"), indent=1, default=str)
    print(json.dumps(rep, indent=1, default=str)[:5000])


if __name__ == "__main__":
    main()
