#!/usr/bin/env python3
"""
Sentiment v3, step 1 (CPU): error analysis of the retained scorer and earlier LLM labels, the
eligible labeling pool, the annotation-quality pilot sample, and the gold-dev prompt-comparison
inputs. No model training, no corpus rescoring; existing scores and labels only.

Discipline for the 400 human-gold turns (reused development data):
  * gold "dev" half (206 turns, episode-disjoint; results/sentiment/gold_dev_heldout_split.csv) may be
    inspected item by item and used to compare labeling prompts;
  * gold "heldout" half (194) is reported only as aggregates written to a separate file and is used
    once, after the prompt is frozen, as a check of the chosen prompt;
  * annotators never see any human label or model prediction.

Outputs: results/sentiment/v3/
  error_analysis/  gold_{dev,heldout}_*.csv, llm_oos_*.csv, scaling_*.csv, dev_examples_*.csv, summary.json
  pool/            eligible_pool.csv (keys + scores + tags), pool_report.json
  pilot/           pilot_manifest.csv, chunks_base/*.csv, chunks_ctx/*.csv, pilot_report.json
  gold_dev/        key.csv (opaque id -> gold_id; NOT given to annotators), chunks_base/*.csv, chunks_ctx/*.csv
"""

import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, precision_recall_fscore_support

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
S = "results/sentiment"
OUT = f"{S}/v3"
KEY = ["episode_id", "turn_idx"]
VAL = ["negative", "neutral", "positive"]
ARO = ["low", "medium", "high"]
SEED = 20261127
NEAR_DUP = 0.92
MIN_WORDS = 3
MAX_TOK = 250

# ---------------------------------------------------------------- text tags
HI = set("""hai hain nahi nahin kya kyun kyunki toh bhi mein hum aap tum yaar bhai accha acha achha theek thik matlab
lekin aur ka ki ko woh yeh kuch bahut bohot sab kaise kab kahan jab tab abhi phir kar karo karna karte karta raha rahi
rahe tha thi ho hota hoti gaya gayi diya liya apna apne mera meri mere tera uska unka haan ji arre beta dekho chalo
samajh pata waise sirf zyada log logon bas bilkul sahi galat wala wali wale hoga hogi jaise aisa aise kaun kitna
naa na hoon hu""".split())
CUES = {
    "question": r"\?",
    "exclamation": r"!",
    "politeness": r"\b(thank|thanks|welcome|pleasure|grateful|honou?r|privilege|lovely to)\b",
    "agreement": r"\b(yes|yeah|exactly|absolutely|i agree|true|correct|right)\b",
    "disagreement": r"\b(disagree|not true|that's wrong|no no|i don't think so|but i think|not really)\b",
    "humor_laughter": r"\b(haha|hahaha|laugh|laughing|laughs|joke|joking|funny|lol)\b|\[laugh",
    "negative_topic": r"\b(death|died|die|dead|cancer|war|crime|suicide|depression|disease|accident|poverty|rape|murder|violence|abuse|divorce|loss|lost|failure|failed|debt|illness|trauma)\b",
    "emotion_word": r"\b(sad|angry|anger|frustrat\w*|upset|hate|scared|afraid|anxious|anxiety|fear|happy|love|loved|excited|amazing|wonderful|terrible|awful|beautiful|horrible|disgust\w*|proud|grateful|hurt|cry|cried|crying)\b",
    "intensifier": r"\b(so|very|really|absolutely|extremely|totally|completely|literally|super)\b",
    "hedge_rhetorical": r"\b(you know|i mean|isn't it|right\?|don't you think|what do you think)\b",
}


def lang_tag(t):
    t = str(t)
    if re.search(r"[ऀ-ॿ]", t):
        return "devanagari"
    w = re.findall(r"[a-zA-Z']+", t.lower())
    if not w:
        return "other"
    s = sum(x in HI for x in w) / len(w)
    return "english" if s < 0.02 else ("code_mixed" if s < 0.40 else "hindi_romanized")


def tag(df, col="text"):
    t = df[col].astype(str)
    out = pd.DataFrame(index=df.index)
    out["lang"] = t.map(lang_tag)
    low = t.str.lower()
    for k, r in CUES.items():
        out[f"cue_{k}"] = low.str.contains(r, regex=True)
    wc = t.str.split().str.len()
    out["len_bin"] = pd.cut(wc, [0, 5, 15, 40, 100, 10_000], labels=["1-5", "6-15", "16-40", "41-100", ">100"]).astype(str)
    return out


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(s).lower())).strip()


def metrics(y, p, labels):
    y, p = pd.Series(y).astype(str).values, pd.Series(p).astype(str).values
    pr, rc, f, sup = precision_recall_fscore_support(y, p, labels=labels, zero_division=0)
    d = dict(n=len(y), acc=float((y == p).mean()), macro_f1=float(f1_score(y, p, labels=labels, average="macro", zero_division=0)),
             kappa=float(cohen_kappa_score(y, p, labels=labels)) if len(set(y) | set(p)) > 1 else np.nan)
    for i, c in enumerate(labels):
        d.update({f"P_{c}": pr[i], f"R_{c}": rc[i], f"F1_{c}": f[i], f"n_{c}": int(sup[i])})
    return d


def cm(y, p, labels):
    return pd.DataFrame(confusion_matrix(pd.Series(y).astype(str), pd.Series(p).astype(str), labels=labels),
                        index=[f"true_{c}" for c in labels], columns=[f"pred_{c}" for c in labels])


def group_errors(df, ycol, pcol, groups, labels):
    rows = []
    for g in groups:
        for v, d in df.groupby(g):
            r = dict(group=g, value=str(v), n=len(d), err_rate=float((d[ycol] != d[pcol]).mean()),
                     human_share_neutral=float((d[ycol] == labels[1]).mean()))
            r.update({f"pred_share_{c}": float((d[pcol] == c).mean()) for c in labels})
            r.update({f"true_share_{c}": float((d[ycol] == c).mean()) for c in labels})
            if len(d) >= 30:
                r["macro_f1"] = float(f1_score(d[ycol], d[pcol], labels=labels, average="macro", zero_division=0))
            rows.append(r)
    return pd.DataFrame(rows)


def argmax_lab(df, labels):
    return np.array(labels)[df[["p0", "p1", "p2"]].values.argmax(1)]


# ---------------------------------------------------------------- main
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--light", action="store_true",
                    help="skip the full-pool embedding near-duplicate scan; check only the sampled pilot rows")
    LIGHT = ap.parse_args().light
    for sub in ("error_analysis", "pool", "pilot/chunks_base", "pilot/chunks_ctx", "gold_dev/chunks_base", "gold_dev/chunks_ctx"):
        os.makedirs(f"{OUT}/{sub}", exist_ok=True)
    rng = np.random.default_rng(SEED)
    summ = {}

    # ---------------- turns, context, hosts
    turns = pd.read_csv(f"{S}/sentiment_turns.csv", low_memory=False)
    turns = turns.sort_values(KEY).reset_index(drop=True)
    g = turns.groupby("episode_id")
    turns["prev_text"] = g.text.shift(1)
    turns["prev2_text"] = g.text.shift(2)
    turns["next_text"] = g.text.shift(-1)
    turns["prev_role"] = g.role.shift(1)
    turns["next_role"] = g.role.shift(-1)
    lastw = lambda s, k: s.fillna("").astype(str).str.split().str[-k:].str.join(" ")
    firstw = lambda s, k: s.fillna("").astype(str).str.split().str[:k].str.join(" ")
    turns["prev_text"], turns["prev2_text"], turns["next_text"] = lastw(turns.prev_text, 100), lastw(turns.prev2_text, 60), firstw(turns.next_text, 60)
    host = (pd.read_csv("results/question_type_v2/pool_host_questions.csv", usecols=["episode_id", "host_id"], low_memory=False)
            .drop_duplicates("episode_id").set_index("episode_id").host_id)
    turns["host"] = turns.episode_id.map(host).fillna("unmapped_" + turns.episode_id.str[:6])
    sc2 = pd.read_csv(f"{S}/turn_scores_llm2.csv", usecols=KEY + ["ft_neg", "ft_neu", "ft_pos", "ar_low", "ar_med", "ar_high", "zs_valence"])
    sc1 = pd.read_csv(f"{S}/turn_scores.csv", usecols=KEY + ["ft_neg", "ft_neu", "ft_pos"]).rename(
        columns={"ft_neg": "gt_neg", "ft_neu": "gt_neu", "ft_pos": "gt_pos"})
    turns = turns.merge(sc2, on=KEY, how="left").merge(sc1, on=KEY, how="left")
    turns["llm2_val"] = np.array(VAL)[turns[["ft_neg", "ft_neu", "ft_pos"]].fillna(0).values.argmax(1)]
    turns["llm2_aro"] = np.array(ARO)[turns[["ar_low", "ar_med", "ar_high"]].fillna(0).values.argmax(1)]
    turns["gt_val"] = np.array(VAL)[turns[["gt_neg", "gt_neu", "gt_pos"]].fillna(0).values.argmax(1)]
    turns = pd.concat([turns, tag(turns)], axis=1)
    summ["corpus_turns"], summ["corpus_episodes"] = int(len(turns)), int(turns.episode_id.nunique())
    summ["corpus_lang"] = turns.lang.value_counts().to_dict()

    # ---------------- gold error analysis
    gold = pd.read_csv(f"{S}/gold_sheet_labeled.csv")
    gold = gold[gold.valence.isin(VAL)].copy()
    gold = gold.merge(pd.read_csv(f"{S}/gold_dev_heldout_split.csv"), on="gold_id")
    gold = gold.merge(pd.read_csv(f"{S}/human_adapt/gold_folds.csv")[["gold_id", "host", "fold"]], on="gold_id", how="left")
    s0 = pd.read_csv(f"{S}/human_adapt/s0/probs_llm2_valence_gold.csv").rename(columns={"id": "gold_id"})
    gold["pred_s0"] = gold.gold_id.map(dict(zip(s0.gold_id, argmax_lab(s0, VAL))))
    a0 = pd.read_csv(f"{S}/human_adapt/s0/probs_llm2_arousal_gold.csv").rename(columns={"id": "gold_id"})
    gold["pred_s0_aro"] = gold.gold_id.map(dict(zip(a0.gold_id, argmax_lab(a0, ARO))))
    ctx = pd.read_csv(f"{S}/llm_ft2/gold_preds_valence_context.csv")
    gold["pred_ctx"] = gold.gold_id.map(dict(zip(ctx.gold_id, argmax_lab(ctx, VAL))))
    v1 = pd.read_csv(f"{S}/llm_vs_human_gold.csv")
    gold["llm_v1"] = gold.gold_id.map(dict(zip(v1.gold_id, v1.valence_l)))
    gold["llm_v1_aro"] = gold.gold_id.map(dict(zip(v1.gold_id, v1.arousal_l)))
    v2 = pd.read_csv(f"{S}/llm_v2_heldout_vs_human.csv")
    gold["llm_v2"] = gold.gold_id.map(dict(zip(v2.gold_id, v2.valence_v2)))
    zs = gold.merge(turns[KEY + ["zs_valence"]], on=KEY, how="left").zs_valence.values
    gold["pred_zs"] = np.where(zs > 0.33, "positive", np.where(zs < -0.33, "negative", "neutral"))  # display only
    gold = pd.concat([gold.reset_index(drop=True), tag(gold.reset_index(drop=True))], axis=1)
    gold["has_prev"] = gold.prev_text.fillna("").str.len() > 0

    groups = ["lang", "len_bin", "role", "gender", "dyad"] + [c for c in gold.columns if c.startswith("cue_")]
    for half in ("dev", "heldout"):
        d = gold[gold.split == half]
        rows = []
        for src in ("pred_s0", "pred_ctx", "llm_v1", "llm_v2", "pred_zs"):
            dd = d[d[src].isin(VAL)]
            if len(dd):
                rows.append(dict(source=src, **metrics(dd.valence, dd[src], VAL)))
        dd = d[d.llm_v1_aro.isin(ARO)]
        rows.append(dict(source="llm_v1_arousal", **metrics(dd.arousal, dd.llm_v1_aro, ARO)))
        rows.append(dict(source="pred_s0_arousal", **metrics(d.arousal, d.pred_s0_aro, ARO)))
        pd.DataFrame(rows).to_csv(f"{OUT}/error_analysis/gold_{half}_metrics.csv", index=False)
        cms = []
        for src in ("pred_s0", "llm_v1", "llm_v2", "pred_ctx"):
            dd = d[d[src].isin(VAL)]
            if len(dd):
                cms.append(cm(dd.valence, dd[src], VAL).assign(source=src))
        pd.concat(cms).to_csv(f"{OUT}/error_analysis/gold_{half}_confusions.csv")
        ge = pd.concat([group_errors(d, "valence", "pred_s0", groups, VAL).assign(source="pred_s0"),
                        group_errors(d[d.llm_v1.isin(VAL)], "valence", "llm_v1", groups, VAL).assign(source="llm_v1")])
        ge.to_csv(f"{OUT}/error_analysis/gold_{half}_errors_by_group.csv", index=False)
        hostep = (d.assign(err=d.valence != d.pred_s0).groupby(["host", "dyad"]).agg(n=("err", "size"), err=("err", "mean"),
                  neg=("valence", lambda s: (s == "negative").sum())).reset_index())
        hostep.to_csv(f"{OUT}/error_analysis/gold_{half}_errors_by_host.csv", index=False)
        # agreement pattern: does the model err where the LLM labeler also disagrees with the human?
        dd = d[d.llm_v1.isin(VAL)]
        pd.crosstab(dd.llm_v1 == dd.valence, dd.pred_s0 == dd.valence, rownames=["llm_v1_agrees_human"],
                    colnames=["model_agrees_human"]).to_csv(f"{OUT}/error_analysis/gold_{half}_llm_vs_model_agreement.csv")
        pd.crosstab(dd.llm_v1, dd.pred_s0).to_csv(f"{OUT}/error_analysis/gold_{half}_llm_v1_vs_model.csv")
    # item-level examples: DEV HALF ONLY
    d = gold[gold.split == "dev"]
    cols = ["gold_id", "valence", "pred_s0", "llm_v1", "pred_ctx", "arousal", "pred_s0_aro", "llm_v1_aro", "role", "dyad", "lang", "prev_text", "text"]
    d[(d.valence != d.pred_s0)][cols].sort_values(["valence", "pred_s0"]).to_csv(f"{OUT}/error_analysis/dev_examples_model_errors.csv", index=False)
    d[(d.valence != d.llm_v1)][cols].sort_values(["valence", "llm_v1"]).to_csv(f"{OUT}/error_analysis/dev_examples_llm_v1_disagreements.csv", index=False)
    d[d.arousal != "medium"][cols].to_csv(f"{OUT}/error_analysis/dev_examples_non_medium_arousal.csv", index=False)
    summ["gold_n"] = {h: int((gold.split == h).sum()) for h in ("dev", "heldout")}
    summ["gold_valence_dist"] = {h: gold[gold.split == h].valence.value_counts().to_dict() for h in ("dev", "heldout")}
    summ["gold_arousal_dist"] = {h: gold[gold.split == h].arousal.value_counts().to_dict() for h in ("dev", "heldout")}
    summ["gold_lang"] = gold.lang.value_counts().to_dict()
    summ["gold_llm_v1_dist"] = gold.llm_v1.value_counts().to_dict()
    summ["gold_llm_v2_dist_heldout"] = gold.llm_v2.value_counts().to_dict()

    # ---------------- out-of-sample LLM-label errors (llm_labels3 turns were NOT used to train llm2_valence)
    lab3 = pd.read_csv(f"{S}/llm_labels3/labels_new_all.csv", low_memory=False)
    maj = pd.read_csv(f"{S}/llm_ft2/labels_majority_split.csv", low_memory=False)
    trained_keys = set(map(tuple, maj[maj.split == "train"][KEY].values))
    oos = lab3[~lab3[KEY].apply(tuple, axis=1).isin(trained_keys)].merge(
        turns[KEY + ["llm2_val", "llm2_aro"] + [c for c in turns.columns if c.startswith("cue_")] + ["lang", "len_bin", "host"]], on=KEY, how="left")
    oos = oos[oos.valence_maj.isin(VAL)]
    summ["llm_oos_n"] = int(len(oos))
    pd.DataFrame([dict(source="llm2_valence_vs_llm3_majority", **metrics(oos.valence_maj, oos.llm2_val, VAL)),
                  dict(source="llm2_valence_vs_llm3_unanimous", **metrics(oos[oos.valence_all3].valence_maj, oos[oos.valence_all3].llm2_val, VAL)),
                  dict(source="llm2_arousal_vs_llm3_majority", **metrics(oos[oos.arousal_maj.isin(ARO)].arousal_maj, oos[oos.arousal_maj.isin(ARO)].llm2_aro, ARO))]
                 ).to_csv(f"{OUT}/error_analysis/llm_oos_metrics.csv", index=False)
    cm(oos.valence_maj, oos.llm2_val, VAL).to_csv(f"{OUT}/error_analysis/llm_oos_confusion_valence.csv")
    oa = oos[oos.arousal_maj.isin(ARO)]
    cm(oa.arousal_maj, oa.llm2_aro, ARO).to_csv(f"{OUT}/error_analysis/llm_oos_confusion_arousal.csv")
    group_errors(oos, "valence_maj", "llm2_val", ["stratum", "lang", "len_bin", "dyad", "role", "valence_all3"] +
                 [c for c in oos.columns if c.startswith("cue_")], VAL).to_csv(f"{OUT}/error_analysis/llm_oos_errors_by_group.csv", index=False)

    # ---------------- why scaling did not help valence: label distribution / pass agreement by origin & stratum
    sts = pd.read_csv(f"{S}/llm_labels3/scaling_train_sets.csv", low_memory=False)
    rows = []
    for (o, st), d in sts.groupby(["origin", "stratum"], dropna=False):
        r = dict(origin=o, stratum=st, n=len(d), valence_unanimous=float(d.valence_all3.mean()), arousal_unanimous=float(d.arousal_all3.mean()))
        r.update({f"val_{c}": float((d.valence_maj == c).mean()) for c in VAL})
        r.update({f"aro_{c}": float((d.arousal_maj == c).mean()) for c in ARO})
        rows.append(r)
    pd.DataFrame(rows).to_csv(f"{OUT}/error_analysis/scaling_label_profile.csv", index=False)
    rows = []
    for s in ("in_1783", "in_3000", "in_5000"):
        d = sts[sts[s].astype(bool)]
        r = dict(set=s, n=len(d), valence_unanimous=float(d.valence_all3.mean()))
        r.update({f"val_{c}": float((d.valence_maj == c).mean()) for c in VAL})
        r.update({f"aro_{c}": float((d.arousal_maj == c).mean()) for c in ARO})
        r["dyad_MM_share"] = float((d.dyad == "MALE->MALE").mean())
        r["truncated_share"] = float(d.truncated.astype(str).str.lower().eq("true").mean())
        rows.append(r)
    pd.DataFrame(rows).to_csv(f"{OUT}/error_analysis/scaling_set_profile.csv", index=False)

    # ---------------- eligible pool
    test_eps = set(maj[maj.split == "test"].episode_id)
    val_eps = set(maj[maj.split == "val"].episode_id)
    gold_eps = set(gold.episode_id)
    prev_keys = set(map(tuple, maj[KEY].values)) | set(map(tuple, lab3[KEY].values))
    for f in (f"{S}/llm_labels/sample_meta.csv", f"{S}/llm_labels2/sample_meta.csv"):
        m = pd.read_csv(f, usecols=KEY)
        prev_keys |= set(map(tuple, m.values))
    t = turns
    t["k"] = list(zip(t.episode_id, t.turn_idx))
    t["excl_episode"] = np.select([t.episode_id.isin(test_eps), t.episode_id.isin(val_eps), t.episode_id.isin(gold_eps)],
                                  ["test", "val", "gold"], "")
    t["prev_labeled"] = t.k.isin(prev_keys)
    t["n_words"] = t.text.astype(str).str.split().str.len()
    ref = t[t.excl_episode != ""]
    ref_norm = set(ref.text.map(norm)) | set(gold.text.map(norm))
    t["exact_dup_of_heldout"] = (t.excl_episode == "") & t.text.map(norm).isin(ref_norm) & (t.n_words >= MIN_WORDS)
    cand = t[(t.excl_episode == "") & (t.n_words >= MIN_WORDS) & ~t.exact_dup_of_heldout].copy()
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    st.max_seq_length = 128
    refs = pd.concat([ref[ref.n_words >= MIN_WORDS].text, gold.text]).astype(str).tolist()
    er = st.encode(refs, batch_size=256, normalize_embeddings=True, show_progress_bar=False)
    if LIGHT:
        t["max_cos_heldout"] = np.nan          # full-pool scan deferred; pilot rows are checked below
        t["near_dup_heldout"] = False
    else:
        ec = st.encode(cand.text.astype(str).tolist(), batch_size=256, normalize_embeddings=True, show_progress_bar=False)
        mx = np.zeros(len(ec))
        for i in range(0, len(ec), 4096):
            mx[i:i + 4096] = (ec[i:i + 4096] @ er.T).max(1)
        t["max_cos_heldout"] = t.index.map(dict(zip(cand.index, mx)))
        t["near_dup_heldout"] = t.max_cos_heldout >= NEAR_DUP
    t["eligible"] = (t.excl_episode == "") & (t.n_words >= MIN_WORDS) & ~t.exact_dup_of_heldout & ~t.near_dup_heldout
    t["eligible_new"] = t.eligible & ~t.prev_labeled
    pool_cols = KEY + ["host", "dyad", "role", "gender", "n_words", "lang", "len_bin", "excl_episode", "prev_labeled",
                       "exact_dup_of_heldout", "max_cos_heldout", "near_dup_heldout", "eligible", "eligible_new",
                       "ft_neg", "ft_neu", "ft_pos", "ar_low", "ar_med", "ar_high", "gt_neg", "gt_neu", "gt_pos", "zs_valence",
                       "llm2_val", "llm2_aro", "gt_val"] + [c for c in t.columns if c.startswith("cue_")]
    t[pool_cols].to_csv(f"{OUT}/pool/eligible_pool.csv", index=False)
    e = t[t.eligible]
    pr = dict(
        corpus_turns=int(len(t)), excluded_by_episode=t.excl_episode.value_counts().to_dict(),
        episodes_excluded={"test": len(test_eps), "val": len(val_eps), "gold": len(gold_eps & set(t.episode_id))},
        short_turns_lt_min_words=int(((t.excl_episode == "") & (t.n_words < MIN_WORDS)).sum()), min_words=MIN_WORDS,
        exact_dup_of_heldout=int(t.exact_dup_of_heldout.sum()), near_dup_heldout=int(t.near_dup_heldout.sum()), near_dup_threshold=NEAR_DUP,
        eligible=int(len(e)), eligible_previously_labeled=int(e.prev_labeled.sum()), eligible_new=int(t.eligible_new.sum()),
        eligible_episodes=int(e.episode_id.nunique()), eligible_hosts=int(e.host.nunique()),
        eligible_by_dyad=e.dyad.value_counts().to_dict(), eligible_by_lang=e.lang.value_counts().to_dict(),
        eligible_llm2_valence=e.llm2_val.value_counts().to_dict(), eligible_llm2_arousal=e.llm2_aro.value_counts().to_dict(),
        eligible_top_host_share=float(e.host.value_counts(normalize=True).iloc[0]),
        eligible_words_total=int(e.n_words.sum()),
        near_dup_scan="pilot rows only (--light)" if LIGHT else "full pool",
    )
    json.dump(pr, open(f"{OUT}/pool/pool_report.json", "w"), indent=2, default=str)

    # ---------------- pilot sample
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("models/llm2_valence")

    def condense(text):
        n = lambda s: len(tok(s)["input_ids"])
        if n(text) <= MAX_TOK:
            return text, False
        w = text.split()
        lo, hi = 2, len(w)
        while lo < hi:
            k = (lo + hi + 1) // 2
            s = " ".join(w[:(k + 1) // 2]) + " [...] " + " ".join(w[-(k // 2):])
            lo, hi = (k, hi) if n(s) <= MAX_TOK else (lo, k - 1)
        return " ".join(w[:(lo + 1) // 2]) + " [...] " + " ".join(w[-(lo // 2):]), True

    new = t[t.eligible_new].copy()
    new["dis"] = ((new.llm2_val != new.gt_val) | (np.sign(new.zs_valence.fillna(0).round(1)) != np.sign((new.ft_pos - new.ft_neg).round(1)))).astype(int)
    new["neg_score"] = new[["ft_neg", "gt_neg"]].max(1)
    strata = [  # name, candidate mask, ranking column (desc) or None = random, quota, top-K window
        ("neg", new.neg_score >= 0.30, "neg_score", 130, 2500),
        ("pos", new.ft_pos >= 0.50, "ft_pos", 100, 3000),
        ("neu", (new.ft_neu >= 0.90) & (new.gt_neu >= 0.80), None, 60, None),
        ("aro_high", new.ar_high >= 0.10, "ar_high", 110, 2500),
        ("aro_low", new.ar_low >= 0.10, "ar_low", 110, 2500),
        ("aro_med", new.ar_med >= 0.90, None, 40, None),
        ("disagree", (new.llm2_val != new.gt_val) & (new.n_words >= 6), None, 120, None),
        ("random", pd.Series(True, index=new.index), None, 150, None),
    ]
    taken, ep_n, host_n, sel = set(), {}, {}, []
    EP_CAP, HOST_CAP = 12, 0.25
    total_target = sum(s[3] for s in strata) + 120
    for name, mask, col, q, K in strata:
        c = new[mask & ~new.index.isin(taken)]
        if col is not None:
            c = c.sort_values(col, ascending=False).head(K)
        n_cand = len(c)
        c = c.sample(frac=1, random_state=int(rng.integers(1e9)))
        got = 0
        for i, r in c.iterrows():
            if got >= q:
                break
            if ep_n.get(r.episode_id, 0) >= EP_CAP or host_n.get(r.host, 0) >= HOST_CAP * total_target:
                continue
            taken.add(i); ep_n[r.episode_id] = ep_n.get(r.episode_id, 0) + 1; host_n[r.host] = host_n.get(r.host, 0) + 1
            sel.append(dict(idx=i, stratum=name, stratum_candidates=n_cand, stratum_window=K or n_cand))
            got += 1
    # relabel set: previously labeled TRAIN turns (comparison of revised vs. old labels)
    oldl = pd.concat([maj[maj.split == "train"][KEY + ["valence_maj", "valence_all3", "arousal_maj", "arousal_all3"]],
                      lab3[KEY + ["valence_maj", "valence_all3", "arousal_maj", "arousal_all3"]]]).drop_duplicates(KEY)
    old = t[t.eligible & t.prev_labeled].reset_index().merge(oldl, on=KEY).set_index("index")
    for flag, q in ((True, 60), (False, 60)):
        c = old[(old.valence_all3.astype(str).str.lower() == str(flag).lower()) & ~old.index.isin(taken)].sample(frac=1, random_state=int(rng.integers(1e9)))
        got = 0
        for i, r in c.iterrows():
            if got >= q:
                break
            if ep_n.get(r.episode_id, 0) >= EP_CAP or host_n.get(r.host, 0) >= HOST_CAP * total_target:
                continue
            taken.add(i); ep_n[r.episode_id] = ep_n.get(r.episode_id, 0) + 1; host_n[r.host] = host_n.get(r.host, 0) + 1
            sel.append(dict(idx=i, stratum=f"relabel_old_{'unanimous' if flag else 'split'}", stratum_candidates=len(c), stratum_window=len(c)))
            got += 1
    sel = pd.DataFrame(sel)
    p = t.loc[sel.idx].reset_index(drop=True)
    p = pd.concat([p, sel.drop(columns="idx").reset_index(drop=True)], axis=1)
    # near-duplicate check of the selected rows against every held-out / gold turn
    ep_ = st.encode(p.text.astype(str).tolist(), batch_size=256, normalize_embeddings=True, show_progress_bar=False)
    p["max_cos_heldout"] = (ep_ @ er.T).max(1)
    n_nd = int((p.max_cos_heldout >= NEAR_DUP).sum())
    p = p[p.max_cos_heldout < NEAR_DUP].reset_index(drop=True)
    p = p.merge(oldl.rename(columns={c: f"old_{c}" for c in ["valence_maj", "valence_all3", "arousal_maj", "arousal_all3"]}), on=KEY, how="left")
    cd = [condense(str(x)) for x in p.text]
    p["text_full"] = p.text
    p["text"], p["truncated"] = [c[0] for c in cd], [c[1] for c in cd]
    p = p.sample(frac=1, random_state=SEED).reset_index(drop=True)
    p["item_id"] = [f"v3p_{i:04d}" for i in range(1, len(p) + 1)]
    keep = ["item_id"] + KEY + ["host", "dyad", "role", "gender", "n_words", "lang", "stratum", "stratum_candidates", "stratum_window",
                                "truncated", "ft_neg", "ft_neu", "ft_pos", "ar_low", "ar_med", "ar_high", "gt_neg", "gt_neu", "gt_pos",
                                "zs_valence", "llm2_val", "llm2_aro", "gt_val", "max_cos_heldout", "old_valence_maj", "old_valence_all3", "old_arousal_maj",
                                "old_arousal_all3", "prev2_text", "prev_text", "text", "next_text", "text_full"]
    p[keep].to_csv(f"{OUT}/pilot/pilot_manifest.csv", index=False)
    CH = 118
    for j, i in enumerate(range(0, len(p), CH)):
        c = p.iloc[i:i + CH]
        c[["item_id", "prev_text", "text"]].to_csv(f"{OUT}/pilot/chunks_base/chunk_{j:02d}.csv", index=False)
        c[["item_id", "prev2_text", "prev_text", "text", "next_text"]].to_csv(f"{OUT}/pilot/chunks_ctx/chunk_{j:02d}.csv", index=False)
    json.dump(dict(n=len(p), by_stratum=p.stratum.value_counts().to_dict(), episodes=int(p.episode_id.nunique()),
                   hosts=int(p.host.nunique()), max_host_share=float(p.host.value_counts(normalize=True).iloc[0]),
                   by_dyad=p.dyad.value_counts().to_dict(), by_lang=p.lang.value_counts().to_dict(),
                   truncated=int(p.truncated.sum()), chunk_size=CH, near_dup_dropped=n_nd,
                   max_cos_heldout_max=float(p.max_cos_heldout.max()), seed=SEED, ep_cap=EP_CAP, host_cap=HOST_CAP,
                   llm2_val_dist=p.llm2_val.value_counts().to_dict(), llm2_aro_dist=p.llm2_aro.value_counts().to_dict()),
              open(f"{OUT}/pilot/pilot_report.json", "w"), indent=2, default=str)

    # ---------------- gold-dev prompt-comparison inputs (no labels)
    if os.path.exists(f"{OUT}/gold_dev/key.csv"):     # already prepared (annotators may be reading it)
        json.dump(summ, open(f"{OUT}/error_analysis/summary.json", "w"), indent=2, default=str)
        print("gold_dev inputs exist; left unchanged"); print(json.dumps(pr, indent=1, default=str))
        return
    gd = gold[gold.split == "dev"].merge(t[KEY + ["prev2_text", "next_text"]], on=KEY, how="left")
    gd = gd.sample(frac=1, random_state=SEED + 1).reset_index(drop=True)
    gd["item_id"] = [f"gd_{i:03d}" for i in range(1, len(gd) + 1)]
    gd[["item_id", "gold_id"]].to_csv(f"{OUT}/gold_dev/key.csv", index=False)
    for j, i in enumerate(range(0, len(gd), 103)):
        c = gd.iloc[i:i + 103]
        c[["item_id", "prev_text", "text"]].to_csv(f"{OUT}/gold_dev/chunks_base/chunk_{j:02d}.csv", index=False)
        c[["item_id", "prev2_text", "prev_text", "text", "next_text"]].to_csv(f"{OUT}/gold_dev/chunks_ctx/chunk_{j:02d}.csv", index=False)
    summ["gold_dev_items"] = int(len(gd))
    summ["sha256_pilot_manifest"] = hashlib.sha256(open(f"{OUT}/pilot/pilot_manifest.csv", "rb").read()).hexdigest()
    json.dump(summ, open(f"{OUT}/error_analysis/summary.json", "w"), indent=2, default=str)
    print(json.dumps(summ, indent=1, default=str)[:3000])
    print(json.dumps(pr, indent=1, default=str))


if __name__ == "__main__":
    main()
