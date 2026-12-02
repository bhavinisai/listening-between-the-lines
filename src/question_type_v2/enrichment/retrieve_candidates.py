#!/usr/bin/env python3
"""
Minority-class enrichment, PILOT step 1: fold-safe candidate retrieval for
professional and challenge questions (CPU only, no model training).

Retrieval signals are used ONLY to rank questions for labeling. No label is
ever assigned from them; every candidate is labeled blind under the frozen v2
rules (documentation/question_type_labeling_v2.md).

Eligible pool (all rules applied before any scoring):
    * dev hosts only (host_split.csv); every test host is excluded
    * never sampled before (not in labeling_manifest.csv: dev, test or gold rows)
    * not an exact normalised-text duplicate of any test-host, gold or already
      labeled question, and not a near-duplicate (MiniLM cosine >= NEAR_DUP)
    * not from an episode that contains a gold question (stricter than v2)
    * at least 3 words; one row per normalised text
Existing files are read only. Nothing in train_dev / test_llm / gold changes.

Signals (per target class T in {professional, challenge}):
    proto  cosine to invented prototype questions written from the v2 rules
           minus 0.5 x cosine to invented "look-alike but not T" prototypes
           (label-free)
    lex    weighted regex cues on the question (+ previous sentence for
           challenge), English and romanised Hindi (label-free)
    knn    similarity-weighted share of T among the 10 nearest LABELED dev
           questions from the candidate's OWN cross-validation fold only
           (fold = E1 host fold). A candidate from fold f is only ever used to
           train models evaluated on folds g != f, so its selection uses only
           labels that are also training labels for those models.
    v1     old v1 classifier: confidence if it predicted T, else 0
           (v1 never saw v2 labels; same signal the original dev sample used)
    score  mean of the four percentile ranks

Pilot sample: per target class, 25 rows from each of six strata so that the
pilot measures which signal works (the four signals are nearly uncorrelated):
    combo_top  top 400 by combined score      combo_mid  combined ranks 401-2000
    proto_top / lex_top / knn_top / v1_top    top 400 by that single signal
    (v1_top reproduces the previous retrieval method on the same pool)
with diversity limits (<= 2 rows per episode across the whole pilot, <= 35%
from one host per stratum, no two pilot rows with cosine > 0.85), strata
disjoint, plus 40 uniformly random eligible rows (control). Rows are
shuffled into two independent orderings (passes A and B); labelers see only
qid, text, prev_sentence, prev_turn_tail.

Outputs (results/question_type_v2/enrichment_pilot/):
    eligible_scored.csv     every eligible question with its signals and ranks
    pilot_manifest.csv      pilot rows + stratum / band / signals (hidden from labelers)
    pilotA_chunk_k.csv, pilotB_chunk_k.csv
    retrieval_log.json      counts at every exclusion step, seeds, guideline hash
"""

import hashlib
import json
import os
import re

import numpy as np
import pandas as pd

D = "results/question_type_v2"
OUT = f"{D}/enrichment_pilot"
GUIDE = "documentation/question_type_labeling_v2.md"
EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 20261125
NEAR_DUP = 0.92
STRATA = ["combo_top", "proto_top", "lex_top", "knn_top", "v1_top", "combo_mid"]
N_PER_BAND, N_CONTROL, CHUNK = 25, 40, 120
TARGETS = ["professional", "challenge"]

# Invented prototypes, written from the v2 rule text (not taken from any dataset).
PROTO = {
    "professional": [
        "Why did you decide to leave your job and start your own company?",
        "How did you raise money for your startup in the early days?",
        "What was the hardest decision you made as a CEO?",
        "How did you get your first role as an actor?",
        "How do you choose which films to sign?",
        "What does your team look like and how do you hire?",
        "How did you grow your channel from zero subscribers?",
        "What mistakes did you make while scaling your business?",
        "Why did you choose to become a doctor and not an engineer?",
        "How do you price your product for Indian customers?",
        "What was your first job after college?",
        "How did your brand survive when the funding dried up?",
        "When you were offered that role, why did you accept it?",
        "How do you decide what content to make for your audience?",
        "What is your strategy for the next five years of the company?",
        "How did you convince the investors to back you?",
        "What did you learn from your first failed venture?",
        "How much did your first business make in its first year?",
        "Why did you shut down that product line?",
        "How do you balance your coaching practice with your clients' demands?",
    ],
    "professional_neg": [
        "How does the stock market work?",
        "What can India do to fix unemployment?",
        "How did it feel when your father passed away?",
        "Tell me about your childhood.",
        "What is the future of artificial intelligence?",
        "Who is your favourite cricketer?",
    ],
    "challenge": [
        "But isn't that exactly the opposite of what you said earlier?",
        "Where is the evidence for that claim?",
        "How can you say that when the data shows the reverse?",
        "Don't you think you're being hypocritical here?",
        "Why did you fail to deliver what you promised?",
        "But aren't you just making excuses for the government?",
        "Isn't that a very convenient story for someone in your position?",
        "How do you justify charging people that much?",
        "You said you never took money, so how do you explain this payment?",
        "Why should anyone believe you after what happened?",
        "Aren't you contradicting yourself?",
        "But how is that fair to the people who lost their jobs?",
        "Isn't this just propaganda?",
        "What right do you have to tell others how to live?",
        "But you've never actually run a business, have you?",
        "I asked you a direct question, why are you avoiding it?",
        "Really, do you honestly expect people to believe that?",
        "But doesn't your own research say the opposite?",
        "Isn't that misleading your followers?",
        "Lekin aap ne pehle toh kaha tha ki aisa nahi hoga?",
    ],
    "challenge_neg": [
        "Why did you start acting?",
        "How does this technology work?",
        "Why do people like spicy food?",
        "Do you think the economy will grow next year?",
        "What happened next?",
        "Why is this so popular in India?",
    ],
}

LEX = {
    "professional": [
        (r"\byour (company|business|startup|start-up|brand|firm|fund|team|employees|clients?|customers?|investors?|"
         r"revenue|product|products|app|film|films|movie|movies|show|channel|content|audience|career|job|role|work|"
         r"practice|agency|restaurant|book|books|venture|portfolio|label|studio|podcast)\b", 2.0),
        (r"\bas an? (founder|ceo|entrepreneur|investor|actor|actress|doctor|lawyer|director|creator|youtuber|"
         r"athlete|player|coach|author|writer|singer|comedian|chef|politician|journalist)\b", 2.0),
        (r"\bhow did you (start|build|scale|grow|raise|hire|launch|get into|get your|break into|land|pitch|fund)\b", 2.0),
        (r"\b(why did you|what made you) (quit|leave|join|start|choose|pick|switch|sign|shut|sell|move into)\b", 1.5),
        (r"\b(funding|valuation|revenue|profit|margin|salary|investor|series [ab]|ipo|pitch|hiring|layoffs?|"
         r"clients?|career|profession|industry|producer|director|role|project|deal|contract|brand)\b", 1.0),
        (r"\b(first|next) (job|film|movie|startup|company|role|deal|project|show|book)\b", 1.0),
        (r"\b(aapka|aapki|aapke) (business|company|kaam|career|brand|channel)\b", 2.0),
    ],
    "challenge": [
        (r"^\s*(but|so|and)?\s*(isn't|aren't|wasn't|weren't|doesn't|don't|didn't|won't|wouldn't|shouldn't|can't|"
         r"couldn't) (that|this|it|you|they|he|she|we)\b", 1.0),
        (r"^\s*but\b", 1.0),
        (r"\bhow (can|could|do|would) you (say|claim|justify|defend|explain|call|expect|ignore|blame)\b", 2.5),
        (r"\b(evidence|proof|prove|data|research) (for|of|that|behind)\b|\bwhere('s| is) the (evidence|proof|data)\b", 2.0),
        (r"\b(contradict|contradiction|hypocri|double standard|unfair|propaganda|misleading|mislead|excuse|"
         r"blame|fault|lie|lying|lied|dishonest|defend|justify|irresponsible|wrong)\w*", 2.0),
        (r"\b(you (just )?said|you told|earlier you|you claimed|you keep saying|you are saying|you're saying)\b", 1.5),
        (r"\b(are you sure|seriously|come on|really\?|honestly)\b", 1.0),
        (r"\b(why should|why would anyone|what right|who gave you)\b", 1.5),
        (r"\b(lekin|par|magar) .*\b(kyun|kyon|kaise)\b|\bsach mein\b|\baisa kyun\b", 1.5),
    ],
}


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(t).lower())).strip()


def lex_score(texts, rules):
    s = np.zeros(len(texts))
    for pat, w in rules:
        s += w * texts.str.contains(pat, case=False, regex=True).values
    return s


def pct_rank(x):
    return pd.Series(x).rank(pct=True, method="average").values


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    log = {"seed": SEED, "embedding_model": EMB_MODEL, "near_dup_cosine": NEAR_DUP,
           "guideline": GUIDE, "guideline_sha256": hashlib.sha256(open(GUIDE, "rb").read()).hexdigest()}

    pool = pd.read_csv(f"{D}/pool_host_questions.csv", low_memory=False)
    hs = pd.read_csv(f"{D}/host_split.csv")
    man = pd.read_csv(f"{D}/labeling_manifest.csv", usecols=["qid"])
    dev = pd.read_csv(f"{D}/train_dev.csv")
    gold = pd.read_csv("gold_work/gold_full.csv")
    folds = pd.read_csv(f"{D}/experiments/E1_base_nocontext_cw/oof_predictions.csv", usecols=["qid", "host_id", "fold"])
    host_fold = folds.drop_duplicates("host_id").set_index("host_id").fold
    assert folds.groupby("host_id").fold.nunique().max() == 1

    pool["split"] = pool.host_id.map(hs.set_index("host_id").split)
    test_norm = set(pool.loc[pool.split == "test", "text_norm"])
    gold_norm = set(gold.text.map(norm))
    labeled_norm = set(pool.loc[pool.qid.isin(man.qid), "text_norm"]) | set(dev.text.map(norm))
    gold_eps = set(pool.loc[pool.text_norm.isin(gold_norm), "episode_id"])

    c = pool[pool.split == "dev"].copy(); log["n_dev_host_questions"] = len(c)
    c = c[~c.qid.isin(man.qid)]; log["after_not_previously_sampled"] = len(c)
    c = c[~c.text_norm.isin(test_norm | gold_norm | labeled_norm)]; log["after_exact_dup_exclusion"] = len(c)
    c = c[~c.episode_id.isin(gold_eps)]; log["after_gold_episode_exclusion"] = len(c)
    c = c[c.text.str.split().str.len() >= 3]; log["after_min_3_words"] = len(c)
    c = c.drop_duplicates("text_norm").reset_index(drop=True); log["after_within_pool_dedup"] = len(c)
    assert c.host_id.isin(host_fold.index).all()
    c["fold"] = c.host_id.map(host_fold).astype(int)

    # embeddings (CPU)
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer(EMB_MODEL, device="cpu")
    st.max_seq_length = 64  # questions are short; prototypes too

    def enc(s, cache=None):
        s = list(map(str, s))
        key = hashlib.sha256("\n".join(s).encode()).hexdigest()[:16]
        path = f"{OUT}/emb_cache_{cache}_{key}.npy" if cache else None
        if path and os.path.exists(path):
            return np.load(path)
        v = st.encode(s, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        if path:
            np.save(path, v)
        return v

    E = enc(c.text, "eligible")
    ref = pd.concat([pool.loc[pool.split == "test", ["text"]], gold[["text"]], dev[["text"]]], ignore_index=True)
    R = enc(ref.text, "reference")
    maxsim = np.concatenate([(E[i:i + 2000] @ R.T).max(1) for i in range(0, len(E), 2000)])
    keep = maxsim < NEAR_DUP
    log["near_dup_removed"] = int((~keep).sum())
    c, E = c[keep].reset_index(drop=True), E[keep]
    log["n_eligible"] = len(c)

    dE = enc(dev.text, "dev")
    dev_fold = dev.qid.map(folds.set_index("qid").fold).values
    dev_lab = np.asarray(dev.label.astype(str).tolist(), dtype=object)
    texts_q = c.text.astype(str)
    texts_qc = c.prev_sentence.fillna("").astype(str) + " || " + texts_q

    for T in TARGETS:
        P, N = enc(PROTO[T]), enc(PROTO[T + "_neg"])
        c[f"{T}_proto"] = (E @ P.T).max(1) - 0.5 * (E @ N.T).max(1)
        c[f"{T}_lex"] = lex_score(texts_q if T == "professional" else texts_qc, LEX[T])
        knn = np.zeros(len(c))
        for f in range(5):
            mc, md = (c.fold == f).values, dev_fold == f
            S = E[mc] @ dE[md].T
            idx = np.argsort(-S, axis=1)[:, :10]
            sims = np.take_along_axis(S, idx, 1).clip(min=0)
            hit = (dev_lab[md][idx] == T)
            knn[mc] = (sims * hit).sum(1) / np.maximum(sims.sum(1), 1e-9)
        c[f"{T}_knn"] = knn
    # v1 predictions (label-free w.r.t. v2): match on episode + normalised text
    v1 = pd.read_csv("results/question_type_analysis/question_classification.csv", low_memory=False)
    v1 = v1[v1.asker_role.str.upper() == "HOST"].assign(text_norm=lambda x: x.text.map(norm))
    v1 = v1.drop_duplicates(["episode_id", "text_norm"])[["episode_id", "text_norm", "predicted_type", "confidence"]]
    c = c.merge(v1, on=["episode_id", "text_norm"], how="left")
    log["v1_matched"] = int(c.predicted_type.notna().sum())
    for T in TARGETS:
        c[f"{T}_v1"] = np.where(c.predicted_type == T, c.confidence.fillna(0), 0.0)
        c[f"{T}_score"] = np.mean([pct_rank(c[f"{T}_{s}"]) for s in ["proto", "lex", "knn", "v1"]], axis=0)
        c[f"{T}_rank"] = c[f"{T}_score"].rank(ascending=False, method="first").astype(int)
    cols = ["qid", "episode_id", "host_id", "fold", "host_gender", "guest_gender", "text", "prev_sentence",
            "prev_turn_tail", "predicted_type"] + [f"{T}_{s}" for T in TARGETS for s in
                                                    ["proto", "lex", "knn", "v1", "score", "rank"]]
    c[cols].rename(columns={"predicted_type": "v1_pred"}).to_csv(f"{OUT}/eligible_scored.csv", index=False)

    # ---- diverse pilot sample
    pos = {q: i for i, q in enumerate(c.qid)}
    chosen, ep_count, rows = [], {}, []

    def ok(i):
        if ep_count.get(c.episode_id[i], 0) >= 2:
            return False
        return not chosen or (E[chosen] @ E[i]).max() <= 0.85

    for T in TARGETS:
        for band in STRATA:
            sig = "score" if band.startswith("combo") else band.split("_")[0]
            # random tie-breaking, then stable sort by the stratum's signal
            shuf = c.iloc[rng.permutation(len(c))]
            order = shuf.sort_values(f"{T}_{sig}", ascending=False, kind="stable")
            lo, hi = (400, 2000) if band == "combo_mid" else (0, 400)
            seg = order.iloc[lo:hi]
            seg = seg[seg[f"{T}_{sig}"] > 0] if sig in ("lex", "v1") else seg
            seg = seg.iloc[rng.permutation(len(seg))]
            got, host_n = [], {}
            for q in seg.qid:
                i = pos[q]
                if i in chosen or host_n.get(c.host_id[i], 0) >= 0.35 * N_PER_BAND or not ok(i):
                    continue
                chosen.append(i); got.append(i)
                ep_count[c.episode_id[i]] = ep_count.get(c.episode_id[i], 0) + 1
                host_n[c.host_id[i]] = host_n.get(c.host_id[i], 0) + 1
                rows.append(dict(qid=q, stratum=f"{T}_{band}", target=T, band=band))
                if len(got) == N_PER_BAND:
                    break
    rest = [i for i in rng.permutation(len(c)) if i not in chosen]
    n = 0
    for i in rest:
        if not ok(i):
            continue
        chosen.append(i); ep_count[c.episode_id[i]] = ep_count.get(c.episode_id[i], 0) + 1
        rows.append(dict(qid=c.qid[i], stratum="control_random", target="none", band="random")); n += 1
        if n == N_CONTROL:
            break
    pm = pd.DataFrame(rows).merge(c[cols].rename(columns={"predicted_type": "v1_pred"}), on="qid")
    assert pm.qid.is_unique and not pm.host_id.isin(hs[hs.split == "test"].host_id).any()
    pm.to_csv(f"{OUT}/pilot_manifest.csv", index=False)
    show = pm[["qid", "text", "prev_sentence", "prev_turn_tail"]]
    for tag, s in [("A", 1), ("B", 2)]:
        sh = show.sample(frac=1, random_state=SEED + s).reset_index(drop=True)
        for k in range(0, len(sh), CHUNK):
            sh.iloc[k:k + CHUNK].to_csv(f"{OUT}/pilot{tag}_chunk_{k // CHUNK}.csv", index=False)
    log["pilot"] = pm.stratum.value_counts().sort_index().to_dict()
    log["pilot_hosts"] = pm.host_id.value_counts().to_dict()
    log["pilot_folds"] = pm.fold.value_counts().sort_index().to_dict()
    json.dump(log, open(f"{OUT}/retrieval_log.json", "w"), indent=2, default=int)
    print(json.dumps(log, indent=2, default=int))


if __name__ == "__main__":
    main()
