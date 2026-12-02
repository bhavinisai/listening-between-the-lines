#!/usr/bin/env python3
"""
Human adaptation of the valence scorer, step 0: frozen host-grouped folds on the
400-turn human gold sheet, inner-split class coverage, and exact-text leakage checks.

Folds: StratifiedGroupKFold(5, shuffle=True, random_state=0) on valence, grouped by host
(host = the question-type pool's host_id for the episode). Every method is evaluated on
these folds. Inner splits for any fitted step = leave-one-training-fold-out over the four
outer training folds (so inner folds are host-grouped too).

Outputs (results/sentiment/human_adapt/): gold_folds.csv, fold_coverage.csv, leakage_checks.json
NOTE: the gold sheet informed earlier development (model choice, fine-tuning settings, the
v2 labeling prompt); results on it are cross-validated development estimates, not an
independent held-out test.
"""

import json
import os
import re

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

S = "results/sentiment"
OUT = f"{S}/human_adapt"
V = ["negative", "neutral", "positive"]


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(t).lower())).strip()


def main():
    os.makedirs(OUT, exist_ok=True)
    g = pd.read_csv(f"{S}/gold_sheet_labeled.csv")
    hosts = pd.read_csv("results/question_type_v2/pool_host_questions.csv", usecols=["episode_id", "host_id"],
                        low_memory=False).drop_duplicates("episode_id").set_index("episode_id").host_id
    g["host"] = g.episode_id.map(hosts)
    assert g.host.notna().all() and g.valence.isin(V).all() and g.gold_id.is_unique
    g["fold"] = -1
    for f, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(g, g.valence, g.host)):
        g.loc[g.index[te], "fold"] = f
    assert (g.groupby("host").fold.nunique() == 1).all()
    g[["gold_id", "episode_id", "host", "dyad", "role", "fold"]].to_csv(f"{OUT}/gold_folds.csv", index=False)

    cov = []
    for f in range(5):
        cov.append(dict(level="outer", outer=f, part="test", **g[g.fold == f].valence.value_counts().reindex(V, fill_value=0).to_dict()))
        tr = [k for k in range(5) if k != f]
        for v in tr:
            cov.append(dict(level="inner", outer=f, part=f"val(fold {v})",
                            **g[g.fold == v].valence.value_counts().reindex(V, fill_value=0).to_dict()))
            cov.append(dict(level="inner", outer=f, part=f"train(excl {v})",
                            **g[g.fold.isin([k for k in tr if k != v])].valence.value_counts().reindex(V, fill_value=0).to_dict()))
    cov = pd.DataFrame(cov); cov.to_csv(f"{OUT}/fold_coverage.csv", index=False)

    lab = pd.read_csv(f"{S}/llm_ft2/labels_majority_split.csv", usecols=["turn_id", "episode_id", "text", "split"])
    sc = pd.read_csv(f"{S}/llm_labels3/scaling_train_sets.csv", usecols=["turn_id", "episode_id", "text", "in_1783"])
    gn = g.text.map(norm)
    sets = {"valence_1783_seed2_train": sc[sc.in_1783 == 1], "llm2_valence_train(train+val)": lab[lab.split.isin(["train", "val"])],
            "llm_test": lab[lab.split == "test"], "llm_val": lab[lab.split == "val"]}
    chk = {"gold_rows": len(g), "gold_hosts": int(g.host.nunique()), "gold_episodes": int(g.episode_id.nunique()),
           "gold_duplicate_texts": int(gn.duplicated().sum()),
           "min_negatives_outer_test": int(cov[(cov.level == "outer")].negative.min()),
           "min_negatives_inner_val": int(cov[cov.part.str.startswith("val")].negative.min()),
           "min_negatives_inner_train": int(cov[cov.part.str.startswith("train")].negative.min()),
           "min_positives_inner_val": int(cov[cov.part.str.startswith("val")].positive.min())}
    for k, d in sets.items():
        dn = set(d.text.map(norm))
        chk[f"gold_text_in_{k}"] = int(gn.isin(dn).sum())
        chk[f"gold_episode_in_{k}"] = int(g.episode_id.isin(set(d.episode_id)).sum())
    chk["gold_ids_with_text_overlap"] = sorted(g.gold_id[gn.isin(set().union(*[set(d.text.map(norm)) for d in sets.values()]))].tolist())
    json.dump(chk, open(f"{OUT}/leakage_checks.json", "w"), indent=2)
    print(json.dumps(chk, indent=2))
    print(g.groupby("fold").agg(n=("gold_id", "size"), hosts=("host", "nunique")).join(
        pd.crosstab(g.fold, g.valence)).to_string())


if __name__ == "__main__":
    main()
