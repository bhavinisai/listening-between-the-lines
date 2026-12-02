#!/usr/bin/env python3
"""Transition and event construction for the revised sentiment dynamics. Pure functions of a turn table with columns
episode_id, turn_idx, role, gender, dyad, valence, valence_label, arousal (and raw_idx when available)."""
import numpy as np
import pandas as pd

KEEP = ["role", "gender", "valence", "valence_label", "arousal", "raw_idx", "speaker"]


def transitions(df):
    """Every consecutive pair inside an episode; kind = cross / same speaker role. prev_* = earlier turn."""
    d = df.sort_values(["episode_id", "turn_idx"], kind="stable").reset_index(drop=True)
    assert not d.duplicated(["episode_id", "turn_idx"]).any(), "duplicate turns"
    g = d.groupby("episode_id", sort=False)
    for c in [c for c in KEEP if c in d] + ["turn_idx"]:
        d["prev_" + c] = g[c].shift(1)
    d = d[d.prev_turn_idx.notna()].copy()
    assert (d.turn_idx - d.prev_turn_idx == 1).all(), "non-consecutive turn index inside an episode"
    d["kind"] = np.where(d.role == d.prev_role, "same", "cross")
    if "speaker" in d:
        assert ((d.speaker == d.prev_speaker) == (d.kind == "same")).all(), "speaker identity and role disagree"
    if "raw_idx" in d:
        d["raw_gap"] = d.raw_idx - d.prev_raw_idx
        assert (d.raw_gap >= 1).all()
        # merged transcripts alternate speakers, so a cross pair is truly adjacent iff raw_gap == 1
        d["strict"] = (d.raw_gap == 1) & (d.kind == "cross")
    d["dv"], d["da"] = d.valence - d.prev_valence, d.arousal - d.prev_arousal
    return d


def recovery_events(tr, thr=-.25, lift=.25, rule="label"):
    """One row per negative turn that has a following turn. rule: label = argmax negative AND valence <= thr (original); thr = valence <= thr."""
    neg = lambda v, l: (v <= thr) & ((l == "negative") if rule == "label" else True)
    e = tr[neg(tr.prev_valence, tr.prev_valence_label)].copy()
    e["next_neg"] = neg(e.valence, e.valence_label)
    e["immediate"] = ((~e.next_neg) & (e.dv >= lift)).astype(int)
    return e


def runs(df, col, sd, sign=1, cross_only=True, min_len=3):
    """Maximal strictly monotone runs; with cross_only every step must change speaker. Same scan rule as the original code."""
    out = []
    for ep, g in df.sort_values(["episode_id", "turn_idx"], kind="stable").groupby("episode_id", sort=False):
        x = sign * g[col].values; r = g.role.values; i = 0
        while i < len(g) - 1:
            j = i
            while j + 1 < len(g) and x[j + 1] > x[j] and (not cross_only or r[j + 1] != r[j]):
                j += 1
            if j - i + 1 >= min_len and x[j] - x[i] >= sd:
                out.append(dict(episode_id=ep, start=int(g.turn_idx.values[i]), length=j - i + 1, change=sign * (x[j] - x[i])))
            i = max(j, i + 1)
    return pd.DataFrame(out, columns=["episode_id", "start", "length", "change"])


def first_recoverer(df, thr=-.25, window=3):
    """For each negative turn (label rule): who gives the first non-negative turn within `window`: other / same / none."""
    out = []
    for ep, g in df.sort_values(["episode_id", "turn_idx"], kind="stable").groupby("episode_id", sort=False):
        n = ((g.valence_label == "negative") & (g.valence <= thr)).values; r = g.role.values; dy = g.dyad.values[0]
        for i in np.flatnonzero(n):
            if i + 1 >= len(g):
                continue
            w = [k for k in range(i + 1, min(i + 1 + window, len(g))) if not n[k]]
            out.append((ep, dy, r[i], r[i + 1], "none" if not w else ("other" if r[w[0]] != r[i] else "same")))
    return pd.DataFrame(out, columns=["episode_id", "dyad", "neg_role", "next_role", "recoverer"])
