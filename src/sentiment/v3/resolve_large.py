#!/usr/bin/env python3
"""
Resumable resolution of large-scale v3 annotations (CPU).

  python resolve_large.py status                 -> per set/pass: valid, missing and invalid chunks (todo list)
  python resolve_large.py adjin  --set DEV       -> adjudication input (pass disagreements; anonymised, random order)
  python resolve_large.py resolve --set DEV ...  -> resolved labels (+ soft votes, confidence, provenance)
  python resolve_large.py datasets               -> training/dev CSVs for train_v3.py from all resolved sets

Layout (results/sentiment/v3/large/):
  chunks/<set>/chunk_XXX.csv                       inputs
  labels/<set>/A_sonnet/chunk_XXX.csv              pass A (Claude Sonnet, P3a)
  labels/<set>/B_opus/chunk_XXX.csv                pass B (Claude Opus, P3a)
  labels/<set>/adj_fable/adj_XXX.csv               adjudication (Claude Fable) of disagreement rows
  resolved/<set>.csv                               final labels
A chunk counts as complete only if it validates (same ids, valid labels/confidence/ambiguity codes).
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

B = "results/sentiment/v3/large"
VAL = ["negative", "neutral", "positive"]
ARO = ["low", "medium", "high"]
AMB = {"topic_vs_tone", "politeness", "sarcasm_humor", "disagreement", "question", "mixed", "reported",
       "context_needed", "noise", "language", "intensity", "none"}
PASSES = {"A_sonnet": "claude-sonnet (P3a v3.0)", "B_opus": "claude-opus (P3a v3.0)"}
ADJ_CH = 120


def read_chunk(path):
    x = pd.read_csv(path, dtype=str)
    x.columns = [c.strip().lower() for c in x.columns]
    return x.apply(lambda s: s.str.strip().str.lower() if s.name != "item_id" else s.str.strip())


def valid(lab_path, in_path, adj=False):
    if not os.path.exists(lab_path):
        return False, "missing"
    try:
        x, i = read_chunk(lab_path), pd.read_csv(in_path, dtype=str)
    except Exception as e:  # noqa: BLE001
        return False, f"unreadable: {e}"[:80]
    if list(x.item_id) != list(i.item_id):
        return False, f"ids differ ({len(x)} vs {len(i)})"
    okv = x.valence.isin(VAL + (["unresolved"] if adj else [])).all()
    oka = x.arousal.isin(ARO + (["unresolved"] if adj else [])).all()
    if not (okv and oka):
        return False, "bad labels"
    if not adj and not (x.valence_conf.isin(["1", "2", "3"]).all() and x.arousal_conf.isin(["1", "2", "3"]).all()
                        and x.ambiguity.isin(AMB).all()):
        return False, "bad conf/ambiguity"
    return True, "ok"


def status():
    rows = []
    for sdir in sorted(glob.glob(f"{B}/chunks/*")):
        s = os.path.basename(sdir)
        for ch in sorted(glob.glob(f"{sdir}/chunk_*.csv")):
            for p in PASSES:
                ok, why = valid(f"{B}/labels/{s}/{p}/{os.path.basename(ch)}", ch)
                rows.append(dict(set=s, chunk=os.path.basename(ch), pass_=p, ok=ok, why=why))
        for ch in sorted(glob.glob(f"{B}/adjin/{s}/adj_*.csv")):
            ok, why = valid(f"{B}/labels/{s}/adj_fable/{os.path.basename(ch)}", ch, adj=True)
            rows.append(dict(set=s, chunk=os.path.basename(ch), pass_="adj_fable", ok=ok, why=why))
    st = pd.DataFrame(rows)
    st.to_csv(f"{B}/status.csv", index=False)
    print(st.groupby(["set", "pass_"]).ok.agg(["sum", "size"]).to_string())
    todo = st[~st.ok]
    print(todo.groupby(["set", "pass_"]).chunk.apply(lambda c: " ".join(x[6:9] for x in c)).to_string() if len(todo) else "nothing to do")


def load_pass(s, p):
    fs = sorted(glob.glob(f"{B}/chunks/{s}/chunk_*.csv"))
    xs = []
    for f in fs:
        lp = f"{B}/labels/{s}/{p}/{os.path.basename(f)}"
        ok, _ = valid(lp, f)
        if ok:
            xs.append(read_chunk(lp))
    return pd.concat(xs).set_index("item_id") if xs else pd.DataFrame()


def adjin(s):
    a, b = load_pass(s, "A_sonnet"), load_pass(s, "B_opus")
    ids = a.index.intersection(b.index)
    a, b = a.loc[ids], b.loc[ids]
    dis = ids[(a.valence != b.valence) | (a.arousal != b.arousal)]
    inp = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(f"{B}/chunks/{s}/chunk_*.csv"))]).set_index("item_id")
    rng = np.random.default_rng(abs(hash(s)) % 2**32)
    d = inp.loc[dis, ["prev_text", "text"]].copy()
    sw = rng.random(len(d)) < 0.5
    for tsk in ("valence", "arousal"):
        d[f"{tsk}_x"] = np.where(sw, b.loc[dis, tsk], a.loc[dis, tsk])
        d[f"{tsk}_y"] = np.where(sw, a.loc[dis, tsk], b.loc[dis, tsk])
    os.makedirs(f"{B}/adjin/{s}", exist_ok=True)
    existing = set()
    for f in glob.glob(f"{B}/adjin/{s}/adj_*.csv"):
        existing |= set(pd.read_csv(f, dtype=str).item_id)
    d = d[~d.index.isin(existing)].reset_index()
    k0 = len(glob.glob(f"{B}/adjin/{s}/adj_*.csv"))
    for j, i in enumerate(range(0, len(d), ADJ_CH)):
        d.iloc[i:i + ADJ_CH].to_csv(f"{B}/adjin/{s}/adj_{k0 + j:03d}.csv", index=False)
    print(s, "pairs", len(ids), "disagreements", len(dis), "new adj rows", len(d))


def resolve(s):
    a, b = load_pass(s, "A_sonnet"), load_pass(s, "B_opus")
    ids = a.index.intersection(b.index)
    adj = []
    for f in sorted(glob.glob(f"{B}/adjin/{s}/adj_*.csv")):
        lp = f"{B}/labels/{s}/adj_fable/{os.path.basename(f)}"
        if valid(lp, f, adj=True)[0]:
            adj.append(read_chunk(lp))
    adj = pd.concat(adj).set_index("item_id") if adj else pd.DataFrame(columns=["valence", "arousal"])
    r = pd.DataFrame(index=ids)
    for tsk, labs in (("valence", VAL), ("arousal", ARO)):
        va, vb = a.loc[ids, tsk], b.loc[ids, tsk]
        agree = va == vb
        r[f"{tsk}_A"], r[f"{tsk}_B"] = va, vb
        r[f"{tsk}_adj"] = adj[tsk].reindex(ids) if len(adj) else np.nan
        r[f"{tsk}_agree"] = agree
        r[tsk] = np.where(agree, va, r[f"{tsk}_adj"])
        r[f"{tsk}_conf_sum"] = a.loc[ids, f"{tsk}_conf"].astype(int) + b.loc[ids, f"{tsk}_conf"].astype(int)
        r[f"{tsk}_high_conf"] = agree & (r[f"{tsk}_conf_sum"] >= 5)
        votes = pd.concat([va, vb, r[f"{tsk}_adj"]], axis=1)
        for c in labs:  # soft label: share of the (2 or 3) votes
            r[f"p_{c}" if tsk == "valence" else f"p_{c}"] = (votes == c).sum(1) / votes.notna().sum(1)
    r["ambiguity_A"], r["ambiguity_B"] = a.loc[ids, "ambiguity"], b.loc[ids, "ambiguity"]
    r["needs_adjudication"] = ~(r.valence_agree & r.arousal_agree)
    r["complete"] = r.valence.isin(VAL + ["unresolved"]) & r.arousal.isin(ARO + ["unresolved"])
    r["provenance"] = "A=" + PASSES["A_sonnet"] + "; B=" + PASSES["B_opus"] + "; adj=claude-opus-5-5 per session transcripts (Fable was requested; folder name adj_fable is historical) (P3a v3.0)"
    os.makedirs(f"{B}/resolved", exist_ok=True)
    r.reset_index().rename(columns={"index": "item_id"}).to_csv(f"{B}/resolved/{s}.csv", index=False)
    summ = dict(set=s, n=len(r), complete=int(r.complete.sum()), awaiting_adjudication=int((~r.complete).sum()),
                valence_agree=float(r.valence_agree.mean()), arousal_agree=float(r.arousal_agree.mean()),
                valence=r.valence.value_counts().to_dict(), arousal=r.arousal.value_counts().to_dict())
    print(json.dumps(summ, default=str))
    return summ


def datasets():
    """Training/dev CSVs. Valence and arousal are separate files (rows with 'unresolved' dropped per task)."""
    man = pd.read_csv(f"{B}/manifest.csv", low_memory=False).set_index("item_id")
    pil = pd.read_csv("results/sentiment/v3/pilot/pilot_labels_resolved.csv", low_memory=False)
    out = f"{B}/datasets"; os.makedirs(out, exist_ok=True)
    res = {os.path.basename(f)[:-4]: pd.read_csv(f).set_index("item_id") for f in glob.glob(f"{B}/resolved/*.csv")}
    rows = []
    for s, r in res.items():
        r = r[r.complete]
        m = man.loc[r.index]
        rows.append(m.assign(label_valence=r.valence, label_arousal=r.arousal, valence_high_conf=r.valence_high_conf,
                             arousal_high_conf=r.arousal_high_conf))
    # pilot rows join TRAIN as part of T5k (100 relabel rows join T2k)
    pil = pil.assign(set=np.where(pil.stratum.str.startswith("relabel"), "T2k", "T5k"), item_id=pil.item_id)
    pm = pil.rename(columns={"valence_final": "label_valence", "arousal_final": "label_arousal",
                             "old_valence_maj": "old_valence", "old_arousal_maj": "old_arousal"})
    pm["incl_prob"] = np.nan
    rows.append(pm.set_index("item_id"))
    allr = pd.concat(rows, sort=False)
    allr["prev_text"] = allr.prev_text.fillna("")
    order = ["T2k", "T5k", "T10k", "T14k", "Tmax"]
    rep = {}
    for tsk, labs in (("valence", VAL), ("arousal", ARO)):
        x = allr[allr[f"label_{tsk}"].isin(labs)].assign(label=lambda d: d[f"label_{tsk}"])
        for name in ("DEV", "BENCH"):
            x[x.set == name].reset_index().to_csv(f"{out}/{name.lower()}_{tsk}.csv", index=False)
        for k, sname in enumerate(order):
            tr = x[x.set.isin(order[:k + 1])]
            if len(tr):
                tr.reset_index().to_csv(f"{out}/train_{sname}_{tsk}_revised.csv", index=False)
                rep[f"{sname}_{tsk}"] = dict(n=len(tr), dist=tr.label.value_counts().to_dict())
            # Experiment A: same turns, ORIGINAL labels
            o = tr[tr.old_valence.notna()] if tsk == "valence" else tr[tr.old_arousal.notna()]
            if sname == "T2k" and len(o):
                o.reset_index().to_csv(f"{out}/train_T2k_{tsk}_revised_matched.csv", index=False)
                o.assign(label=o[f"old_{tsk}"]).reset_index().to_csv(f"{out}/train_T2k_{tsk}_original_matched.csv", index=False)
                rep[f"T2k_{tsk}_matched"] = len(o)
        rep[f"dev_{tsk}"] = dict(n=int((x.set == "DEV").sum()), dist=x[x.set == "DEV"].label.value_counts().to_dict())
    json.dump(rep, open(f"{out}/datasets_report.json", "w"), indent=1, default=str)
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    cmd = sys.argv[1]
    sets = sys.argv[sys.argv.index("--set") + 1:] if "--set" in sys.argv else []
    if cmd == "status":
        status()
    elif cmd == "adjin":
        [adjin(s) for s in sets]
    elif cmd == "resolve":
        [resolve(s) for s in sets]
    elif cmd == "datasets":
        datasets()
