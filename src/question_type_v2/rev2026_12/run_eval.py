#!/usr/bin/env python3
"""Classification, gold, differential-error, misclassification, calibration, transition, extraction and experiment summaries (saved outputs only)."""
import glob, json, sys, itertools
from common import *
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support
from statsmodels.stats.proportion import proportion_confint
B = 2000
def wl(k, n): return proportion_confint(k, n, method="wilson") if n else (np.nan, np.nan)
def blocks(g, rng, reps=B): u = np.unique(g); ix = {x: np.where(g == x)[0] for x in u}; return [np.concatenate([ix[x] for x in rng.choice(u, len(u))]) for _ in range(reps)]
def out(d, n): d = pd.DataFrame(d); d.to_csv(f"{O}/{n}.csv", index=False); print("wrote", n, len(d), flush=True); return d


def extraction():
    sys.path.insert(0, "src/topic_control"); sys.path.insert(0, "src/others/v1")
    from topic_control import parse_file, merge_consecutive_same_speaker
    e = pd.read_csv("results/features/all_episodes.csv"); v = pd.read_csv("results/question_type_analysis/question_classification.csv", low_memory=False); q = pool(); R = []
    c = v.assign(long=v.text.str.split().str.len() >= 4).groupby(["episode_id", "asker_role"]).agg(n=("text", "size"), n4=("long", "sum")).unstack(fill_value=0)
    for x in e.itertuples():
        T = merge_consecutive_same_speaker(parse_file(f"data/outputs/whisperx/{x.episode_id}.txt", x.episode_id)); w = {"HOST": 0, "GUEST": 0}; sp = {"HOST": set(), "GUEST": set()}
        for t in T: w[t.role] = w.get(t.role, 0) + len(t.text.split()); sp.setdefault(t.role, set()).add(t.speaker_id)
        raw = {"HOST": {}, "GUEST": {}}   # raw lines: the merge step keys on speaker name and hides one name tagged with both roles
        for ln in open(f"data/outputs/whisperx/{x.episode_id}.txt", encoding="utf8"):
            mt = re.match(r"^\[[^\]]+\]\s+(.+?)\s+\(([^,]+),\s*([^)]+)\):(.*)", ln)
            if mt and mt.group(3) in raw: raw[mt.group(3)][mt.group(1)] = raw[mt.group(3)].get(mt.group(1), 0) + len(mt.group(4).split())
        hq = int(c.n["HOST"].get(x.episode_id, 0)); gq = int(c.n["GUEST"].get(x.episode_id, 0)); h4, g4 = int(c.n4["HOST"].get(x.episode_id, 0)), int(c.n4["GUEST"].get(x.episode_id, 0)); s = q[q.episode_id == x.episode_id]
        R.append(dict(episode_id=x.episode_id, host_gender=x.host_gender, guest_gender=x.guest_gender, host_words=w["HOST"], guest_words=w["GUEST"], guest_word_share=w["GUEST"] / max(1, w["HOST"] + w["GUEST"]), host_speakers="|".join(sorted(map(str, sp["HOST"]))), guest_speakers="|".join(sorted(map(str, sp["GUEST"]))), same_name_both_roles=bool(set(raw["HOST"]) & set(raw["GUEST"])), raw_host_words=sum(raw["HOST"].values()), raw_guest_words=sum(raw["GUEST"].values()), named_host_tagged_guest=bool({n for n in raw["GUEST"] if not n.startswith("SPEAKER_")}), turns=len(T), host_questions=hq, guest_questions=gq, guest_to_host_questions=g4 / (h4 + 1), short_le3=float((s.words <= 3).mean()) if len(s) else np.nan, dup_rows=int(s.dup.sum())))
    R = out(R, "episode_role_checks"); g = R[R.guest_gender.isin(["male", "female"])]
    out([dict(check="named speaker tagged both HOST and GUEST", n=int(R.same_name_both_roles.sum()), episodes=" ".join(R[R.same_name_both_roles].episode_id.str[:6])), dict(check="a named host appears in the GUEST role (raw lines)", n=int(R.named_host_tagged_guest.sum()), episodes=" ".join(R[R.named_host_tagged_guest].episode_id.str[:6])), dict(check="guest < 10% of words", n=int((R.guest_word_share < .1).sum()), episodes=" ".join(R[R.guest_word_share < .1].episode_id.str[:6])),
         *[dict(check=f"guest asks >= {k}x host questions (>=4 words)", n=int((R.guest_to_host_questions >= k).sum()), male=float((g[g.guest_gender == "male"].guest_to_host_questions >= k).mean()), female=float((g[g.guest_gender == "female"].guest_to_host_questions >= k).mean())) for k in (1, 2, 5)],
         dict(check="episodes without host question", n=int((R.host_questions == 0).sum()), episodes=" ".join(R[R.host_questions == 0].episode_id.str[:6])), dict(check="unknown guest gender", n=int((~R.guest_gender.isin(["male", "female"])).sum()), episodes=" ".join(R[~R.guest_gender.isin(["male", "female"])].episode_id.str[:6]), questions=int(R[~R.guest_gender.isin(["male", "female"])].host_questions.sum())),
         dict(check="one-word questions", n=int((q.words == 1).sum())), dict(check="<= 3 words", n=int((q.words <= 3).sum())), dict(check="repeated text within episode", n=int(q.dup.sum())), dict(check="duplicate qid", n=int(q.qid.duplicated().sum())), dict(check="questions spanning two episodes or genders", n=int((q.groupby("episode_id").guest_gender.nunique() > 1).sum()))], "extraction_checks")


def classification():
    M, PC, CF, PR, H = [], [], [], [], []
    for ds in ("test", "gold"):
        d, S = evalset(ds); y = d.label.map(L.index).values; pred = {k: v.argmax(1) for k, v in S.items()}; pred["majority"] = np.full(len(y), np.bincount(y, minlength=6).argmax())
        if ds == "test": sub = {"all 797": np.ones(len(d), bool), "without v1-training text (778)": ~d.text.map(norm).isin(pd.read_csv("results/question_type_analysis/question_type_seed_labeled.csv").text.map(norm)).values, "without Samdish + Faye (114)": ~d.host_id.isin(["Samdish Bhatia", "Faye Dsouza"]).values, "Samdish Bhatia": (d.host_id == "Samdish Bhatia").values, "Faye Dsouza": (d.host_id == "Faye Dsouza").values}; wts = {k: np.ones(len(d)) for k in sub}
        else:
            sub = {"all 120": np.ones(len(d), bool), "114 (without guideline examples)": ~d.index.isin(GUIDE6), "development hosts (107)": (d.split == "dev").values, "unseen hosts (13)": (d.split == "test").values}; assert sub["114 (without guideline examples)"].sum() == 114
            share = pool().v1.value_counts(normalize=True); w = (d.v1_stratum.map(share) / d.v1_stratum.map(d.v1_stratum.value_counts(normalize=True))).values; sub["all 120, design weighted"] = sub["all 120"]; sub["114, design weighted"] = sub["114 (without guideline examples)"]; w114 = d.v1_stratum.map(share) / d.v1_stratum.map(d[sub["114, design weighted"]].v1_stratum.value_counts(normalize=True))
            wts = {k: np.ones(len(d)) for k in sub}; wts["all 120, design weighted"] = w; wts["114, design weighted"] = w114.values
        for s, k in sub.items():
            yy, w = y[k], wts[s][k]; rng = np.random.default_rng(20261201); st = d.v1_stratum.values[k] if ds == "gold" else None
            bs = {"host": blocks(d.host_id.astype(str).values[k], rng)} if d.host_id[k].nunique() >= 5 else {}
            bs["episode"] = blocks(d.episode_id.astype(str).values[k], rng)
            if ds == "gold": ix = [np.where(st == x)[0] for x in np.unique(st)]; bs["question_stratified"] = [np.concatenate([rng.choice(i, len(i)) for i in ix]) for _ in range(B)]
            else: bs["question"] = [rng.integers(0, len(yy), len(yy)) for _ in range(B)]
            for m, p in pred.items():
                r = dict(dataset=ds, subset=s, model=m, n=len(yy), hosts=d.host_id[k].nunique(), episodes=d.episode_id[k].nunique(), **mets(cm(yy, p[k], w)))
                if m in S: r["log_loss"] = float(np.average(-np.log(np.clip(S[m][k][np.arange(len(yy)), yy], 1e-7, 1)), weights=w))
                for b, dr in bs.items():
                    Z = pd.DataFrame([mets(cm(yy[i], p[k][i], w[i])) for i in dr])
                    for z in ("accuracy", "macro_f1", "kappa"): r[f"{z}_{b}_lo"], r[f"{z}_{b}_hi"] = np.nanpercentile(Z[z], [2.5, 97.5])
                M.append(r)
                if m in ("B1", "v1"):
                    c = cm(yy, p[k], w); CF += [dict(dataset=ds, subset=s, model=m, true=L[i], pred=L[j], n=c[i, j]) for i in range(6) for j in range(6)]; u = cm(yy, p[k])
                    for i, l in enumerate(L): pr_, rc = c[i, i] / c[:, i].sum() if c[:, i].sum() else np.nan, c[i, i] / c[i].sum() if c[i].sum() else np.nan; PC.append(dict(dataset=ds, subset=s, model=m, cls=l, precision=pr_, recall=rc, f1=mets(c)[f"F1_{l}"], support=int(u[i].sum()), predicted=int(u[:, i].sum()), tp=int(u[i, i])))
            a, b_ = pred["B1"][k], pred["v1"][k]; n10, n01 = int(((a == yy) & (b_ != yy)).sum()), int(((a != yy) & (b_ == yy)).sum()); r = dict(dataset=ds, subset=s, n=len(yy), hosts=d.host_id[k].nunique(), only_B1=n10, only_v1=n01, mcnemar_p_question_level=stats.binomtest(n10, n10 + n01, .5).pvalue if n10 + n01 else 1.0); da, db = mets(cm(yy, a, w)), mets(cm(yy, b_, w)); r.update({f"d_{z}": da[z] - db[z] for z in da})
            for b, dr in bs.items():
                Z = pd.DataFrame([{z: x[z] - y_[z] for z in ("accuracy", "macro_f1", "weighted_f1", "balanced_accuracy", "kappa", "F1_personal", "F1_professional")} for x, y_ in ((mets(cm(yy[i], a[i], w[i])), mets(cm(yy[i], b_[i], w[i]))) for i in dr)])
                for z in Z: r[f"d_{z}_{b}_lo"], r[f"d_{z}_{b}_hi"] = np.nanpercentile(Z[z], [2.5, 97.5])
            PR.append(r)
        for m in ("B1", "v1"):
            ok = pred[m] == y; g = pd.DataFrame(dict(host=d.host_id.values, ep=d.episode_id.values, ok=ok)); H += [dict(dataset=ds, model=m, host=h, n=len(x), accuracy=x.ok.mean()) for h, x in g.groupby("host")]; H += [dict(dataset=ds, model=m, host="MEAN OVER HOSTS", n=g.host.nunique(), accuracy=g.groupby("host").ok.mean().mean()), dict(dataset=ds, model=m, host="MEAN OVER EPISODES", n=g.ep.nunique(), accuracy=g.groupby("ep").ok.mean().mean())]
    out(M, "classification_metrics"); out(PC, "classification_per_class"); out(CF, "classification_confusions"); out(PR, "classification_paired"); out(H, "classification_per_host")


def errors():
    ref = reference_sample(); dev, Pd, _ = b1_oof(); dev["pred"] = np.array(L)[Pd.argmax(1)]; te, S = evalset("test"); te["pred"] = np.array(L)[S["B1"].argmax(1)]; go, G = evalset("gold"); go["pred"] = np.array(L)[G["B1"].argmax(1)]; R, HS = [], []
    sets = {"dev out-of-fold (LLM reference)": (dev, None), "dev out-of-fold, design weighted (LLM reference)": (ref[ref.part == "dev"], "w"), "held-out test (LLM reference)": (te, None), "human gold (human reference)": (go, None)}
    for nm, (d, wc) in sets.items():
        d = d[d.guest_gender.isin(["male", "female"])]; w = d[wc].values if wc else np.ones(len(d)); f = (d.guest_gender == "female").values
        for t in L:
            T, Pp = (d.label == t).values, (d.pred == t).values
            def rates(i):
                o = []
                for g in (f[i], ~f[i]):
                    a, b = w[i] * (T[i] & g), w[i] * (~T[i] & g); o += [np.nan if a.sum() == 0 else (a * Pp[i]).sum() / a.sum(), np.nan if b.sum() == 0 else (b * Pp[i]).sum() / b.sum()]
                return np.array([o[0] - o[2], o[1] - o[3], *o])
            rng = np.random.default_rng(3); Z = np.array([rates(i) for i in blocks(d.episode_id.astype(str).values, rng)]); dd = rates(np.arange(len(d))); ci = np.nanpercentile(Z, [2.5, 97.5], axis=0)
            for g, gl in ((f, "female"), (~f, "male")):
                tp, fp, fn, tn = [int(x.sum()) for x in (T & Pp & g, ~T & Pp & g, T & ~Pp & g, ~T & ~Pp & g)]; a, b = (w * (T & g)), (w * (~T & g))
                R.append(dict(data=nm, type=t, guest=gl, n=int(g.sum()), tp=tp, fp=fp, tn=tn, fn=fn, precision=tp / (tp + fp) if tp + fp else np.nan, recall=(a * Pp).sum() / a.sum() if a.sum() else np.nan, fpr=(b * Pp).sum() / b.sum(), fnr=1 - (a * Pp).sum() / a.sum() if a.sum() else np.nan, prevalence=a.sum() / (w * g).sum(), recall_lo=ci[0, 2 if gl == "female" else 4], recall_hi=ci[1, 2 if gl == "female" else 4], fpr_lo=ci[0, 3 if gl == "female" else 5], fpr_hi=ci[1, 3 if gl == "female" else 5], interval="episode-cluster bootstrap", weighted=bool(wc), d_tpr_f_minus_m=dd[0], d_tpr_lo=ci[0, 0], d_tpr_hi=ci[1, 0], d_fpr_f_minus_m=dd[1], d_fpr_lo=ci[0, 1], d_fpr_hi=ci[1, 1], d_fpr_fisher_p=stats.fisher_exact([[(~T & Pp & f).sum(), (~T & ~Pp & f).sum()], [(~T & Pp & ~f).sum(), (~T & ~Pp & ~f).sum()]])[1], d_fpr_boot_valid=int(np.isfinite(Z[:, 1]).sum())))
            if t == "personal":
                for h, k in d.groupby("host_id"):
                    ff, mm = k[k.guest_gender == "female"], k[k.guest_gender == "male"]; nf, nm_ = (ff.label != t).sum(), (mm.label != t).sum()
                    if min(nf, nm_) >= 20: HS.append(dict(data=nm, host=h, fpr_female=((ff.pred == t) & (ff.label != t)).sum() / nf, fpr_male=((mm.pred == t) & (mm.label != t)).sum() / nm_, n_neg_female=int(nf), n_neg_male=int(nm_), tpr_female=((ff.pred == t) & (ff.label == t)).sum() / max(1, (ff.label == t).sum()), tpr_male=((mm.pred == t) & (mm.label == t)).sum() / max(1, (mm.label == t).sum()), n_pos_female=int((ff.label == t).sum()), n_pos_male=int((mm.label == t).sum())))
                x = d[(d.label != t)].copy(); x["gf"] = (x.guest_gender == "female").astype(float); k = x.groupby("host_id").gf.transform("nunique") == 2; x = x[k]
                try: o = weighted_host_fit((x.pred == t).astype(float), x.gf.values, (x[wc].values if wc else np.ones(len(x))), x.host_id.values, x.episode_id.values).result(True); HS.append(dict(data=nm, host="WITHIN-HOST DIFFERENCE (host FE, episode wild CI)", d_fpr=o["est"], lo=o["ci_lo"], hi=o["ci_hi"], p=o["p_wild"]))
                except Exception as ex: HS.append(dict(data=nm, host="WITHIN-HOST DIFFERENCE", note=repr(ex)))
    out(R, "differential_error_rates"); out(HS, "differential_error_by_host")


def misclassification():
    q = gender_pool(); m = q[q.groupby("host_id").gf.transform("nunique") == 2]; y = (m.pred == "personal").values.astype(float); hosts = m.host_id.unique(); N = {h: (m.host_id == h).sum() for h in hosts}; tot = sum(N.values())
    ep = m.assign(y=y).groupby(["host_id", "gf", "episode_id"]).y.agg(["sum", "size"]).reset_index(); cell = {(h, g): ep[(ep.host_id == h) & (ep.gf == g)][["sum", "size"]].values for h in hosts for g in (0., 1.)}
    def std(rng=None):
        o = {}
        for g in (0., 1.): o[g] = sum(N[h] / tot * ((lambda a: a[:, 0].sum() / a[:, 1].sum())(cell[h, g] if rng is None else cell[h, g][rng.integers(0, len(cell[h, g]), len(cell[h, g]))])) for h in hosts)
        return o[1.], o[0.]
    pf, pm = std(); inv = lambda p, t, f: (p - f) / (t - f); ref = reference_sample(); R, G = [], []
    te = ref[ref.part == "test"]; dv = ref[ref.part == "dev"]; go, Gs = evalset("gold"); go = go.assign(pred=np.array(L)[Gs["B1"].argmax(1)], w=1.0)
    def er(d, i=None):
        d = d if i is None else d.iloc[i]; o = []
        for g in ("female", "male"): k = d[d.guest_gender == g]; T = (k.label == "personal"); w = k.w; o += [(w * (T & (k.pred == "personal"))).sum() / (w * T).sum(), (w * (~T & (k.pred == "personal"))).sum() / (w * ~T).sum()]
        return o
    for nm, d, pooled in (("dev OOF design-weighted, gender-specific", dv, False), ("dev OOF design-weighted, common rates (nondifferential)", dv, True), ("test, gender-specific", te.assign(w=1.0), False), ("test, common rates (nondifferential)", te.assign(w=1.0), True), ("human gold, gender-specific", go, False)):
        nf, nm_ = int(((d.label == "personal") & (d.guest_gender == "female")).sum()), int(((d.label == "personal") & (d.guest_gender == "male")).sum()); r = dict(error_source=nm, ref_personal_female=nf, ref_personal_male=nm_, observed_f=pf, observed_m=pm, observed_diff=100 * (pf - pm))
        tf, ff, tm, fm = er(d)
        if pooled: T = d.label == "personal"; tf = tm = (d.w * (T & (d.pred == "personal"))).sum() / (d.w * T).sum(); ff = fm = (d.w * (~T & (d.pred == "personal"))).sum() / (d.w * ~T).sum()
        r.update(tpr_f=tf, fpr_f=ff, tpr_m=tm, fpr_m=fm)
        if min(nf, nm_) < 30 or min(tf - ff, tm - fm) < .3: r["status"] = "not estimated (pre-specified support rule)"
        else:
            rng = np.random.default_rng(9); bl = blocks(d.episode_id.astype(str).values, rng, 2000); Z = []
            for i in bl:
                a, b = std(rng); e = er(d, i)
                if pooled: x = d.iloc[i]; T = x.label == "personal"; e = [(x.w * (T & (x.pred == "personal"))).sum() / (x.w * T).sum(), (x.w * (~T & (x.pred == "personal"))).sum() / (x.w * ~T).sum()] * 2
                Z.append((inv(a, e[0], e[1]), inv(b, e[2], e[3])))
            Z = np.array(Z); bad = int((~np.isfinite(Z).all(1)).sum()); dif = 100 * (Z[:, 0] - Z[:, 1]); c1, c0 = inv(pf, tf, ff), inv(pm, tm, fm); r.update(corrected_f=c1, corrected_m=c0, corrected_diff=100 * (c1 - c0), lo=np.nanpercentile(dif, 2.5), hi=np.nanpercentile(dif, 97.5), boot_nonfinite=bad, boot_share_outside_0_1=float(((Z < 0) | (Z > 1)).any(1).mean()), status="estimated, unclipped")
        R.append(r)
    six = []
    for nm, d in (("dev OOF", dv), ("test", te), ("gold", go)):
        for g in ("female", "male"): k = d[d.guest_gender == g]; c = cm(k.label.map(L.index).values, k.pred.map(L.index).values); c_ = c / np.maximum(c.sum(1, keepdims=True), 1); six.append(dict(data=nm, guest=g, min_class_support=int(c.sum(1).min()), condition_number=float(np.linalg.cond(c_)), feasible=bool(c.sum(1).min() >= 30 and np.linalg.cond(c_) < 10)))
    tf = tm = np.nan; T = dv.label == "personal"; t0 = (dv.w * (T & (dv.pred == "personal"))).sum() / (dv.w * T).sum(); f0 = (dv.w * (~T & (dv.pred == "personal"))).sum() / (dv.w * ~T).sum()
    for df in np.arange(-2, 8.01, .5):
        for dt in (-15, -10, -5, 0, 5, 10, 15): ff, fm, tf, tm = f0 + df / 200, f0 - df / 200, t0 + dt / 200, t0 - dt / 200; c1, c0 = inv(pf, tf, ff), inv(pm, tm, fm); G.append(dict(d_fpr_points=df, d_tpr_points=dt, tpr=t0, fpr=f0, corrected_f=c1, corrected_m=c0, corrected_diff=100 * (c1 - c0), valid=bool(0 <= c1 <= 1 and 0 <= c0 <= 1)))
    out(R, "misclassification_corrections"); g = out(G, "misclassification_grid"); out(six, "misclassification_six_class_feasibility"); z = g[g.d_tpr_points == 0].sort_values("d_fpr_points"); tip = float(np.interp(0, -z.corrected_diff.values, z.d_fpr_points.values)) if (z.corrected_diff.min() < 0 < z.corrected_diff.max()) else None; json.dump(dict(observed_f=pf, observed_m=pm, base_tpr=t0, base_fpr=f0, tipping_d_fpr_points_at_equal_tpr=tip, note="host-standardised shares over the eight mixed-gender hosts, weights = host question counts"), open(f"{O}/misclassification_tipping.json", "w"), indent=1)


def ece(y, Pm, b=10):
    c, ok = Pm.max(1), Pm.argmax(1) == y; e = 0
    for lo in np.arange(0, 1, 1 / b): k = (c > lo) & (c <= lo + 1 / b); e += k.mean() * abs(ok[k].mean() - c[k].mean()) if k.any() else 0
    return e
def temper(Pm, T): z = np.log(np.clip(Pm, 1e-12, 1)) / T; z = np.exp(z - z.max(1, keepdims=True)); return z / z.sum(1, keepdims=True)
def nll(y, Pm): return float(-np.log(np.clip(Pm[np.arange(len(y)), y], 1e-12, 1)).mean())
def fitT(y, Pm): r = minimize_scalar(lambda lt: nll(y, temper(Pm, np.exp(lt))), bounds=(-1.5, 2.5), method="bounded"); assert r.success; return float(np.exp(r.x))


def calibration():
    dev, Pd, fold = b1_oof(); y = dev.label.map(L.index).values; Pc = np.zeros_like(Pd); Tf = {}
    for f in range(5): k = fold == f; Tf[f] = fitT(y[~k], Pd[~k]); Pc[k] = temper(Pd[k], Tf[f])
    T = fitT(y, Pd); R, C = [], []; te, S = evalset("test"); go, G = evalset("gold"); D_ = {"dev (cross-fitted T)": (y, Pd, Pc, dev), "held-out test": (te.label.map(L.index).values, S["B1"], temper(S["B1"], T), te), "human gold": (go.label.map(L.index).values, G["B1"], temper(G["B1"], T), go)}
    for nm, (yy, a, b, d) in D_.items():
        for lab, p in (("before", a), ("after", b)):
            pr = p.argmax(1); R.append(dict(data=nm, stage=lab, n=len(yy), ece=ece(yy, p), brier=float(((p - np.eye(6)[yy]) ** 2).sum(1).mean()), log_loss=nll(yy, p), mean_confidence=float(p.max(1).mean()), accuracy=float((pr == yy).mean()), macro_f1=mets(cm(yy, pr))["macro_f1"], personal_mean_p=float(p[:, 3].mean()), personal_reference=float((yy == 3).mean())))
            c, ok = p.max(1), pr == yy
            for lo in np.arange(.2, 1, .1): k = (c > lo) & (c <= lo + .1); C += [dict(data=nm, stage=lab, bin=lo, n=int(k.sum()), confidence=c[k].mean(), accuracy=ok[k].mean())] if k.sum() >= 5 else []
    assert (Pd.argmax(1) == Pc.argmax(1)).all(); out(R, "calibration_metrics"); out(C, "calibration_bins"); json.dump(dict(T_final=T, T_by_fold=Tf, n_fit=len(y), note="temperature on log ensemble probabilities; sensitivity only, frozen hard labels unchanged"), open(f"{O}/calibration.json", "w"), indent=1); print(T, Tf)


def transitions():
    q = gender_pool(); R = []
    for g, d in (("all", q), ("female", q[q.gf == 1]), ("male", q[q.gf == 0])):
        c = pd.crosstab(d.v1, d.pred).reindex(index=L, columns=L, fill_value=0); R += [dict(guest=g, v1=a, B1=b, n=int(c.loc[a, b]), row_share=c.loc[a, b] / c.loc[a].sum()) for a in L for b in L]
    out(R, "v1_to_B1_transitions"); A = [dict(guest=g, n=len(d), agreement=(d.v1 == d.pred).mean(), kappa=cohen_kappa_score(d.v1, d.pred)) for g, d in (("all", q), ("female", q[q.gf == 1]), ("male", q[q.gf == 0]))]; out(A, "v1_to_B1_agreement")
    D1 = []
    for t in ("professional", "personal"):
        x = q[(q.v1 == t)]; k = pd.crosstab(x.guest_gender, x.pred, normalize="index").reindex(columns=L); y = q[(q.v1 != t) & (q.pred == t)]
        for g in ("female", "male"): D1.append(dict(type=t, guest=g, v1_n=int((x.guest_gender == g).sum()), kept=k.loc[g, t], **{f"to_{l}": k.loc[g, l] for l in L if l != t}, gained_per_100_questions=100 * (y.guest_gender == g).sum() / (q.guest_gender == g).sum(), lost_per_100_questions=100 * ((x.guest_gender == g) & (x.pred != t)).sum() / (q.guest_gender == g).sum()))
    out(D1, "v1_to_B1_reclassification_by_gender")


def descriptives():
    q = gender_pool(); R = []; rng = np.random.default_rng(1)
    for key, cols in (("guest", ["guest_gender"]), ("dyad", ["host_gender", "guest_gender"])):
        for g, d in q.groupby(cols):
            e = d.groupby("episode_id").agg(n=("qid", "size"), host=("host_id", "first")); Yc = pd.get_dummies(d.pred).reindex(columns=L, fill_value=0).astype(float).groupby(d.episode_id).sum().loc[e.index].values; n = e.n.values; bs = rng.integers(0, len(n), (2000, len(n))); hb = blocks(e.host.values, rng)
            for j, t in enumerate(L):
                z = Yc[bs, j].sum(1) / n[bs].sum(1); zh = np.array([Yc[i, j].sum() / n[i].sum() for i in hb]); sh = pd.Series(Yc[:, j]).groupby(e.host.values).sum() / pd.Series(n).groupby(e.host.values).sum()
                R.append(dict(by=key, group="->".join(g) if isinstance(g, tuple) else g, type=t, n_questions=len(d), count=int(Yc[:, j].sum()), share=100 * Yc[:, j].sum() / len(d), ep_lo=100 * np.percentile(z, 2.5), ep_hi=100 * np.percentile(z, 97.5), host_lo=100 * np.percentile(zh, 2.5), host_hi=100 * np.percentile(zh, 97.5), episode_weighted=100 * (Yc[:, j] / n).mean(), host_weighted=100 * sh.mean(), episodes=len(n), hosts=e.host.nunique()))
    out(R, "descriptive_shares"); a = pool(); out([dict(type=t, count=int((a.pred == t).sum()), share=100 * (a.pred == t).mean(), v1_count=int((a.v1 == t).sum()), v1_share=100 * (a.v1 == t).mean()) for t in L], "corpus_distribution")
    f = lambda t: ((q.gf == 1) & (q.pred == t)).sum() / (q.gf == 1).sum(); m_ = lambda t: ((q.gf == 0) & (q.pred == t)).sum() / (q.gf == 0).sum()
    out([dict(type=t, share_f=100 * f(t), share_m=100 * m_(t), difference_points=100 * (f(t) - m_(t)), risk_ratio=f(t) / m_(t), pooled_odds_ratio=(f(t) / (1 - f(t))) / (m_(t) / (1 - m_(t)))) for t in L], "raw_effect_sizes")


def experiments():
    R, PF, X = [], [], {}
    for f in sorted(glob.glob(f"{D}/experiments/*/oof_predictions.csv")) + sorted(glob.glob(f"{D}/enrichment_v1/experiments/*/oof_predictions.csv")):
        n = os.path.basename(os.path.dirname(f)); o = pd.read_csv(f); y = o.label.map(L.index).values; p = o[P].values.argmax(1); c = json.load(open(os.path.dirname(f) + "/config.json")); X[n] = o; m = mets(cm(y, p)); s = json.load(open(os.path.dirname(f) + "/metrics.json")); assert abs(s["macro_f1"] - m["macro_f1"]) < 1e-9; ff = [mets(cm(y[o.fold == k], p[o.fold == k]))["macro_f1"] for k in range(5)]; pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=range(6), zero_division=0)
        R.append(dict(run=n, n=len(y), model=c["model"], context=c.get("context", "none"), max_length=c["max_length"], lr=c["lr"], epochs=c.get("epochs"), class_weighted=c.get("class_weighted", True), weight_power=c.get("weight_power", 1.0), seed=c["seed"], ece=ece(y, o[P].values), mean_fold_macro_f1=np.mean(ff), sd_fold=np.std(ff, ddof=1), **m, **{f"P_{l}": pr[i] for i, l in enumerate(L)}, **{f"R_{l}": rc[i] for i, l in enumerate(L)}, valid_comparison="no: fold 4 did not train (mean max probability 0.222)" if n.startswith("E4") else "different labels (v3)" if n.startswith("V3") else "yes")); PF += [dict(run=n, fold=k, n=int((o.fold == k).sum()), macro_f1=ff[k], mean_max_prob=float(o[o.fold == k][P].values.max(1).mean()), hosts=o[o.fold == k].host_id.nunique()) for k in range(5)]
    out(R, "experiments_all_runs"); out(PF, "experiments_by_fold"); b = X["E1_base_nocontext_cw"]; y = b.label.map(L.index).values; g = lambda n: X[n].set_index("qid").loc[b.qid, P].values; E = {"E1": g("E1_base_nocontext_cw"), "E2": g("E2_base_nocontext_cwsqrt"), "E3": g("E3_base_context_cw"), "E4": g("E4_large_nocontext_cw"), "E5": g("E5_large_context_cw"), "E6": g("E6_base_nocontext_unweighted")}
    for e in ("B0", "B1", "B2"): E[f"{e} ensemble"] = np.mean([g(f"{e}_seed{s}") for s in SEEDS], 0); E.update({f"{e} seed {s}": g(f"{e}_seed{s}") for s in SEEDS})
    E["E1+E3 (post hoc)"] = (E["E1"] + E["E3"]) / 2; E["E1+E5 (post hoc)"] = (E["E1"] + E["E5"]) / 2; rng = np.random.default_rng(2026); bs = blocks(b.host_id.values, rng); M = []
    for k, v in E.items(): p = v.argmax(1); Z = pd.DataFrame([mets(cm(y[i], p[i])) for i in bs])[["accuracy", "macro_f1"]]; M.append(dict(model=k, **mets(cm(y, p)), ece=ece(y, v), **{f"{z}_{e}": np.percentile(Z[z], q) for z in Z for e, q in (("lo", 2.5), ("hi", 97.5))}))
    out(M, "experiments_models"); Q = []; pred = {k: v.argmax(1) for k, v in E.items()}
    for a, c, lab in (("E1", "E6", "class weighting"), ("E2", "E1", "sqrt vs full weighting"), ("E3", "E1", "context (base)"), ("E1+E3 (post hoc)", "E1", "ensemble with context"), ("E1+E5 (post hoc)", "E1", "ensemble with large"), ("B1 ensemble", "B0 ensemble", "enrichment (ensembles)"), ("B2 ensemble", "B1 ensemble", "early stopping"), ("B0 ensemble", "E1", "three seeds vs one"), ("E1+E5 (post hoc)", "B1 ensemble", "post hoc vs selected")):
        for z in ("accuracy", "macro_f1", "F1_professional", "F1_challenge"): d = np.array([mets(cm(y[i], pred[a][i]))[z] - mets(cm(y[i], pred[c][i]))[z] for i in bs[:1000]]); Q.append(dict(comparison=lab, a=a, b=c, metric=z, diff=mets(cm(y, pred[a]))[z] - mets(cm(y, pred[c]))[z], lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
    for z in ("macro_f1", "F1_professional", "F1_challenge"):
        mm = lambda e, i: np.mean([mets(cm(y[i], pred[f"{e} seed {s}"][i]))[z] for s in SEEDS]); al = np.arange(len(y)); d = np.array([mm("B1", i) - mm("B0", i) for i in bs[:500]]); Q.append(dict(comparison="enrichment (mean of single seeds)", a="B1", b="B0", metric=z, diff=mm("B1", al) - mm("B0", al), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
    out(Q, "experiments_paired")


def datasets():
    R = []; A = []; dev = pd.read_csv(f"{D}/train_dev.csv"); te = pd.read_csv(f"{D}/test_llm.csv"); tr = pd.read_csv(f"{D}/final_prep/train_dev_plus_enrichment.csv"); en = tr[tr.origin != "original_dev"]; go, _ = evalset("gold"); sd = pd.read_csv("results/question_type_analysis/question_type_seed_labeled.csv"); v3 = pd.read_csv(f"{D}/v3/relabel_manifest.csv")
    for n, d in (("v1 seed", sd), ("v2 development", dev), ("enrichment", en), ("B1 training", tr), ("v2 test (resolved)", te[te.label.notna()]), ("human gold", go.reset_index())): R.append(dict(dataset=n, rows=len(d), episodes=d.episode_id.nunique(), hosts=d.host_id.nunique() if "host_id" in d else np.nan, **d.label.value_counts().reindex(L, fill_value=0).to_dict()))
    R.append(dict(dataset="v3 relabelled", rows=len(v3), hosts=v3.host_id.nunique())); out(R, "dataset_sizes")
    for n, d in (("v2 development (double-labelled rows)", dev), ("v2 test", te)): k = d.label2.notna(); A.append(dict(set=n, rows=len(d), double_labelled=int(k.sum()), single_pass=int((d.label_source == "single_pass").sum()), agreement=(d.label1 == d.label2)[k].mean(), kappa=cohen_kappa_score(d.label1[k], d.label2[k]), adjudicated=int((d.label_source == "adjudicated").sum()), unresolved=int((d.label_source == "unresolved").sum())))
    for n, f, c in (("enrichment pilot", "enrichment_pilot/pilot_labels_final.csv", None), ("enrichment full batch (new rows)", "enrichment_v1/labeling/batch_resolved.csv", "new")): x = pd.read_csv(f"{D}/{f}"); x = x[x.role == c] if c else x; A.append(dict(set=n, rows=len(x), double_labelled=len(x), agreement=(x.labelA == x.labelB).mean(), kappa=cohen_kappa_score(x.labelA, x.labelB), adjudicated=int((x.label_source == "adjudicated").sum()), unresolved=int((x.label_source == "unresolved").sum())))
    x = pd.read_csv(f"{D}/v3/v3_pass_merged.csv"); A.append(dict(set="v3 relabelling", rows=len(x), double_labelled=len(x), agreement=(x.lA == x.lB).mean(), kappa=cohen_kappa_score(x.lA, x.lB)))
    p2 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{D}/label_chunks/pass2_labels_*.csv"))]).set_index("qid").label; g3 = pd.read_csv(f"{D}/v3_gold_labels.csv").set_index("qid").label
    for n, s in (("v2 LLM vs human gold", p2), ("v3 LLM vs human gold (rules written after gold errors)", g3)):
        z = s.reindex(go.index); k = ~go.index.isin(GUIDE6); A += [dict(set=n, rows=120, agreement=(z == go.label).mean(), kappa=cohen_kappa_score(z, go.label)), dict(set=n + ", without 6 guideline examples", rows=114, agreement=(z == go.label)[k].mean(), kappa=cohen_kappa_score(z[k], go.label[k]))]
    out(A, "annotation_agreement"); z = p2.reindex(go.index); print("v2 on the six guideline items", (z == go.label)[go.index.isin(GUIDE6)].mean())
    y = [];
    for src, f, st in (("pilot", "enrichment_pilot/pilot_labels_final.csv", "stratum"), ("full", "enrichment_v1/labeling/batch_resolved.csv", "stratum")):
        x = pd.read_csv(f"{D}/{f}"); x = x[x.role == "new"] if src == "full" else x
        for s, k in x.groupby(st):
            for t in ("professional", "challenge"): n = int((k.label == t).sum()); lo, hi = wl(n, len(k)); y.append(dict(source=src, stratum=s, type=t, hits=n, n=len(k), share=n / len(k), lo=lo, hi=hi))
    out(y, "enrichment_yield"); dev["ok"] = (np.array(L)[b1_oof()[1].argmax(1)] == dev.label.values); T, S = evalset("test"); T["ok"] = np.array(L)[S["B1"].argmax(1)] == T.label; out([dict(set=n, label_source=s, n=len(k), B1_accuracy=k.ok.mean()) for n, d in (("dev OOF", dev), ("test", T)) for s, k in d.groupby("label_source")], "accuracy_by_label_source")


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    for b in sys.argv[1:]: print("==", b, flush=True); globals()[b]()
