#!/usr/bin/env python
"""ORGAD-AUDIT, Behavioral Prototype Reconstruction (BPR). Exploratory, local, CPU. Plan: BPR_PLAN.md.

  python analyze_bpr.py results/<greedy>/out results/<s1>/out [--sections audit,unit,proto,nested,geom]

  audit   availability of answers, behaviours, types and hidden states (run before the plan was written)
  unit    M0 == M1 check on every question and every stored layer
  proto   layer 14: prototype classifiers, LR type probe, baselines, controls (plan sections 3-5)
  nested  layer chosen inside the outer training fold (code-rule label sets only)
  geom    descriptive geometry of the sampled vectors (plan section 6) and the PCA figure

Uses only stored greedy and S1 hidden states. Writes results_bpr.json and bpr_scores.npz into the s1 directory.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import analyze as A
import analyze_ext as AX
import analyze_x as X

TYPES = A.TYPES
LAYERS = X.LAYERS                      # layers for which S1 hidden states were stored (gold-blind position)
L14 = LAYERS.index(14)
K = 30
LABELS = ("correct", "corr")           # original grading, corrected grading
LABEL_NAME = {"correct": "orig", "corr": "corr"}
N_BOOT, N_PERM, MIN_N = 2000, 500, 10


# ---------------------------------------------------------------- behaviours and types
def behaviour(s, label):
    """'D' correct, 'E' wrong, 'F' refusal (extractor returned NO ANSWER), 'U' undetermined (corrected grading only)."""
    if s["exact_u"] == "NO ANSWER":
        return "F"
    v = s[label]
    if v is None:
        return "U"
    return "D" if int(v) == 1 else "E"


def types_of(samples, rule, label):
    """A.question_types with the grading given by `label`. Under corrected grading an undetermined answer counts as
    neither correct nor wrong; n stays 30."""
    if label == "correct":
        return A.question_types(samples, K, rule)
    tmp = [dict(correct=int(s[label] == 1), exact_u=s["exact_u"],
                valid_u=int(bool(s["valid_u"]) and s[label] is not None)) for s in samples]
    return A.question_types(tmp, K, rule)


def type_matrix(s_recs, rule, label):
    return np.array([[types_of(r["samples"], rule, label)[t] for t in TYPES] for r in s_recs], bool)


def has_vec(s):
    return s["span_u"] is not None and A.span_scores(s, "u") is not None


# ---------------------------------------------------------------- audit
def audit(gdir, sdir, g_recs, s_recs):
    n = len(g_recs)
    res = dict(n_questions=n, stored_layers=None, by_behaviour={}, types={}, checks={})
    z = np.load(X.chunks(sdir, "s1")[0])
    res["stored_layers"] = z["layers"].tolist() if "layers" in z.files else None
    res["checks"]["s1_feats_u_shape_first_chunk"] = list(z["feats_u"].shape)
    res["checks"]["s1_feats_o_shape_first_chunk"] = list(z["feats_o"].shape)
    fu = z["feats_u"]
    nq = fu.shape[0]
    inval = np.array([[not has_vec(s) for s in r["samples"]] for r in s_recs[:nq]])
    norms = np.linalg.norm(fu[:, :, 0].astype(np.float32), axis=-1)
    res["checks"]["rows_without_position_in_first_chunk"] = int(inval.sum())
    res["checks"]["of_which_stored_vector_is_all_zero_or_nan"] = int(((norms[inval] == 0) | ~np.isfinite(norms[inval])).sum())
    res["checks"]["rows_with_position_with_zero_or_nan_vector"] = int(((norms[~inval] == 0) | ~np.isfinite(norms[~inval])).sum())
    Sg = [r["samples"][0] for r in g_recs]
    res["checks"]["greedy_with_vector"] = int(sum(has_vec(s) for s in Sg))
    for label in LABELS:
        tab = {}
        for b in "DEFU":
            S = [s for r in s_recs for s in r["samples"] if behaviour(s, label) == b]
            tab[b] = dict(n=len(S), share=len(S) / (n * K), with_vector=int(sum(has_vec(s) for s in S)),
                          vector_rate=float(np.mean([has_vec(s) for s in S])) if S else None,
                          hit_max=float(np.mean([s["hit_max"] for s in S])) if S else None)
        res["by_behaviour"][label] = tab
        res["by_behaviour"][label + "|greedy"] = {b: int(sum(behaviour(s, label) == b for s in Sg)) for b in "DEFU"}
        for rule in ("code", "paper"):
            T = type_matrix(s_recs, rule, label)
            gv = np.array([has_vec(s) for s in Sg])
            gc = np.array([s[label] == 1 for s in Sg])
            nvec = np.array([sum(has_vec(s) for s in r["samples"]) for r in s_recs])
            nvD = np.array([sum(has_vec(s) and behaviour(s, label) == "D" for s in r["samples"]) for r in s_recs])
            nvE = np.array([sum(has_vec(s) and behaviour(s, label) == "E" for s in r["samples"]) for r in s_recs])
            rows = {}
            for i, t in enumerate(TYPES):
                m = T[:, i]
                rows[t] = dict(n=int(m.sum()), greedy_vector=int((m & gv).sum()), greedy_vector_and_correct=int((m & gv & gc).sum()),
                               greedy_vector_and_wrong=int((m & gv & ~gc).sum()),
                               questions_with_s1_vector=int((m & (nvec > 0)).sum()),
                               questions_with_D_vector=int((m & (nvD > 0)).sum()), questions_with_E_vector=int((m & (nvE > 0)).sum()),
                               s1_vector_rate=float(nvec[m].sum() / (m.sum() * K)) if m.sum() else None)
            rows["none"] = dict(n=int((~T.any(1)).sum()), greedy_vector=int((~T.any(1) & gv).sum()))
            overlap = (T[:, :, None] & T[:, None, :]).sum(0)
            res["types"][f"{label}|{rule}"] = dict(rows=rows, overlap={a: {b: int(overlap[i, j]) for j, b in enumerate(TYPES)} for i, a in enumerate(TYPES)},
                                                   n_types_per_question={str(k): int((T.sum(1) == k).sum()) for k in range(0, 5)})
    return res


def show_audit(r):
    print("stored layers", r["stored_layers"], r["checks"])
    for k, tab in r["by_behaviour"].items():
        print(k, json.dumps(tab))
    for k, t in r["types"].items():
        print("==", k, "types per question", t["n_types_per_question"])
        for name, row in t["rows"].items():
            print("  ", name, row)


# ---------------------------------------------------------------- loading (one pass over the S1 chunks)
def load_all(gdir, sdir, g_recs, s_recs):
    n, H = len(s_recs), 4096
    G = np.concatenate([np.load(f)["feats"][:, A.POS["exact_u"]][:, LAYERS] for f in X.chunks(gdir, "greedy")]).astype(np.float32)
    D = dict(G=G, V=np.zeros((n, len(LAYERS), H), np.float32), nvec=np.zeros(n, int), rows=[None] * n, rk=[None] * n,
             mean={lab: {b: np.zeros((n, H), np.float32) for b in "DE"} for lab in LABELS},
             cnt={lab: {b: np.zeros(n, int) for b in "DEFU"} for lab in LABELS},
             tot={lab: {b: np.zeros(n, int) for b in "DEFU"} for lab in LABELS},
             unit_err={lab: 0.0 for lab in LABELS}, scale=0.0)
    start = 0
    for f in X.chunks(sdir, "s1"):
        z = np.load(f)
        stored = z["layers"].tolist()
        jidx = [stored.index(l) for l in LAYERS]
        a = z["feats_u"]
        for qi in range(len(a)):
            q = start + qi
            S = s_recs[q]["samples"]
            for lab in LABELS:
                for s in S:
                    D["tot"][lab][behaviour(s, lab)][q] += 1
            v = [k for k, s in enumerate(S) if has_vec(s)]
            if not v:
                continue
            Aq = a[qi][v][:, jidx].astype(np.float32)             # (nv, layers, H)
            D["V"][q] = Aq.mean(0)                                # M0
            D["nvec"][q] = len(v)
            D["rows"][q] = a[qi][v][:, stored.index(14)].copy()   # float16, layer 14
            D["rk"][q] = v
            D["scale"] = max(D["scale"], float(np.abs(D["V"][q]).max()))
            for lab in LABELS:
                beh = np.array([behaviour(S[k], lab) for k in v])
                m1 = np.zeros_like(D["V"][q])
                for b in "DEFU":
                    m = beh == b
                    D["cnt"][lab][b][q] = m.sum()
                    if m.any():
                        mb = Aq[m].mean(0)
                        m1 += m.mean() * mb                       # M1: p_b * mean_b, shares among answers with a vector
                        if b in "DE":
                            D["mean"][lab][b][q] = mb[L14]
                D["unit_err"][lab] = max(D["unit_err"][lab], float(np.abs(m1 - D["V"][q]).max()))
        start += len(a)
        del a, z
    Sg = [r["samples"][0] for r in g_recs]
    D["gv"] = np.array([has_vec(s) for s in Sg])
    D["gcorr"] = {lab: np.array([s[lab] == 1 for s in Sg]) for lab in LABELS}
    D["ncorrect"] = {lab: np.array([sum(s[lab] == 1 for s in r["samples"]) for r in s_recs]) for lab in LABELS}
    tok = [A.span_scores(s, "u") if has_vec(s) else None for s in Sg]
    D["tok"] = np.array([[t[b] for b in X.BASE] if t is not None else [np.nan] * 3 for t in tok])
    D["str"] = np.array([A.string_features(s["exact_u"], r["question"], s["n_tokens"]) for r, s in zip(g_recs, Sg)], float)
    # M1-30: shares over all 30 answers, renormalised over the behaviours that have vectors (layer 14 only)
    D["V30"], D["ok30"] = {}, {}
    for lab in LABELS:
        tD, tE = D["tot"][lab]["D"], D["tot"][lab]["E"]
        cD, cE = D["cnt"][lab]["D"], D["cnt"][lab]["E"]
        ok = (D["nvec"] > 0) & ~((tD > 0) & (cD == 0)) & ~((tE > 0) & (cE == 0)) & ((cD + cE) > 0)
        w = np.where(cD > 0, tD, 0) + np.where(cE > 0, tE, 0)
        w = np.where(w > 0, w, 1)
        D["V30"][lab] = (np.where(cD > 0, tD, 0)[:, None] * D["mean"][lab]["D"] + np.where(cE > 0, tE, 0)[:, None] * D["mean"][lab]["E"]) / w[:, None]
        D["ok30"][lab] = ok
    return D


def unit(D):
    res = dict(max_abs_error_M0_vs_M1=D["unit_err"], max_abs_component_of_question_vectors=D["scale"], tolerance=1e-3,
               passed={lab: bool(D["unit_err"][lab] < 1e-3) for lab in LABELS},
               answers_with_vector_by_behaviour={lab: {b: int(D["cnt"][lab][b].sum()) for b in "DEFU"} for lab in LABELS},
               questions_with_s1_vector=int((D["nvec"] > 0).sum()),
               m1_30_excluded={lab: int(((D["nvec"] > 0) & ~D["ok30"][lab]).sum()) for lab in LABELS},
               m1_30_max_abs_difference_from_M0={lab: float(np.abs(D["V30"][lab][D["ok30"][lab]] - D["V"][D["ok30"][lab], L14]).max()) for lab in LABELS})
    print(json.dumps(res, indent=1))
    assert all(res["passed"].values()), "M0 and M1 differ"
    return res


# ---------------------------------------------------------------- scores
def proto_many(Xte, Vtr, Y, c):
    """cos(X, positive prototype) - cos(X, negative prototype) for every row of Y (m x n_train, 0/1). c: centre or None."""
    Yf = np.asarray(Y, np.float32)
    n1 = Yf.sum(1, keepdims=True)
    pos, neg = Yf @ Vtr / n1, (1 - Yf) @ Vtr / (Yf.shape[1] - n1)
    Xc = Xte
    if c is not None:
        pos, neg, Xc = pos - c, neg - c, Xte - c
    nx = np.linalg.norm(Xc, axis=1)[:, None]

    def cs(P):
        return (Xc @ P.T) / (nx * np.linalg.norm(P, axis=1)[None] + 1e-12)
    return cs(pos) - cs(neg)                                      # (n_test, m)


def small(Ftr, ytr, Fte):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Ftr, ytr).decision_function(Fte)


def score(method, D, li, tr, te, y):
    Xg = D["G"][:, li]
    if method == "lr":
        return X.fit(Xg[tr], y[tr], None, 1.0).decision_function(Xg[te])
    V = D["V"][:, li] if method == "ps" else Xg
    return proto_many(Xg[te], V[tr], y[tr][None], Xg[tr].mean(0))[:, 0]


def two_classes(y, k=2):
    return y.sum() >= k and (~y).sum() >= k


def inner_oof(method, D, li, tr, y, n_splits):
    out = np.full(len(tr), np.nan)
    for a, b in KFold(n_splits, shuffle=True, random_state=0).split(tr):
        if not two_classes(y[tr[a]]):
            return None
        out[b] = score(method, D, li, tr[a], tr[b], y)
    return out


def cosv(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def boot_auc(yy, M, n_boot=N_BOOT, seed=A.BOOT_SEED):
    rng = np.random.default_rng(seed)
    m = len(yy)
    out = np.empty((n_boot, M.shape[1]))
    for b in range(n_boot):
        i = rng.integers(0, m, m)
        out[b] = X.auc_cols(yy[i], M[i])
    return out


def table(yy, cols, pairs):
    """AUROC, AUPRC, bootstrap intervals and paired differences of complete columns."""
    names = [k for k, v in cols.items() if not np.isnan(v).any()]
    if not names or not two_classes(yy, 1):
        return dict(cols={}, diffs=[]), {}
    M = np.column_stack([cols[k] for k in names])
    au = X.auc_cols(yy, M)
    bo = boot_auc(yy, M)
    out = {k: dict(auc=float(au[i]), ci=A.ci(bo[:, i]), auprc=float(average_precision_score(yy, M[:, i]))) for i, k in enumerate(names)}
    diffs = []
    for a, b in pairs:
        if a in names and b in names:
            dd = bo[:, names.index(a)] - bo[:, names.index(b)]
            diffs.append(dict(a=a, b=b, diff=float(au[names.index(a)] - au[names.index(b)]), ci=A.ci(dd), p=AX.pval(dd)))
    return dict(cols=out, diffs=diffs), {k: float(au[i]) for i, k in enumerate(names)}


GREEDY_ONLY = ["base_tok", "base_str", "base_cprobe"]


def cprobe(D, cache, lab, f, folds):
    """Decision values (all questions with a greedy vector) of the correctness probe of outer fold f, layer 14."""
    if (lab, f) not in cache:
        Xg = D["G"][:, L14]
        tr = np.where(D["gv"] & (folds != f))[0]
        out = np.full(len(folds), np.nan)
        out[D["gv"]] = X.fit(Xg[tr], D["gcorr"][lab][tr].astype(int), None, 1.0).decision_function(Xg[D["gv"]])
        cache[(lab, f)] = out
    return cache[(lab, f)]


def run_task(D, y, elig, folds, lab, cache, rng_perm):
    n = len(y)
    gv, sv = D["gv"], D["nvec"] > 0
    Xg, Vs = D["G"][:, L14], D["V"][:, L14]
    ev = gv & elig
    com = gv & sv & elig
    res = dict(n_pos=int(y[ev].sum()), n_neg=int((~y[ev]).sum()), n_eligible_questions=int(elig.sum()),
               n_train_common=int(com.sum()))
    res["sufficient"] = bool(res["n_pos"] >= MIN_N and res["n_neg"] >= MIN_N)
    F = sorted(set(folds.tolist()))
    split = {f: (np.where(com & (folds != f))[0], np.where(ev & (folds == f))[0]) for f in F}
    if not all(two_classes(y[tr]) for tr, _ in split.values()):
        res["skipped"] = "a training fold has fewer than 2 questions of one class"
        return res, {}
    res["train_pos_per_fold"] = [int(y[tr].sum()) for tr, _ in split.values()]
    avail = {b: all(((D["cnt"][lab][b][tr] > 0) & y[tr]).sum() >= 5 and ((D["cnt"][lab][b][tr] > 0) & ~y[tr]).sum() >= 5
                    for tr, _ in split.values()) for b in "DE"}
    res["m2_components_available"] = avail
    names = ["ps_raw", "ps_cen", "pg_raw", "pg_cen", "ps_all_cen", "pg_all_cen", "ps30_cen", "lr",
             "base_tok", "base_str", "base_cprobe", "orc_greedy_correct", "orc_d"] + [f"ps2_{b}" for b in "DE" if avail[b]]
    if any(avail.values()):
        names.append("ps2_comb")
    cols = {k: np.full(n, np.nan) for k in names}
    perm = {k: np.full((n, N_PERM), np.nan, np.float32) for k in ("ps_cen", "pg_cen")}
    added = {k: np.full(n, np.nan) for k in ("base", "base+ps", "base+pg", "base+lr", "obase", "obase+ps", "obase+pg", "obase+lr")}
    added_ok = True
    dirs = []
    base10 = np.column_stack([D["tok"], D["str"]])
    for f, (tr, te) in split.items():
        if not len(te):
            continue
        ytr = y[tr]
        c = Xg[tr].mean(0)
        Y1 = ytr[None]
        cols["ps_raw"][te] = proto_many(Xg[te], Vs[tr], Y1, None)[:, 0]
        cols["ps_cen"][te] = proto_many(Xg[te], Vs[tr], Y1, c)[:, 0]
        cols["pg_raw"][te] = proto_many(Xg[te], Xg[tr], Y1, None)[:, 0]
        cols["pg_cen"][te] = proto_many(Xg[te], Xg[tr], Y1, c)[:, 0]
        trS, trG = np.where(sv & elig & (folds != f))[0], np.where(gv & elig & (folds != f))[0]
        cG = Xg[trG].mean(0)
        cols["ps_all_cen"][te] = proto_many(Xg[te], Vs[trS], y[trS][None], cG)[:, 0]
        cols["pg_all_cen"][te] = proto_many(Xg[te], Xg[trG], y[trG][None], cG)[:, 0]
        t30 = tr[D["ok30"][lab][tr]]
        if two_classes(y[t30]):
            cols["ps30_cen"][te] = proto_many(Xg[te], D["V30"][lab][t30], y[t30][None], c)[:, 0]
        comp = []
        for b in "DE":
            if avail[b]:
                tb = tr[D["cnt"][lab][b][tr] > 0]
                cols[f"ps2_{b}"][te] = proto_many(Xg[te], D["mean"][lab][b][tb], y[tb][None], c)[:, 0]
                comp.append(cols[f"ps2_{b}"][te])
        if comp:
            cols["ps2_comb"][te] = np.mean(comp, 0)
        clf = X.fit(Xg[tr], ytr.astype(int), None, 1.0)
        cols["lr"][te] = clf.decision_function(Xg[te])
        w = clf.coef_[0]
        dS = Vs[tr][ytr].mean(0) - Vs[tr][~ytr].mean(0)
        dG = Xg[tr][ytr].mean(0) - Xg[tr][~ytr].mean(0)
        dirs.append(dict(lr_vs_ps=cosv(w, dS), lr_vs_pg=cosv(w, dG), ps_vs_pg=cosv(dS, dG)))
        cols["base_tok"][te] = small(D["tok"][tr], ytr, D["tok"][te])
        cols["base_str"][te] = small(D["str"][tr], ytr, D["str"][te])
        cp = cprobe(D, cache, lab, f, folds)
        cols["base_cprobe"][te] = small(cp[tr, None], ytr, cp[te, None])
        gc = D["gcorr"][lab].astype(float)
        cols["orc_greedy_correct"][te] = small(gc[tr, None], ytr, gc[te, None])
        dd = D["ncorrect"][lab] / K
        cols["orc_d"][te] = small(dd[tr, None], ytr, dd[te, None])
        # label permutation inside the training questions
        P = np.array([rng_perm.permutation(ytr) for _ in range(N_PERM)])
        perm["ps_cen"][te] = proto_many(Xg[te], Vs[tr], P, c)
        perm["pg_cen"][te] = proto_many(Xg[te], Xg[tr], P, c)
        # added value over greedy-only baselines; the method score of training questions is out-of-fold inside the training fold
        if added_ok:
            zs = {m: inner_oof(m, D, L14, tr, y, 5) for m in ("ps", "pg", "lr")}
            if any(v is None for v in zs.values()):
                added_ok = False
            else:
                zt = dict(ps=cols["ps_cen"][te], pg=cols["pg_cen"][te], lr=cols["lr"][te])
                for pre, B in (("base", base10), ("obase", np.column_stack([base10, gc]))):
                    added[pre][te] = small(B[tr], ytr, B[te])
                    for m in ("ps", "pg", "lr"):
                        added[f"{pre}+{m}"][te] = small(np.column_stack([B[tr], zs[m]]), ytr, np.column_stack([B[te], zt[m]]))
    evi = np.where(ev)[0]
    yy = y[evi]
    sub = {k: v[evi] for k, v in cols.items()}
    t0, au = table(yy, sub, [])
    best = max((k for k in GREEDY_ONLY if k in au), key=lambda k: au[k], default=None)
    pairs = [("ps_cen", "pg_cen"), ("ps_cen", "lr"), ("pg_cen", "lr"), ("ps2_comb", "ps_cen"), ("ps_raw", "pg_raw"),
             ("ps_all_cen", "pg_all_cen"), ("ps30_cen", "ps_cen"), ("lr", "orc_greedy_correct")]
    if best:
        pairs += [("ps_cen", best), ("pg_cen", best), ("lr", best)]
    t, _ = table(yy, sub, pairs)
    res.update(t)
    res["best_greedy_only_baseline"] = best
    res["perm"] = {}
    for k in perm:
        null = X.auc_cols(yy, perm[k][evi].astype(np.float64))
        res["perm"][k] = dict(observed=au.get(k), null_mean=float(np.nanmean(null)), null_q975=float(np.nanpercentile(null, 97.5)),
                              p=float((1 + (null >= au[k]).sum()) / (1 + N_PERM)) if k in au else None)
    res["direction_cosine"] = dict(folds=dirs, mean={k: float(np.mean([d[k] for d in dirs])) for k in dirs[0]},
                                   min={k: float(np.min([d[k] for d in dirs])) for k in dirs[0]},
                                   max={k: float(np.max([d[k] for d in dirs])) for k in dirs[0]})
    # correctness of the greedy answer held fixed
    res["by_greedy_correctness"] = {}
    for sname, m in (("greedy_correct", D["gcorr"][lab][evi]), ("greedy_wrong", ~D["gcorr"][lab][evi])):
        ys = yy[m]
        entry = dict(n_pos=int(ys.sum()), n_neg=int((~ys).sum()))
        entry["sufficient"] = bool(entry["n_pos"] >= MIN_N and entry["n_neg"] >= MIN_N)
        if two_classes(ys, 1):
            keep = {k: sub[k][m] for k in ("ps_cen", "pg_cen", "lr", "base_tok", "base_str", "base_cprobe") if k in au}
            entry.update(table(ys, keep, [("ps_cen", "pg_cen"), ("ps_cen", "lr")])[0])
        res["by_greedy_correctness"][sname] = entry
    if added_ok:
        res["added_value"] = table(yy, {k: v[evi] for k, v in added.items()},
                                   [(f"{p}+{m}", p) for p in ("base", "obase") for m in ("ps", "pg", "lr")])[0]
    else:
        res["added_value"] = dict(skipped="an inner training split has fewer than 2 questions of one class")
    return res, sub


def task_list(T, D, lab):
    n = len(T)
    t = {name: T[:, i] for i, name in enumerate(TYPES)}
    gc, nc = D["gcorr"][lab], D["ncorrect"][lab]
    allq = np.ones(n, bool)
    C, E = t["C1"] | t["C2"], t["E1"] | t["E2"]
    tasks = {name: (t[name], allq) for name in TYPES}
    tasks["B2_vs_B1|greedy_correct"] = (t["B2"], (t["B1"] ^ t["B2"]) & gc)
    tasks["C2_vs_C1|greedy_wrong"] = (t["C2"], (t["C1"] ^ t["C2"]) & ~gc)
    tasks["E_vs_C"] = (E, C ^ E)
    tasks["E_vs_C|never_correct"] = (E, (C ^ E) & (nc == 0))
    tasks["E_vs_C|sometimes_correct"] = (E, (C ^ E) & (nc > 0))
    return tasks


def proto(D, s_recs, folds, sdir):
    res, scores = {}, {}
    cache = {}
    for lab in LABELS:
        for rule in ("code", "paper"):
            ls = f"{LABEL_NAME[lab]}|{rule}"
            T = type_matrix(s_recs, rule, lab)
            res[ls] = {}
            rng = np.random.default_rng(777)
            for name, (y, elig) in task_list(T, D, lab).items():
                r, sub = run_task(D, y, elig, folds, lab, cache, rng)
                res[ls][name] = r
                for k, v in sub.items():
                    scores[f"{ls}|{name}|{k}"] = v.astype(np.float32)
                c = r.get("cols", {})
                X.say(ls, name, f"pos {r['n_pos']} neg {r['n_neg']}", "" if r["sufficient"] else "INSUFFICIENT", r.get("skipped", ""),
                      " ".join(f"{k} {c[k]['auc']:.3f}" for k in ("ps_cen", "pg_cen", "lr", "base_tok", "base_str", "base_cprobe", "orc_d") if k in c))
            ps = {t: next((d["p"] for d in res[ls][t].get("diffs", []) if (d["a"], d["b"]) == ("ps_cen", "pg_cen")), None)
                  for t in TYPES if res[ls][t]["sufficient"]}
            ps = {k: v for k, v in ps.items() if v is not None}
            res[ls]["holm_ps_minus_pg"] = dict(raw=ps, holm=AX.holm(ps) if ps else {})
    np.savez_compressed(Path(sdir) / "bpr_scores.npz", **scores)
    return res


# ---------------------------------------------------------------- nested layer choice
def nested(D, s_recs, folds):
    res = {}
    gv, sv = D["gv"], D["nvec"] > 0
    for lab in LABELS:
        ls = f"{LABEL_NAME[lab]}|code"
        T = type_matrix(s_recs, "code", lab)
        res[ls] = {}
        for name, (y, elig) in task_list(T, D, lab).items():
            if "E_vs_C" in name:
                continue
            ev, com = gv & elig, gv & sv & elig
            if not (y[ev].sum() >= MIN_N and (~y[ev]).sum() >= MIN_N):
                res[ls][name] = dict(skipped="insufficient")
                continue
            cols = {m: np.full(len(y), np.nan) for m in ("ps", "pg", "lr")}
            chosen = {m: [] for m in cols}
            ok = True
            for f in sorted(set(folds.tolist())):
                tr, te = np.where(com & (folds != f))[0], np.where(ev & (folds == f))[0]
                for m in cols:
                    inner = []
                    for li in range(len(LAYERS)):
                        z = inner_oof(m, D, li, tr, y, 3)
                        inner.append(np.nan if z is None else float(X.auc_cols(y[tr], z[:, None])[0]))
                    if np.all(np.isnan(inner)):
                        li = L14
                    else:
                        li = int(np.nanargmax(inner))
                        if not np.isnan(inner[L14]) and inner[L14] >= np.nanmax(inner) - 1e-12:
                            li = L14
                    chosen[m].append(LAYERS[li])
                    if not two_classes(y[tr]):
                        ok = False
                        continue
                    cols[m][te] = score(m, D, li, tr, te, y)
            if not ok:
                res[ls][name] = dict(skipped="a training fold has fewer than 2 questions of one class")
                continue
            evi = np.where(ev)[0]
            t, _ = table(y[evi], {k: v[evi] for k, v in cols.items()}, [("ps", "pg"), ("ps", "lr"), ("pg", "lr")])
            t.update(chosen_layers=chosen, n_pos=int(y[evi].sum()), n_neg=int((~y[evi]).sum()))
            res[ls][name] = t
            X.say("nested", ls, name, " ".join(f"{k} {v['auc']:.3f}" for k, v in t["cols"].items()), chosen)
    return res


# ---------------------------------------------------------------- geometry (descriptive)
def pair_dist(U):
    """Mean pairwise cosine distance of the rows of U (unit vectors)."""
    m = len(U)
    if m < 2:
        return np.nan
    s = U.sum(0)
    return float(1 - (s @ s - m) / (m * (m - 1)))


def unitv(Am):
    return Am / (np.linalg.norm(Am, axis=-1, keepdims=True) + 1e-12)


def cdist1(a, b):
    return 1 - cosv(a, b)


def geom(D, g_recs, s_recs, figdir):
    n = len(s_recs)
    has = np.where(D["nvec"] > 0)[0]
    mu = np.zeros(4096, np.float64)
    for q in has:
        mu += D["rows"][q].astype(np.float64).sum(0)
    mu = (mu / D["nvec"].sum()).astype(np.float32)
    meas = {}

    def put(k, q, v):
        meas.setdefault(k, np.full(n, np.nan))[q] = v
    for q in has:
        Aq = D["rows"][q].astype(np.float32)
        S = [s_recs[q]["samples"][k] for k in D["rk"][q]]
        g = D["G"][q, L14] if D["gv"][q] else None
        put("var_all", q, float(((Aq - Aq.mean(0)) ** 2).sum(1).mean()))
        put("n_vectors", q, len(Aq))
        for mode, off in (("raw", 0.0), ("cen", mu)):
            U = unitv(Aq - off)
            put(f"pair_all|{mode}", q, pair_dist(U))
            if g is not None:
                put(f"greedy_to_mean|{mode}", q, cdist1(g - off, Aq.mean(0) - off))
                put(f"greedy_to_samples|{mode}", q, float(1 - (U @ unitv(g - off)).mean()))
            for lab in LABELS:
                L = LABEL_NAME[lab]
                beh = np.array([behaviour(s, lab) for s in S])
                mD, mE = beh == "D", beh == "E"
                put(f"pair_D|{mode}|{L}", q, pair_dist(U[mD]))
                put(f"pair_E|{mode}|{L}", q, pair_dist(U[mE]))
                if mD.any() and mE.any():
                    put(f"meanD_to_meanE|{mode}|{L}", q, cdist1(Aq[mD].mean(0) - off, Aq[mE].mean(0) - off))
                if g is not None:
                    if mD.any():
                        put(f"greedy_to_meanD|{mode}|{L}", q, cdist1(g - off, Aq[mD].mean(0) - off))
                    if mE.any():
                        put(f"greedy_to_meanE|{mode}|{L}", q, cdist1(g - off, Aq[mE].mean(0) - off))
                if mE.sum() >= 2:
                    UE = U[mE]
                    strs = np.array([s["exact_u"].strip().lower() for s, m in zip(S, mE) if m])
                    Gm = 1 - UE @ UE.T
                    iu = np.triu_indices(len(UE), 1)
                    same = (strs[:, None] == strs[None])[iu]
                    dv = Gm[iu]
                    if same.any():
                        put(f"E_same_string|{mode}|{L}", q, float(dv[same].mean()))
                    if (~same).any():
                        put(f"E_diff_string|{mode}|{L}", q, float(dv[~same].mean()))
                    if mode == "raw":
                        AE = Aq[mE]
                        put(f"var_E|{L}", q, float(((AE - AE.mean(0)) ** 2).sum(1).mean()))
                        put(f"n_E_vectors|{L}", q, int(mE.sum()))
                        put(f"n_distinct_wrong_strings_with_vector|{L}", q, len(set(strs.tolist())))
    res = dict(n_questions_with_vectors=int(len(has)), by_type={}, creative_vs_stubborn={})

    def summ(v):
        v = v[~np.isnan(v)]
        return dict(n=int(len(v)), median=float(np.median(v)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75))) if len(v) else dict(n=0)
    for lab in LABELS:
        L = LABEL_NAME[lab]
        T = type_matrix(s_recs, "code", lab)
        keys = [k for k in meas if k.count("|") < 2 or k.endswith("|" + L)]
        groups = {t: T[:, i] for i, t in enumerate(TYPES)}
        groups["none"] = ~T.any(1)
        groups["all"] = np.ones(n, bool)
        res["by_type"][f"{L}|code"] = {k: {gname: summ(meas[k][m]) for gname, m in groups.items()} for k in keys}
        C, E = groups["C1"] | groups["C2"], groups["E1"] | groups["E2"]
        nc = D["ncorrect"][lab]
        out = {}
        for sname, m in (("all", C ^ E), ("never_correct", (C ^ E) & (nc == 0)), ("sometimes_correct", (C ^ E) & (nc > 0))):
            rows = {}
            for k in keys:
                v = meas[k]
                i = np.where(m & ~np.isnan(v))[0]
                yy = E[i]
                if yy.sum() < 2 or (~yy).sum() < 2:
                    rows[k] = dict(n_creative=int(yy.sum()), n_stubborn=int((~yy).sum()))
                    continue
                bo = boot_auc(yy, v[i][:, None], 1000)
                rows[k] = dict(n_creative=int(yy.sum()), n_stubborn=int((~yy).sum()), auc=float(X.auc_cols(yy, v[i][:, None])[0]), ci=A.ci(bo[:, 0]),
                               median_creative=float(np.median(v[i][yy])), median_stubborn=float(np.median(v[i][~yy])),
                               sufficient=bool(yy.sum() >= MIN_N and (~yy).sum() >= MIN_N))
            out[sname] = rows
        res["creative_vs_stubborn"][f"{L}|code"] = out
    # PCA picture of the question vectors (figure only)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        T = type_matrix(s_recs, "code", "correct")
        V = D["V"][has, L14]
        Vc = V - V.mean(0)
        Uu, Sv, _ = np.linalg.svd(Vc, full_matrices=False)
        pc = Uu[:, :2] * Sv[:2]
        evr = (Sv ** 2 / (Sv ** 2).sum())[:2]
        res["pca_explained_variance_ratio"] = [float(e) for e in evr]
        grp = [("no type", ~T.any(1), "#BBBBBB"), ("B1", T[:, 1], "#0072B2"), ("B2", T[:, 2], "#56B4E9"),
               ("C1/C2", T[:, 3] | T[:, 4], "#D55E00"), ("D", T[:, 5], "#009E73"), ("E1/E2", T[:, 6] | T[:, 7], "#CC79A7")]
        fig, ax = plt.subplots(figsize=(7, 5.2), dpi=150)
        for name, m, col in grp:
            mm = m[has]
            ax.scatter(pc[mm, 0], pc[mm, 1], s=14, c=col, label=f"{name} ({int(mm.sum())})", alpha=0.85, edgecolors="white", linewidths=0.4)
        ax.set_xlabel(f"PC1 ({evr[0]:.1%} of variance)")
        ax.set_ylabel(f"PC2 ({evr[1]:.1%} of variance)")
        ax.set_title("Question vectors (mean of sampled answers, layer 14)\ntypes: original grading, code rule; types overlap", fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=8, loc="best")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout()
        Path(figdir).mkdir(exist_ok=True)
        fig.savefig(Path(figdir) / "fig_bpr_pca.png")
        plt.close(fig)
    except Exception as e:                                         # the figure is optional
        res["pca_error"] = repr(e)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("greedy")
    ap.add_argument("s1")
    ap.add_argument("--sections", default="unit,proto,nested,geom")
    args = ap.parse_args()
    g_recs, s_recs = X.load_recs(args.greedy, "greedy"), X.load_recs(args.s1, "s1")
    AX.annotate(g_recs, False)
    AX.annotate(s_recs, True)
    yo = np.array([r["samples"][0]["correct"] for r in g_recs])
    folds = np.zeros(len(g_recs), int)
    for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(np.arange(len(yo)), yo)):
        folds[te] = f
    out = Path(args.s1) / "results_bpr.json"
    res = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    secs = args.sections.split(",")
    D = load_all(args.greedy, args.s1, g_recs, s_recs) if set(secs) - {"audit"} else None
    for sec in secs:
        X.say("section", sec)
        if sec == "audit":
            res[sec] = audit(args.greedy, args.s1, g_recs, s_recs)
            show_audit(res[sec])
        elif sec == "unit":
            res[sec] = unit(D)
        elif sec == "proto":
            res[sec] = proto(D, s_recs, folds, args.s1)
        elif sec == "nested":
            res[sec] = nested(D, s_recs, folds)
        elif sec == "geom":
            res[sec] = geom(D, g_recs, s_recs, Path(__file__).parent / "figures")
        out.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
