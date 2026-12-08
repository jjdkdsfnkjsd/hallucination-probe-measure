#!/usr/bin/env python
"""ORGAD-AUDIT, prereg amendment 4. Local, CPU.

  python analyze_y.py results/<greedy>/out results/<s1>/out [--extra results/<extra>/out] [--sections y1,y2,y1det,y3]

  y1     extraction-failure asymmetry and the common-valid-answer comparison      exploratory (after seeing S1 results)
  y2     why the within-question gain is larger under corrected grading          exploratory
  y1det  deterministic-parser position, selection effect (needs --extra)         exploratory
  y3     validation with a probe trained on the train split, on S2 and S1        statistic fixed before the data (needs --extra)

Writes results_y.json into the s1 directory (sections are merged).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

import analyze as A
import analyze_ext as AX
import analyze_x as X

BASE = X.BASE
N_BOOT = 1000


def feats_multi(out, mode, pos, layers, key="feats"):
    parts = []
    for f in X.chunks(out, mode):
        a = np.load(f)[key]
        parts.append(a[:, pos][:, layers] if pos is not None else a[:, layers])
    return np.concatenate(parts)                      # float16 (n, len(layers), H)


def rows_feats(out, mode, key, j, rq, rk):
    parts, start = [], 0
    for f in X.chunks(out, mode):
        a = np.load(f)[key]
        a = a[:, :, j] if j is not None else a
        m = (rq >= start) & (rq < start + len(a))
        parts.append(a[rq[m] - start, rk[m]])
        start += len(a)
    return np.concatenate(parts)


def flat(s_recs, keep):
    """Flat (question, sample) rows for which keep(sample) is true."""
    rq, rk = [], []
    for q, r in enumerate(s_recs):
        for k, s in enumerate(r["samples"]):
            if keep(s):
                rq.append(q); rk.append(k)
    return np.array(rq), np.array(rk)


def col(s_recs, rq, rk, fn, dtype=float):
    return np.array([fn(s_recs[q]["samples"][k], s_recs[q]) for q, k in zip(rq, rk)], dtype)


def ok(s, path):
    return s[f"span_{path}"] is not None and A.span_scores(s, path) is not None


def summarize(rq, y, cols, folds_q, n, seed=A.BOOT_SEED, n_boot=N_BOOT):
    """Fold-averaged pooled AUROC and macro within-question AUROC of every column, question-level bootstrap."""
    names = list(cols)
    M = np.column_stack([cols[k] for k in names])
    rows_of = [np.where(rq == q)[0] for q in range(n)]
    has = np.array([len(r) > 0 for r in rows_of])
    d = np.array([y[r].mean() if len(r) else np.nan for r in rows_of])
    both = has & (d > 0) & (d < 1)
    W = np.full((n, len(names)), np.nan)
    for q in np.where(both)[0]:
        W[q] = X.auc_cols(y[rows_of[q]], M[rows_of[q]])
    fq = [np.where((folds_q == f) & has)[0] for f in sorted(set(folds_q.tolist()))]

    def stat(qs_by_fold):
        pooled = np.zeros(len(names))
        for qs in qs_by_fold:
            ii = np.concatenate([rows_of[q] for q in qs])
            pooled += X.auc_cols(y[ii], M[ii]) / len(qs_by_fold)
        allq = np.concatenate(qs_by_fold)
        return pooled, np.nanmean(W[allq[both[allq]]], 0) if both[allq].any() else np.full(len(names), np.nan)

    p0, w0 = stat(fq)
    rng = np.random.default_rng(seed)
    bp, bw = np.zeros((n_boot, len(names))), np.zeros((n_boot, len(names)))
    for b in range(n_boot):
        bp[b], bw[b] = stat([rng.choice(q, len(q)) for q in fq])
    res = dict(n_answers=int(len(y)), accuracy=float(y.mean()), n_questions=int(has.sum()), n_questions_within=int(both.sum()), cols={})
    for i, k in enumerate(names):
        res["cols"][k] = dict(pooled=float(p0[i]), pooled_ci=A.ci(bp[:, i]), within=float(w0[i]), within_ci=A.ci(bw[:, i]))
    boots = {k: (bp[:, i], bw[:, i]) for i, k in enumerate(names)}
    point = {k: (p0[i], w0[i]) for i, k in enumerate(names)}

    def diff(a, b, which="within"):
        j = 1 if which == "within" else 0
        dd = boots[a][j] - boots[b][j]
        return dict(a=a, b=b, metric=which, diff=float(point[a][j] - point[b][j]), ci=A.ci(dd), p=AX.pval(dd))
    return res, diff


def oof(train, folds, rq, Xg, yg, vg, Xs, ys, tr_mask):
    """Out-of-fold scores of all S1 rows. train 'G': greedy answers; 'S': S1 rows in tr_mask, question-weighted."""
    out = np.full(len(rq), np.nan)
    for f in sorted(set(folds.tolist())):
        te = folds[rq] == f
        if train == "G":
            i = np.where((folds != f) & vg)[0]
            clf = X.fit(Xg[i], yg[i], None, 1.0)
        else:
            i = np.where(~te & tr_mask)[0]
            w = 1.0 / np.bincount(rq[i], minlength=len(folds))[rq[i]]
            clf = X.fit(Xs[i].astype(np.float32), ys[i], w, 1.0)
        out[te] = clf.decision_function(Xs[te].astype(np.float32))
    return out


def base_cols(s_recs, rq, rk, path):
    t = [A.span_scores(s_recs[q]["samples"][k], path) for q, k in zip(rq, rk)]
    return {b: np.array([x[b] for x in t]) for b in BASE}


def lab_arr(recs_samples, key):
    return np.array([np.nan if s[key] is None else float(s[key]) for s in recs_samples])


# ---------------------------------------------------------------- Y1
def y1(gdir, sdir, g_recs, s_recs, folds):
    n = len(g_recs)
    res = dict(failure_table={}, validity_as_predictor={})
    sets = dict(greedy=[(q, s) for q, r in enumerate(g_recs) for s in r["samples"]],
                s1=[(q, s) for q, r in enumerate(s_recs) for s in r["samples"]])
    for name, items in sets.items():
        for key in ("correct", "corr"):
            for cls in (1, 0):
                S = [s for _, s in items if s[key] is not None and int(s[key]) == cls]
                fail = [s for s in S if s["span_u"] is None]
                res["failure_table"][f"{name}|{key}|{cls}"] = dict(
                    n=len(S), valid_u=float(np.mean([s["span_u"] is not None for s in S])),
                    valid_o=float(np.mean([s["span_o"] is not None for s in S])),
                    hit_max=float(np.mean([s["hit_max"] for s in S])),
                    valid_u_if_hit_max=float(np.mean([s["span_u"] is not None for s in S if s["hit_max"]] or [np.nan])),
                    valid_u_if_not_hit_max=float(np.mean([s["span_u"] is not None for s in S if not s["hit_max"]] or [np.nan])),
                    fail_no_answer=float(np.mean([s["exact_u"] == "NO ANSWER" for s in fail] or [np.nan])),
                    fail_extraction_flagged_invalid=float(np.mean([s["exact_u"] != "NO ANSWER" and s["valid_u"] != 1 for s in fail] or [np.nan])),
                    fail_other=float(np.mean([s["exact_u"] != "NO ANSWER" and s["valid_u"] == 1 for s in fail] or [np.nan])))
            if name == "s1":
                rq, rk = flat(s_recs, lambda s: s[key] is not None)
                y = col(s_recs, rq, rk, lambda s, r: int(s[key]), int)
                c = dict(valid_u=col(s_recs, rq, rk, lambda s, r: float(s["span_u"] is not None)),
                         valid_o=col(s_recs, rq, rk, lambda s, r: float(s["span_o"] is not None)),
                         not_hit_max=col(s_recs, rq, rk, lambda s, r: float(not s["hit_max"])))
                res["validity_as_predictor"][key], _ = summarize(rq, y, c, folds, n)
    # common valid answers: both extraction positions valid, corrected grade determined; layer 30 for both paths
    rq, rk = flat(s_recs, lambda s: ok(s, "u") and ok(s, "o") and s["corr"] is not None)
    s_layers = np.load(X.chunks(sdir, "s1")[0])["layers"].tolist()
    Xs = dict(u=rows_feats(sdir, "s1", "feats_u", s_layers.index(30), rq, rk), o=rows_feats(sdir, "s1", "feats_o", None, rq, rk))
    Sg = [r["samples"][0] for r in g_recs]
    same_tok = col(s_recs, rq, rk, lambda s, r: s["span_u"][1] == s["span_o"][1], bool)
    all_rows = np.ones(len(rq), bool)
    res["common"] = dict(n_answers=int(len(rq)), n_same_last_token=int(same_tok.sum()), layer=30, sets={})
    scores = {}
    for key in ("correct", "corr"):
        ys = col(s_recs, rq, rk, lambda s, r: int(s[key]), int)
        cols = {}
        for p in ("u", "o"):
            Xg = X.greedy_feats(gdir, A.POS[f"exact_{p}"], 30)
            vg = np.array([ok(s, p) and s[key] is not None for s in Sg])
            yg = np.array([int(s[key]) if s[key] is not None else 0 for s in Sg])
            for tr in ("G", "S"):
                cols[f"probe {p} {tr}->S"] = oof(tr, folds, rq, Xg, yg, vg, Xs[p], ys, all_rows)
            cols[f"mean_logprob {p}"] = base_cols(s_recs, rq, rk, p)["mean_logprob"]
        r_all, diff = summarize(rq, ys, cols, folds, n)
        r_all["differences"] = [diff(f"probe o {t}->S", f"probe u {t}->S", w) for t in ("G", "S") for w in ("pooled", "within")]
        r_same, _ = summarize(rq[same_tok], ys[same_tok], {k: v[same_tok] for k, v in cols.items()}, folds, n)
        r_diff, _ = summarize(rq[~same_tok], ys[~same_tok], {k: v[~same_tok] for k, v in cols.items()}, folds, n)
        res["common"]["sets"][key] = dict(all=r_all, same_last_token=r_same, different_last_token=r_diff)
    return res


# ---------------------------------------------------------------- Y2
def y2(gdir, sdir, g_recs, s_recs, folds):
    n = len(g_recs)
    rq, rk = flat(s_recs, lambda s: ok(s, "u") and s["corr"] is not None)
    s_layers = np.load(X.chunks(sdir, "s1")[0])["layers"].tolist()
    Xs = rows_feats(sdir, "s1", "feats_u", s_layers.index(14), rq, rk)
    Xg = X.greedy_feats(gdir, A.POS["exact_u"], 14)
    Sg = [r["samples"][0] for r in g_recs]
    Y = {k: col(s_recs, rq, rk, lambda s, r: int(s[k]), int) for k in ("correct", "corr")}
    all_rows = np.ones(len(rq), bool)
    sc = {}
    for key in ("correct", "corr"):
        vg = np.array([ok(s, "u") and s[key] is not None for s in Sg])
        yg = np.array([int(s[key]) if s[key] is not None else 0 for s in Sg])
        for tr in ("G", "S"):
            sc[f"probe {tr}->S trained on {key}"] = oof(tr, folds, rq, Xg, yg, vg, Xs, Y[key], all_rows)
    sc.update(base_cols(s_recs, rq, rk, "u"))
    str_s = np.array([A.string_features(s_recs[q]["samples"][k]["exact_u"], s_recs[q]["question"], s_recs[q]["samples"][k]["n_tokens"])
                      for q, k in zip(rq, rk)], float)
    str_g = np.array([A.string_features(s["exact_u"], r["question"], s["n_tokens"]) for r, s in zip(g_recs, Sg)], float)
    for key in ("correct", "corr"):
        vg = np.array([ok(s, "u") and s[key] is not None for s in Sg])
        yg = np.array([int(s[key]) if s[key] is not None else 0 for s in Sg])
        out = np.full(len(rq), np.nan)
        for f in range(5):
            i = np.where((folds != f) & vg)[0]
            te = folds[rq] == f
            out[te] = A.string_model().fit(str_g[i], yg[i]).decision_function(str_s[te])
        sc[f"answer_string (greedy-trained on {key})"] = out
    res = dict(n_answers=int(len(rq)), agreement=dict(
        orig1_corr1=int(((Y["correct"] == 1) & (Y["corr"] == 1)).sum()), orig1_corr0=int(((Y["correct"] == 1) & (Y["corr"] == 0)).sum()),
        orig0_corr1=int(((Y["correct"] == 0) & (Y["corr"] == 1)).sum()), orig0_corr0=int(((Y["correct"] == 0) & (Y["corr"] == 0)).sum())))
    # (a) train label x evaluation label on all rows; (b) the same on questions mixed under both gradings
    rows_of = [np.where(rq == q)[0] for q in range(n)]
    mixed = lambda y: np.array([len(r) > 0 and 0 < y[r].mean() < 1 for r in rows_of])
    both_q = mixed(Y["correct"]) & mixed(Y["corr"])
    in_both = both_q[rq]
    res["by_eval_label"], res["by_eval_label_same_questions"], res["gain_over_best_baseline"] = {}, {}, {}
    res["n_questions_mixed"] = dict(orig=int(mixed(Y["correct"]).sum()), corr=int(mixed(Y["corr"]).sum()), both=int(both_q.sum()))
    for key in ("correct", "corr"):
        r, diff = summarize(rq, Y[key], sc, folds, n)
        res["by_eval_label"][key] = r
        r2, diff2 = summarize(rq[in_both], Y[key][in_both], {k: v[in_both] for k, v in sc.items()}, folds, n)
        res["by_eval_label_same_questions"][key] = r2
        basel = [k for k in sc if not k.startswith("probe")]
        for tag, rr, dd in (("all", r, diff), ("same_questions", r2, diff2)):
            best = max(basel, key=lambda k: rr["cols"][k]["within"])
            res["gain_over_best_baseline"][f"{key}|{tag}"] = [dd(p, best) for p in sc if p.startswith("probe")]
    # (c) grade-combination cells inside a question
    cell = np.where((Y["correct"] == 1) & (Y["corr"] == 1), 0, np.where((Y["correct"] == 1) & (Y["corr"] == 0), 1,
                    np.where((Y["correct"] == 0) & (Y["corr"] == 0), 2, 3)))
    names = {0: "orig1corr1", 1: "orig1corr0", 2: "orig0corr0"}
    res["cells"] = {}
    for a, b in ((0, 1), (1, 2), (0, 2)):
        m = (cell == a) | (cell == b)
        r, _ = summarize(rq[m], (cell[m] == a).astype(int), {k: v[m] for k, v in sc.items()}, folds, n)
        res["cells"][f"{names[a]} (positive) vs {names[b]}"] = r
    hit = col(s_recs, rq, rk, lambda s, r: bool(s["hit_max"]), bool)
    res["cell_descriptives"] = {names[c]: dict(n=int((cell == c).sum()), hit_max=float(hit[cell == c].mean()),
                                               mean_tokens=float(col(s_recs, rq[cell == c], rk[cell == c], lambda s, r: s["n_tokens"]).mean()))
                                for c in names}
    return res


# ---------------------------------------------------------------- Y1, deterministic parser (needs re-forward)
def y1det(gdir, sdir, ex, g_recs, s_recs, folds):
    n = len(g_recs)
    rs = X.load_recs(ex, "refwd_s1")
    rg = X.load_recs(ex, "refwd_greedy")
    assert [r["qid"] for r in rs] == [r["qid"] for r in s_recs] and [r["qid"] for r in rg] == [r["qid"] for r in g_recs]
    for r, d in zip(s_recs, rs):
        for s, t in zip(r["samples"], d["samples"]):
            s["det"] = t["det"]
    g_layers = np.load(X.chunks(ex, "refwd_greedy")[0])["layers"].tolist()
    Xg_d = np.concatenate([np.load(f)["feats_d"][:, g_layers.index(14)] for f in X.chunks(ex, "refwd_greedy")]).astype(np.float32)
    Xg_u = X.greedy_feats(gdir, A.POS["exact_u"], 14)
    Sg = [r["samples"][0] for r in g_recs]
    det_g = np.array([t["samples"][0]["det"] is not None for t in rg])
    s_layers = np.load(X.chunks(sdir, "s1")[0])["layers"].tolist()
    res = dict(det_valid_greedy=float(det_g.mean()),
               det_valid_s1=float(np.mean([s["det"] is not None for r in s_recs for s in r["samples"]])), sets={})
    for key in ("correct", "corr"):
        rq, rk = flat(s_recs, lambda s: s["det"] is not None and s[key] is not None)
        ys = col(s_recs, rq, rk, lambda s, r: int(s[key]), int)
        Xs_d = rows_feats(ex, "refwd_s1", "feats_d", None, rq, rk)
        assert not np.isnan(Xs_d.astype(np.float32)).any()
        u_ok = col(s_recs, rq, rk, lambda s, r: ok(s, "u"), bool)
        Xs_u = np.zeros_like(Xs_d)
        Xs_u[u_ok] = rows_feats(sdir, "s1", "feats_u", s_layers.index(14), rq[u_ok], rk[u_ok])
        yg = np.array([int(s[key]) if s[key] is not None else 0 for s in Sg])
        lab_ok = np.array([s[key] is not None for s in Sg])
        cols_all = {f"det probe {t}->S": oof(t, folds, rq, Xg_d, yg, det_g & lab_ok, Xs_d, ys, np.ones(len(rq), bool)) for t in ("G", "S")}
        r_all, _ = summarize(rq, ys, cols_all, folds, n)
        vg_u = np.array([ok(s, "u") and s[key] is not None for s in Sg])
        cols_sub = {k: v[u_ok] for k, v in cols_all.items()}
        for t in ("G", "S"):
            cols_sub[f"gold-blind probe {t}->S"] = oof(t, folds, rq[u_ok], Xg_u, yg, vg_u, Xs_u[u_ok], ys[u_ok], np.ones(int(u_ok.sum()), bool))
        r_sub, diff = summarize(rq[u_ok], ys[u_ok], cols_sub, folds, n)
        r_sub["differences"] = [diff(f"gold-blind probe {t}->S", f"det probe {t}->S", w) for t in ("G", "S") for w in ("pooled", "within")]
        r_rest, _ = summarize(rq[~u_ok], ys[~u_ok], {k: v[~u_ok] for k, v in cols_all.items()}, folds, n)
        same = col(s_recs, rq[u_ok], rk[u_ok], lambda s, r: s["det"]["last_token"] == s["span_u"][1], bool)
        res["sets"][key] = dict(all_det_valid=r_all, also_gold_blind_valid=r_sub, gold_blind_failed=r_rest,
                                same_token_share_among_both_valid=float(same.mean()))
    return res


# ---------------------------------------------------------------- Y3
def y3(gdir, sdir, ex, g_recs, s_recs):
    t_recs = X.load_recs(ex, "train")
    AX.annotate(t_recs, False)
    s2 = X.load_recs(ex, "s2")
    AX.annotate(s2, True)
    test_q = {r["question"].strip() for r in g_recs}
    St = [r["samples"][0] for r in t_recs]
    not_overlap = np.array([r["question"].strip() not in test_q for r in t_recs])
    L6 = X.LAYERS
    Ft = feats_multi(ex, "train", A.POS["exact_u"], L6)                 # (n_train, 6, H)
    Fg = feats_multi(gdir, "greedy", A.POS["exact_u"], L6)
    s_layers = np.load(X.chunks(sdir, "s1")[0])["layers"].tolist()
    Sg = [r["samples"][0] for r in g_recs]
    str_t = np.array([A.string_features(s["exact_u"], r["question"], s["n_tokens"]) for r, s in zip(t_recs, St)], float)
    n = len(g_recs)
    one_fold = np.zeros(n, int)
    res = dict(n_train=len(t_recs), n_train_overlap_removed=int((~not_overlap).sum()), s2_questions=len(s2), labels={})
    qpos = {r["qid"]: i for i, r in enumerate(g_recs)}
    for key in ("corr", "correct"):
        vt = np.array([ok(s, "u") and s[key] is not None for s in St]) & not_overlap
        yt = np.array([int(s[key]) if s[key] is not None else 0 for s in St])
        idx = np.where(vt)[0]
        cv = np.zeros(len(L6))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(idx, yt[idx]):
            for j in range(len(L6)):
                clf = X.fit(Ft[idx[a], j].astype(np.float32), yt[idx[a]], None, 1.0)
                cv[j] += A.auc(yt[idx[b]], clf.decision_function(Ft[idx[b], j].astype(np.float32))) / 5
        jbest = int(np.argmax(cv))
        probes = {j: X.fit(Ft[idx, j].astype(np.float32), yt[idx], None, 1.0) for j in {jbest, L6.index(14)}}
        smodel = A.string_model().fit(str_t[idx], yt[idx])
        out = dict(n_train_used=int(len(idx)), train_accuracy=float(yt[idx].mean()), cv_auc_by_layer=dict(zip(map(str, L6), cv.round(4).tolist())),
                   selected_layer=L6[jbest])
        # test greedy
        vg = np.array([ok(s, "u") and s[key] is not None for s in Sg])
        yg = np.array([int(s[key]) if s[key] is not None else 0 for s in Sg])
        gq = np.where(vg)[0]
        cols = {f"probe L{L6[j]}": probes[j].decision_function(Fg[gq, j].astype(np.float32)) for j in probes}
        out["test_greedy"], _ = summarize(gq, yg[gq], cols, one_fold, n)
        # S1 and S2
        for name, recs, sdir_, mode, layer_idx in (("s1", s_recs, sdir, "s1", None), ("s2", s2, ex, "s2", None)):
            rq, rk = flat(recs, lambda s: ok(s, "u") and s[key] is not None)
            ys = col(recs, rq, rk, lambda s, r: int(s[key]), int)
            cols = {}
            if name == "s1":
                for j in probes:
                    Xs = rows_feats(sdir_, mode, "feats_u", s_layers.index(L6[j]), rq, rk)
                    cols[f"probe L{L6[j]}"] = probes[j].decision_function(Xs.astype(np.float32))
                main = f"probe L{L6[jbest]}"
            else:
                Xs = rows_feats(sdir_, mode, "feats_u", None, rq, rk)       # S2 stores layer 14 only
                cols["probe L14"] = probes[L6.index(14)].decision_function(Xs.astype(np.float32))
                main = "probe L14"
            cols.update(base_cols(recs, rq, rk, "u"))
            cols["answer_string (train split)"] = smodel.decision_function(np.array(
                [A.string_features(recs[q]["samples"][k]["exact_u"], recs[q]["question"], recs[q]["samples"][k]["n_tokens"]) for q, k in zip(rq, rk)], float))
            gq_ = np.array([qpos[recs[q]["qid"]] for q in rq])               # question index in the 650
            r, diff = summarize(gq_, ys, cols, one_fold, n, n_boot=A.N_BOOT)
            best = max([k for k in cols if not k.startswith("probe")], key=lambda k: r["cols"][k]["within"])
            dd = diff(main, best)
            r["validation"] = dict(dd, reading=("reproduced on independent data" if dd["ci"][0] > 0 else "not reproduced") if key == "corr" else None)
            out[name] = r
        res["labels"][key] = out
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("greedy")
    ap.add_argument("s1")
    ap.add_argument("--extra", default=None)
    ap.add_argument("--sections", default="y1,y2")
    args = ap.parse_args()
    g_recs, s_recs = X.load_recs(args.greedy, "greedy"), X.load_recs(args.s1, "s1")
    AX.annotate(g_recs, False)
    AX.annotate(s_recs, True)
    yo = np.array([r["samples"][0]["correct"] for r in g_recs])
    folds = np.zeros(len(g_recs), int)
    for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(np.arange(len(yo)), yo)):
        folds[te] = f
    out = Path(args.s1) / "results_y.json"
    res = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for sec in args.sections.split(","):
        X.say("section", sec)
        if sec == "y1":
            res[sec] = y1(args.greedy, args.s1, g_recs, s_recs, folds)
        elif sec == "y2":
            res[sec] = y2(args.greedy, args.s1, g_recs, s_recs, folds)
        elif sec == "y1det":
            res[sec] = y1det(args.greedy, args.s1, Path(args.extra), g_recs, s_recs, folds)
        elif sec == "y3":
            res[sec] = y3(args.greedy, args.s1, Path(args.extra), g_recs, s_recs)
        out.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
