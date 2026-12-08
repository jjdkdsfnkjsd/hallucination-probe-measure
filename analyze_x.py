#!/usr/bin/env python
"""ORGAD-AUDIT, prereg amendment 3: 2x2 cross-decoding evaluation. Local, CPU, stored hidden states only.

  python analyze_x.py results/<greedy>/out results/<s1>/out [--runs main,corr,orig]

Writes results_x.json and m6_scores.npy into the s1 directory. Definitions are fixed in prereg.md (amendment 3, X1-X6).
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold

import analyze as A
import analyze_ext as AX

LAYERS = [12, 13, 14, 15, 16, 30]
CS = [1.0, 0.1, 0.01]
N_DRAWS = 10
BASE = ["mean_logprob", "min_prob", "min_logit"]


def say(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ---------------------------------------------------------------- lean loading
def load_recs(out, mode):
    recs = []
    for f in sorted(Path(out).glob(f"{mode}_*.jsonl")):
        recs += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return recs


def chunks(out, mode):
    return [f.with_suffix(".npz") for f in sorted(Path(out).glob(f"{mode}_*.jsonl"))]


def greedy_feats(out, pos, layer):
    return np.concatenate([np.load(f)["feats"][:, pos, layer] for f in chunks(out, "greedy")]).astype(np.float32)


def s1_rows(out, key, j, rq, rk):
    """Features of the flat rows (question rq, sample rk); j = index into the saved layers, None for feats_o."""
    parts, start = [], 0
    for f in chunks(out, "s1"):
        a = np.load(f)[key]
        a = a[:, :, j] if j is not None else a
        m = (rq >= start) & (rq < start + len(a))
        parts.append(a[rq[m] - start, rk[m]])
        start += len(a)
    return np.concatenate(parts)                    # float16 (R, H)


# ---------------------------------------------------------------- metrics
def auc_cols(y, M):
    """AUROC of every column of M (rows x cols) against y, average ranks for ties."""
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return np.full(M.shape[1], np.nan)
    r = rankdata(M, axis=0)
    return (r[y].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def spearman_cols(d, M):
    rd = rankdata(d)
    r = rankdata(M, axis=0)
    rd, r = rd - rd.mean(), r - r.mean(0)
    den = np.sqrt((rd ** 2).sum() * (r ** 2).sum(0))
    return np.where(den > 0, (rd[:, None] * r).sum(0) / np.where(den > 0, den, 1), np.nan)


def fit(X, y, w, C):
    return LogisticRegression(C=C, random_state=0).fit(X, y, sample_weight=w)


# ---------------------------------------------------------------- one run (extraction path x label)
def run(gdir, sdir, g_recs, s_recs, folds, path, label, layers, nested, with_m6, cache_dir):
    name = f"{path}_{label}"
    n, K = len(g_recs), len(s_recs[0]["samples"])
    lab = lambda s: s[label]
    Sg = [r["samples"][0] for r in g_recs]
    g_tok = [A.span_scores(s, path) for s in Sg]
    vg = np.array([s[f"span_{path}"] is not None and t is not None and lab(s) is not None for s, t in zip(Sg, g_tok)])
    yg = np.array([int(lab(s)) if lab(s) is not None else 0 for s in Sg])
    # flat S1 rows
    rq, rk, ys, tok_s, str_s = [], [], [], [], []
    for q, r in enumerate(s_recs):
        for k, s in enumerate(r["samples"]):
            t = A.span_scores(s, path) if s[f"span_{path}"] is not None else None
            if t is None or lab(s) is None:
                continue
            rq.append(q); rk.append(k); ys.append(int(lab(s)))
            tok_s.append([t[b] for b in BASE])
            str_s.append(A.string_features(s[f"exact_{path}"], r["question"], s["n_tokens"]))
    rq, rk, ys = np.array(rq), np.array(rk), np.array(ys)
    tok_s, str_s = np.array(tok_s), np.array(str_s, float)
    R = len(rq)
    cnt = np.bincount(rq, minlength=n)
    ws = 1.0 / cnt[rq]
    rows_of = [np.where(rq == q)[0] for q in range(n)]
    str_g = np.array([A.string_features(s[f"exact_{path}"], r["question"], s["n_tokens"]) for r, s in zip(g_recs, Sg)], float)
    tok_g = np.array([[t[b] for b in BASE] if t is not None else [np.nan] * 3 for t in g_tok])
    # matched-size draws: one valid sampled answer per question
    picks = np.full((N_DRAWS, n), -1)
    for r_ in range(N_DRAWS):
        rng = np.random.default_rng(3000 + r_)
        for q in range(n):
            if cnt[q]:
                picks[r_, q] = rng.choice(rows_of[q])
    conds = ["G", "S"] + [f"S1x#{r_}" for r_ in range(N_DRAWS)]
    say(f"[{name}] greedy valid {int(vg.sum())}/{n}, S1 valid rows {R}/{n * K}, questions with valid S1 rows {int((cnt > 0).sum())}")

    def train_rows(cond, qs):
        """-> (decoding, row index, weights) for training questions qs."""
        if cond == "G":
            i = qs[vg[qs]]
            return "g", i, None
        if cond in ("S", "M6"):
            i = np.where(np.isin(rq, qs))[0]
            return "s", i, (ws[i] if cond == "S" else None)
        r_ = int(cond.split("#")[1])
        qq = qs[vg[qs] & (picks[r_, qs] >= 0)]
        return "s", picks[r_, qq], None

    mode_names = [f"L{L}" for L in layers]
    sc_g = {(c, m): np.full(n, np.nan) for c in conds for m in mode_names}        # test greedy scores
    sc_s = {(c, m): np.full(R, np.nan) for c in conds for m in mode_names}        # test sampling scores
    inner = {c: np.zeros((5, len(layers), len(CS))) for c in conds}
    m6 = np.full(R, np.nan)
    sizes = {c: [] for c in conds}
    s_layers = np.load(chunks(sdir, "s1")[0])["layers"].tolist()
    cache = cache_dir / f"x_pass1_{name}_L{'-'.join(map(str, layers))}.pkl"

    def layer_data(L):
        Xg = greedy_feats(gdir, A.POS[f"exact_{path}"], L)
        Xs = s1_rows(sdir, f"feats_{path}", s_layers.index(L) if path == "u" else None, rq, rk)
        return Xg, Xs

    def get(dec, Xg, Xs, i):
        return (Xg[i] if dec == "g" else Xs[i].astype(np.float32))

    def labels(dec, i):
        return yg[i] if dec == "g" else ys[i]

    if cache.exists():
        sc_g, sc_s, inner, m6, sizes = pickle.loads(cache.read_bytes())
        say(f"[{name}] pass 1 loaded from cache")
    else:
        for li, L in enumerate(layers):
            Xg, Xs = layer_data(L)
            t0 = time.time()
            for f in range(5):
                trq, teq = np.where(folds != f)[0], np.where(folds == f)[0]
                te_g = teq[vg[teq]]
                te_s = np.where(np.isin(rq, teq))[0]
                Xte_g, Xte_s = Xg[te_g], Xs[te_s].astype(np.float32)
                splits = list(GroupKFold(3).split(trq, groups=trq)) if nested else []
                for c in conds + (["M6"] if with_m6 and L == 14 else []):
                    dec, i, w = train_rows(c, trq)
                    clf = fit(get(dec, Xg, Xs, i), labels(dec, i), w, 1.0)
                    if c == "M6":
                        m6[te_s] = clf.decision_function(Xte_s)
                        continue
                    if li == 0:
                        sizes[c].append((int(len(np.unique(rq[i])) if dec == "s" else len(i)), int(len(i))))
                    sc_g[(c, f"L{L}")][te_g] = clf.decision_function(Xte_g)
                    sc_s[(c, f"L{L}")][te_s] = clf.decision_function(Xte_s)
                    for a, b in splits:
                        _, ia, wa = train_rows(c, trq[a])
                        _, ib, wb = train_rows(c, trq[b])
                        Xa, Xb = get(dec, Xg, Xs, ia), get(dec, Xg, Xs, ib)
                        for ci, C in enumerate(CS):
                            s = fit(Xa, labels(dec, ia), wa, C).decision_function(Xb)
                            inner[c][f, li, ci] += A.roc_auc_score(labels(dec, ib), s, sample_weight=wb) / len(splits)
                say(f"[{name}] layer {L} fold {f} done ({time.time() - t0:.0f} s)")
            del Xg, Xs
        cache.write_bytes(pickle.dumps((sc_g, sc_s, inner, m6, sizes)))

    selected = {}
    if nested:
        need = {}
        for c in conds:
            selected[c] = []
            sc_g[(c, "nested")], sc_s[(c, "nested")] = np.full(n, np.nan), np.full(R, np.nan)
            for f in range(5):
                li, ci = np.unravel_index(np.argmax(inner[c][f]), inner[c][f].shape)      # first maximum = listed order
                selected[c].append(dict(layer=layers[li], C=CS[ci], inner_auc=float(inner[c][f, li, ci])))
                teq = np.where(folds == f)[0]
                te_g, te_s = teq[vg[teq]], np.where(np.isin(rq, teq))[0]
                if ci == 0:
                    sc_g[(c, "nested")][te_g] = sc_g[(c, f"L{layers[li]}")][te_g]
                    sc_s[(c, "nested")][te_s] = sc_s[(c, f"L{layers[li]}")][te_s]
                else:
                    need.setdefault(layers[li], []).append((c, f, CS[ci]))
        for L, jobs in need.items():
            Xg, Xs = layer_data(L)
            for c, f, C in jobs:
                trq, teq = np.where(folds != f)[0], np.where(folds == f)[0]
                te_g, te_s = teq[vg[teq]], np.where(np.isin(rq, teq))[0]
                dec, i, w = train_rows(c, trq)
                clf = fit(get(dec, Xg, Xs, i), labels(dec, i), w, C)
                sc_g[(c, "nested")][te_g] = clf.decision_function(Xg[te_g])
                sc_s[(c, "nested")][te_s] = clf.decision_function(Xs[te_s].astype(np.float32))
            say(f"[{name}] refit at layer {L}: {len(jobs)} models")
            del Xg, Xs
    modes = (["nested"] if nested else []) + mode_names

    # answer-string baseline: same training answers and weights as the probe of that condition
    for c in ["G", "S", "S1x#0"]:
        sg, ss = np.full(n, np.nan), np.full(R, np.nan)
        for f in range(5):
            trq, teq = np.where(folds != f)[0], np.where(folds == f)[0]
            te_g, te_s = teq[vg[teq]], np.where(np.isin(rq, teq))[0]
            dec, i, w = train_rows(c, trq)
            mdl = A.string_model().fit(str_g[i] if dec == "g" else str_s[i], labels(dec, i), logisticregression__sample_weight=w)
            sg[te_g], ss[te_s] = mdl.decision_function(str_g[te_g]), mdl.decision_function(str_s[te_s])
        sc_g[(c, "string")], sc_s[(c, "string")] = sg, ss

    # ---------------- evaluation
    boot_conds = ["G", "S", "S1x#0"]
    cols = [(c, m) for c in boot_conds for m in modes + ["string"]] + [("base", b) for b in BASE]
    cols_pt = [(c, m) for c in conds[3:] for m in modes]                    # other matched-size draws: point estimates only
    allc = cols + cols_pt
    MS = np.column_stack([sc_s[k] if k[0] != "base" else tok_s[:, BASE.index(k[1])] for k in allc])
    MG = np.column_stack([sc_g[k] if k[0] != "base" else tok_g[:, BASE.index(k[1])] for k in allc])
    assert not np.isnan(MS).any() and not np.isnan(MG[vg]).any()
    nb = len(cols)                                                           # bootstrapped columns come first
    fold_r = folds[rq]
    # leave-one-out question mean of the score (question-level component)
    tot = np.zeros((n, MS.shape[1]))
    np.add.at(tot, rq, MS)
    loo_ok = cnt[rq] > 1
    LOO = (tot[rq] - MS) / np.maximum(cnt[rq] - 1, 1)[:, None]
    qmean = tot / np.maximum(cnt, 1)[:, None]
    d = np.array([ys[rows_of[q]].mean() if cnt[q] else np.nan for q in range(n)])
    has = cnt > 0
    both = has & (d > 0) & (d < 1)
    W = np.full((n, MS.shape[1]), np.nan)                                    # within-question AUROC per question
    for q in np.where(both)[0]:
        W[q] = auc_cols(ys[rows_of[q]], MS[rows_of[q]])

    def stats(qs_by_fold, ncol):
        """All metrics for one (re)sample: list of 5 question-index arrays."""
        o = {k: np.zeros(ncol) for k in ("ts_pooled", "ts_loo", "ts_between", "ts_spearman", "tg_pooled")}
        for qs in qs_by_fold:
            ii = np.concatenate([rows_of[q] for q in qs])
            o["ts_pooled"] += auc_cols(ys[ii], MS[ii, :ncol]) / 5
            jj = ii[loo_ok[ii]]
            o["ts_loo"] += auc_cols(ys[jj], LOO[jj, :ncol]) / 5
            qh = qs[has[qs]]
            o["ts_between"] += auc_cols(d[qh] >= 0.5, qmean[qh, :ncol]) / 5
            o["ts_spearman"] += spearman_cols(d[qh], qmean[qh, :ncol]) / 5
            qg = qs[vg[qs]]
            o["tg_pooled"] += auc_cols(yg[qg], MG[qg, :ncol]) / 5
        allq = np.concatenate(qs_by_fold)
        o["ts_within"] = np.nanmean(W[allq[both[allq]], :ncol], 0)
        return o

    fq = [np.where(folds == f)[0] for f in range(5)]
    point = stats(fq, MS.shape[1])
    rng = np.random.default_rng(A.BOOT_SEED)
    boots = {k: np.zeros((A.N_BOOT, nb)) for k in point}
    for b in range(A.N_BOOT):
        o = stats([rng.choice(q, len(q)) for q in fq], nb)
        for k in o:
            boots[k][b] = o[k]
        if b % 500 == 499:
            say(f"[{name}] bootstrap {b + 1}/{A.N_BOOT}")
    idx = {k: i for i, k in enumerate(allc)}
    key = lambda k: f"{k[0]}|{k[1]}"
    res = dict(path=path, label=label, layers=layers, nested=nested, n_questions=n,
               greedy_valid=int(vg.sum()), greedy_accuracy_valid=float(yg[vg].mean()),
               s1_valid_answers=R, s1_answers=n * K, s1_accuracy_valid=float(ys.mean()),
               within=dict(used=int(both.sum()), excluded_all_correct=int((has & (d == 1)).sum()),
                           excluded_all_wrong=int((has & (d == 0)).sum()), excluded_no_valid_answer=int((~has).sum())),
               between_positive_share=float((d[has] >= 0.5).mean()),
               train_sizes={c: dict(questions=float(np.mean([s[0] for s in sizes[c]])), answers=float(np.mean([s[1] for s in sizes[c]])))
                            for c in boot_conds if sizes.get(c)},
               selected=selected, inner_auc={c: inner[c].round(4).tolist() for c in boot_conds} if nested else {},
               cells={})
    for k in cols:
        i = idx[k]
        res["cells"][key(k)] = {m: dict(value=float(point[m][i]), ci=A.ci(boots[m][:, i])) for m in point}
    # matched-size control over the draws
    res["matched_draws"] = {m_: {met: dict(mean=float(np.mean(v)), min=float(np.min(v)), max=float(np.max(v)))
                                 for met in point
                                 for v in [[point[met][idx[(c, m_)]] for c in conds[2:]]]} for m_ in modes}
    # pooled across folds (secondary, fixed layers only)
    res["pooled_across_folds"] = {key(k): dict(ts=A.auc(ys, MS[:, idx[k]]), tg=A.auc(yg[vg], MG[vg, idx[k]]))
                                  for k in cols if k[1].startswith("L")}

    def diff(a, b, met):
        dd = boots[met][:, idx[a]] - boots[met][:, idx[b]]
        return dict(diff=float(point[met][idx[a]] - point[met][idx[b]]), ci=A.ci(dd), p=AX.pval(dd))

    def best_base(c, m):
        cand = [("base", b) for b in BASE] + [(c, "string")]
        return max(cand, key=lambda k: point["ts_within"][idx[k]])

    res["differences"] = {}
    for m in modes:
        dd = {}
        for met in ("ts_pooled", "ts_within"):
            dd[f"{met}: S->S - G->S"] = diff(("S", m), ("G", m), met)
            dd[f"{met}: S1x->S - G->S"] = diff(("S1x#0", m), ("G", m), met)
            dd[f"{met}: S->S - S1x->S"] = diff(("S", m), ("S1x#0", m), met)
        dd["tg_pooled: S->G - G->G"] = diff(("S", m), ("G", m), "tg_pooled")
        dd["tg_pooled: S1x->G - G->G"] = diff(("S1x#0", m), ("G", m), "tg_pooled")
        dd["tg_pooled: S->G - S1x->G"] = diff(("S", m), ("S1x#0", m), "tg_pooled")
        for c in ("G", "S"):
            bb = best_base(c, m)
            dd[f"ts_within: {c}->S probe - best baseline"] = dict(diff(( c, m), bb, "ts_within"), baseline=key(bb))
        if m == "nested":
            adj = AX.holm({k: v["p"] for k, v in dd.items()})
            for k in dd:
                dd[k]["p_holm"] = adj[k]
        for k, v in dd.items():
            lo, hi = v["ci"]
            holm_ok = v.get("p_holm", 1.0) < 0.05 if m == "nested" else None
            v["reading"] = ("distinguished" if (lo > 0 or hi < 0) and holm_ok else
                            "practically equal" if lo > -A.MARGIN and hi < A.MARGIN else "not distinguished") if m == "nested" else None
        res["differences"][m] = dd

    # permutation inside questions
    res["permutation"] = {}
    qs_both = np.where(both)[0]
    prng = np.random.default_rng(A.BOOT_SEED + 1)
    perm_cols = [(c, m) for c in boot_conds for m in (["nested"] if nested else []) + (["L14"] if "L14" in modes else mode_names[:1])]
    P = MS[:, [idx[k] for k in perm_cols]]
    null = np.zeros((A.N_PERM, len(perm_cols)))
    for t in range(A.N_PERM):
        acc = np.zeros(len(perm_cols))
        for q in qs_both:
            r_ = rows_of[q]
            acc += auc_cols(prng.permutation(ys[r_]), P[r_])
        null[t] = acc / len(qs_both)
    for j, k in enumerate(perm_cols):
        obs = point["ts_within"][idx[k]]
        pv = float((1 + (null[:, j] >= obs).sum()) / (1 + A.N_PERM))
        cell = res["cells"][key(k)]["ts_within"]
        res["permutation"][key(k)] = dict(observed=float(obs), null_mean=float(null[:, j].mean()),
                                          null_q975=float(np.percentile(null[:, j], 97.5)), p_value=pv,
                                          reading="separates within a question" if cell["ci"][0] > 0.5 and pv < 0.05 else "not shown")
    if with_m6:
        S6 = np.full((n, K), np.nan)
        S6[rq, rk] = m6
        np.save(Path(sdir) / "m6_scores.npy", S6)
        w6 = np.array([A.within_auc(m6[rows_of[q]], ys[rows_of[q]]) for q in qs_both])
        rng6 = np.random.default_rng(A.BOOT_SEED)
        pb = [A.auc(ys[ii], m6[ii]) for ii in (np.concatenate([rows_of[q] for q in rng6.choice(np.where(has)[0], int(has.sum()))])
                                                for _ in range(1000))]
        res["e5_m6_standalone"] = dict(n_answers=R, pooled_auc=A.auc(ys, m6), pooled_ci=A.ci(pb), within_auc=float(w6.mean()),
                                       within_ci=A.ci([w6[b].mean() for b in rng6.integers(0, len(w6), (A.N_BOOT, len(w6)))]),
                                       n_questions_within=int(len(w6)))
    return res


def show(res):
    print(f"\n=== path {res['path']}, label {res['label']} ===")
    print("within:", res["within"], " train sizes:", res["train_sizes"])
    if res["selected"]:
        for c in ("G", "S", "S1x#0"):
            print(f"  selected {c}:", [(s["layer"], s["C"]) for s in res["selected"][c]])
    f = lambda v: f"{v['value']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}]"
    for k, c in res["cells"].items():
        print(f"  {k:<20} TG {f(c['tg_pooled'])} | TS pooled {f(c['ts_pooled'])} within {f(c['ts_within'])} "
              f"between {f(c['ts_between'])} loo-mean {f(c['ts_loo'])} rho {c['ts_spearman']['value']:.3f}")
    for m, dd in res["differences"].items():
        if m in ("nested", "L14", "L30"):
            for k, v in dd.items():
                print(f"  [{m}] {k:<44} {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] p {v['p']:.4f}"
                      + (f" holm {v['p_holm']:.4f} {v['reading']}" if "p_holm" in v else "") + (f" ({v['baseline']})" if "baseline" in v else ""))
    for k, v in res["permutation"].items():
        print(f"  perm {k:<16} obs {v['observed']:.3f} null97.5 {v['null_q975']:.3f} p {v['p_value']:.4f} {v['reading']}")
    if "e5_m6_standalone" in res:
        print("  M6:", res["e5_m6_standalone"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("greedy")
    ap.add_argument("s1")
    ap.add_argument("--runs", default="main,corr,orig")
    args = ap.parse_args()
    g_recs, s_recs = load_recs(args.greedy, "greedy"), load_recs(args.s1, "s1")
    assert [r["qid"] for r in g_recs] == [r["qid"] for r in s_recs]
    AX.annotate(g_recs, False)
    AX.annotate(s_recs, True)
    yo = np.array([r["samples"][0]["correct"] for r in g_recs])
    folds = np.zeros(len(g_recs), int)
    for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(np.arange(len(yo)), yo)):
        folds[te] = f
    out = Path(args.s1) / "results_x.json"
    res = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    cache_dir = Path(args.s1).parent
    spec = dict(main=("u", "correct", LAYERS, True, True), corr=("u", "corr", [14], False, False), orig=("o", "correct", [30], False, False),
                corr_nested=("u", "corr", LAYERS, True, False))          # amendment 4, Y2: exploratory
    for r in args.runs.split(","):
        path, label, layers, nested, m6 = spec[r]
        res[r] = run(args.greedy, args.s1, g_recs, s_recs, folds, path, label, layers, nested, m6, cache_dir)
        out.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
        show(res[r])
    print("wrote", out)


if __name__ == "__main__":
    main()
