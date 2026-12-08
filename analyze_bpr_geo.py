#!/usr/bin/env python
"""ORGAD-AUDIT, BPR follow-up: geometry of sampled wrong answers, stubborn (C1|C2) vs creative (E1|E2).
Exploratory, local, CPU. Plan: BPR_PLAN.md ("추가 2"). Written after the first geometry results had been seen.

  python analyze_bpr_geo.py results/<greedy>/out results/<s1>/out

Uses the sampled vectors of the evaluated questions themselves: a description of the distribution, not a greedy-only
prediction. Writes results_bpr_geo.json into the s1 directory.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import analyze as A
import analyze_ext as AX
import analyze_x as X
import analyze_bpr as B

N_BOOT, N_PERM, SEED = 2000, 5000, A.BOOT_SEED
COV = ["n_strings", "entropy", "top_share", "mean_tokens", "n_E"]
FAMILY = ["pair_E|raw", "pair_E|strat", "pair_E|resid_all", "E_same|raw", "E_same_bal|raw", "E_same_m23|raw", "E_same|strat", "E_same|resid_all",
          "E_diff|raw", "E_diff|strat", "E_diff|resid_all", "g2m|raw", "g2m|strat", "g2m|resid_all", "g_excess|raw", "pair_E_sub8|raw", "pair_E|vec_rate>=0.8"]


def measures(D, s_recs, lab, mu):
    n = len(s_recs)
    M = {}

    def put(k, q, v):
        M.setdefault(k, np.full(n, np.nan))[q] = v
    for q in np.where(D["nvec"] > 0)[0]:
        Aq = D["rows"][q].astype(np.float32)
        S = [s_recs[q]["samples"][k] for k in D["rk"][q]]
        nv = len(Aq)
        U = B.unitv(Aq - mu)
        put("pair_all", q, B.pair_dist(U))
        put("vec_rate", q, nv / B.K)
        if nv >= 2:
            tot = Aq.sum(0)
            rest = (tot[None] - Aq) / (nv - 1) - mu
            put("loo", q, float(1 - (U * B.unitv(rest)).sum(1).mean()))
        if D["gv"][q]:
            put("g2m", q, B.cdist1(D["G"][q, B.L14] - mu, Aq.mean(0) - mu))
            if nv >= 2:
                put("g_excess", q, M["g2m"][q] - M["loo"][q])
        mE = np.array([B.behaviour(s, lab) == "E" for s in S])
        nE = int(mE.sum())
        put("n_E", q, nE)
        put("E_vec_rate", q, nE / max(D["tot"][lab]["E"][q], 1))
        if nE == 0:
            continue
        strs = [s["exact_u"].strip().lower() for s, m in zip(S, mE) if m]
        cnt = Counter(strs)
        p = np.array(list(cnt.values()), float) / nE
        put("n_strings", q, len(cnt))
        put("entropy", q, float(-(p * np.log(p)).sum()))
        put("top_share", q, float(p.max()))
        put("mean_tokens", q, float(np.mean([s["n_tokens"] for s, m in zip(S, mE) if m])))
        if nE < 2:
            continue
        UE, AE = U[mE], Aq[mE]
        strs = np.array(strs)
        Gm = 1 - UE @ UE.T
        iu = np.triu_indices(nE, 1)
        same, dv = (strs[:, None] == strs[None])[iu], Gm[iu]
        put("pair_E", q, float(dv.mean()))
        put("var_E", q, float(((AE - AE.mean(0)) ** 2).sum(1).mean()))
        put("n_same_pairs", q, int(same.sum()))
        put("n_diff_pairs", q, int((~same).sum()))
        if same.any():
            put("E_same", q, float(dv[same].mean()))
            per = {s: B.pair_dist(UE[strs == s]) for s, c in cnt.items() if c >= 2}
            put("E_same_bal", q, float(np.mean(list(per.values()))))
            m23 = [v for s, v in per.items() if cnt[s] in (2, 3)]
            if m23:
                put("E_same_m23", q, float(np.mean(m23)))
        if (~same).any():
            put("E_diff", q, float(dv[~same].mean()))
        if nE >= 8:
            put("pair_E_sub8", q, float(np.mean([B.pair_dist(UE[np.random.default_rng(d).choice(nE, 8, replace=False)]) for d in range(20)])))
    return M


# ---------------------------------------------------------------- statistics (unit = question)
def auc_strat(y, v, s):
    """Pair-count weighted AUROC over strata that contain both classes. s None: plain AUROC."""
    if s is None:
        return float(X.auc_cols(y, v[:, None])[0]), 1, len(y)
    num = den = 0.0
    k = nq = 0
    for val in np.unique(s):
        m = s == val
        n1, n0 = int(y[m].sum()), int((~y[m]).sum())
        if n1 and n0:
            num += X.auc_cols(y[m], v[m][:, None])[0] * n1 * n0
            den += n1 * n0
            k += 1
            nq += int(m.sum())
    return (float(num / den) if den else np.nan), k, nq


def test(y, v, s=None, seed=SEED):
    m = ~np.isnan(v) if s is None else ~np.isnan(v) & ~np.isnan(s)
    y, v = y[m], v[m]
    s = None if s is None else s[m]
    out = dict(n_creative=int(y.sum()), n_stubborn=int((~y).sum()))
    if y.sum() < 2 or (~y).sum() < 2:
        return out
    obs, k, nq = auc_strat(y, v, s)
    out.update(auc=obs, median_creative=float(np.median(v[y])), median_stubborn=float(np.median(v[~y])),
               sufficient=bool(y.sum() >= B.MIN_N and (~y).sum() >= B.MIN_N))
    if s is not None:
        out.update(n_strata_with_both=k, n_questions_in_those_strata=nq)
    if obs != obs:
        return out
    rng = np.random.default_rng(seed)
    n = len(y)
    bo = np.full(N_BOOT, np.nan)
    for b in range(N_BOOT):
        i = rng.integers(0, n, n)
        if y[i].any() and (~y[i]).any():
            bo[b] = auc_strat(y[i], v[i], None if s is None else s[i])[0]
    out["ci"] = A.ci(bo)
    if s is None:
        r = rankdata(v)
        n1 = int(y.sum())
        P = np.array([rng.permutation(y) for _ in range(N_PERM)])
        null = (P @ r - n1 * (n1 + 1) / 2) / (n1 * (n - n1))
    else:
        null = np.empty(N_PERM)
        groups = [np.where(s == val)[0] for val in np.unique(s)]
        for b in range(N_PERM):
            yp = y.copy()
            for g in groups:
                yp[g] = rng.permutation(y[g])
            null[b] = auc_strat(yp, v, s)[0]
    out["p"] = float((1 + (np.abs(null - 0.5) >= abs(obs - 0.5) - 1e-12).sum()) / (1 + N_PERM))
    return out


def residual(v, covs, fit):
    """OLS residual of v on covs (with intercept), fitted on the questions in `fit`; nan where anything is missing."""
    C = np.column_stack([np.ones(len(v))] + covs)
    ok = ~np.isnan(v) & ~np.isnan(C).any(1)
    beta = np.linalg.lstsq(C[ok & fit], v[ok & fit], rcond=None)[0]
    out = np.full(len(v), np.nan)
    out[ok] = v[ok] - C[ok] @ beta
    return out, int((ok & fit).sum())


def oof_lr(F, y, seed=0):
    out = np.full(len(y), np.nan)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(F, y):
        out[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(F[tr], y[tr]).decision_function(F[te])
    return out


def added(y, base, extra):
    m = ~np.isnan(base).any(1) & ~np.isnan(extra).any(1)
    yy = y[m]
    out = dict(n_creative=int(yy.sum()), n_stubborn=int((~yy).sum()))
    if yy.sum() < 5 or (~yy).sum() < 5:
        return out
    sb, sx = oof_lr(base[m], yy), oof_lr(np.column_stack([base[m], extra[m]]), yy)
    Mx = np.column_stack([sb, sx])
    au = X.auc_cols(yy, Mx)
    rng = np.random.default_rng(SEED)
    bo = np.array([X.auc_cols(yy[i], Mx[i]) for i in (rng.integers(0, len(yy), len(yy)) for _ in range(N_BOOT))])
    out.update(base=float(au[0]), base_ci=A.ci(bo[:, 0]), with_feature=float(au[1]), diff=float(au[1] - au[0]), diff_ci=A.ci(bo[:, 1] - bo[:, 0]))
    return out


def quant(v):
    v = v[~np.isnan(v)]
    return dict(n=int(len(v)), min=float(v.min()), q25=float(np.percentile(v, 25)), median=float(np.median(v)), q75=float(np.percentile(v, 75)),
                max=float(v.max())) if len(v) else dict(n=0)


def analyse(M, T, D, lab):
    t = {name: T[:, i] for i, name in enumerate(B.TYPES)}
    C, E = t["C1"] | t["C2"], t["E1"] | t["E2"]
    sel = C ^ E
    y = E[sel]
    V = {k: v[sel] for k, v in M.items()}
    allq = np.ones(len(E), bool)
    res = dict(n_creative=int(y.sum()), n_stubborn=int((~y).sum()), tests={}, extra={}, by_subtype={})
    # common support
    sup = {}
    for k in ("n_strings", "entropy"):
        a, b = V[k][y], V[k][~y]
        a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        lo, hi = max(a.min(), b.min()), min(a.max(), b.max())
        sup[k] = dict(creative=quant(a), stubborn=quant(b), overlap=[float(lo), float(hi)],
                      creative_in_overlap=int(((a >= lo) & (a <= hi)).sum()) if lo <= hi else 0,
                      stubborn_in_overlap=int(((b >= lo) & (b <= hi)).sum()) if lo <= hi else 0)
    vals = sorted(set(V["n_strings"][~np.isnan(V["n_strings"])].tolist()))
    sup["n_strings_table"] = {str(int(x)): dict(creative=int((V["n_strings"][y] == x).sum()), stubborn=int((V["n_strings"][~y] == x).sum())) for x in vals}
    res["common_support"] = sup
    covs_all = [M[k] for k in COV]
    R_all, R_ce, nfit = {}, {}, {}
    for k in ("pair_E", "E_same", "E_diff", "g2m"):
        R_all[k], nfit[k] = residual(M[k], covs_all, allq)
        R_ce[k], _ = residual(M[k], covs_all, sel)
    res["residual_fit_n_all_questions"] = nfit
    T_ = res["tests"]
    for k in ("pair_E", "E_same", "E_same_bal", "E_same_m23", "E_diff", "g2m", "g_excess", "pair_E_sub8"):
        T_[f"{k}|raw"] = test(y, V[k])
    for k in ("pair_E", "E_same", "E_diff", "g2m"):
        T_[f"{k}|strat"] = test(y, V[k], V["n_strings"])
        T_[f"{k}|resid_all"] = test(y, R_all[k][sel])
    hi = V["vec_rate"] >= 0.8
    T_["pair_E|vec_rate>=0.8"] = test(y[hi], V["pair_E"][hi])
    ps = {k: T_[k]["p"] for k in FAMILY if "p" in T_[k]}
    res["holm"] = AX.holm(ps)
    # outside the Holm family
    X_ = res["extra"]
    for k in ("pair_E", "E_same", "E_diff", "g2m"):
        X_[f"{k}|resid_CE_only"] = test(y, R_ce[k][sel])
        X_[f"{k}|resid_all+E_vec_rate"] = test(y, residual(M[k], covs_all + [M["E_vec_rate"]], allq)[0][sel])
    X_["g2m|resid_all+pair_all"] = test(y, residual(M["g2m"], covs_all + [M["pair_all"]], allq)[0][sel])
    X_["g_excess|strat"] = test(y, V["g_excess"], V["n_strings"])
    for k in ("loo", "pair_all", "var_E", "vec_rate", "E_vec_rate", "n_strings", "entropy", "top_share", "mean_tokens", "n_E"):
        X_[f"{k}|raw"] = test(y, V[k])
    # same-string pairs: counts
    res["same_string_pairs"] = {name: dict(questions_with_pairs=int((~np.isnan(V["E_same"][m])).sum()), total_pairs=int(np.nansum(V["n_same_pairs"][m])),
                                           pairs_per_question=quant(V["n_same_pairs"][m][~np.isnan(V["E_same"][m])]),
                                           questions_with_2_or_3_repeat_strings=int((~np.isnan(V["E_same_m23"][m])).sum()),
                                           diff_pairs_per_question=quant(V["n_diff_pairs"][m][~np.isnan(V["E_diff"][m])]))
                                for name, m in (("creative", y), ("stubborn", ~y))}
    for name in ("C1", "C2", "E1", "E2"):
        m = t[name] & sel
        res["by_subtype"][name] = {k: quant(M[k][m]) for k in ("pair_E", "E_same", "E_same_bal", "E_same_m23", "E_diff", "g2m", "g_excess", "loo", "n_strings", "vec_rate", "E_vec_rate", "n_E")}
    # F4: added value over greedy correctness + number of strings
    gc = D["gcorr"][lab][sel].astype(float)
    base = np.column_stack([gc, V["n_strings"]])
    feats = ["pair_E", "E_same", "E_diff", "g2m", "g_excess", "var_E"]
    res["added_value"] = {k: added(y, base, V[k][:, None]) for k in feats}
    res["added_value"]["all"] = added(y, base, np.column_stack([V[k] for k in feats]))
    res["added_value_base_greedy_correct_only"] = {k: added(y, gc[:, None], V[k][:, None]) for k in feats + ["n_strings"]}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("greedy")
    ap.add_argument("s1")
    args = ap.parse_args()
    g_recs, s_recs = X.load_recs(args.greedy, "greedy"), X.load_recs(args.s1, "s1")
    AX.annotate(g_recs, False)
    AX.annotate(s_recs, True)
    D = B.load_all(args.greedy, args.s1, g_recs, s_recs)
    mu = np.zeros(4096, np.float64)
    for q in np.where(D["nvec"] > 0)[0]:
        mu += D["rows"][q].astype(np.float64).sum(0)
    mu = (mu / D["nvec"].sum()).astype(np.float32)
    res = {}
    out = Path(args.s1) / "results_bpr_geo.json"
    for lab in B.LABELS:
        M = measures(D, s_recs, lab, mu)
        for rule in ("code", "paper"):
            ls = f"{B.LABEL_NAME[lab]}|{rule}"
            res[ls] = analyse(M, B.type_matrix(s_recs, rule, lab), D, lab)
            X.say(ls, res[ls]["n_creative"], res[ls]["n_stubborn"])
            for k in FAMILY:
                r = res[ls]["tests"][k]
                if "auc" in r and "ci" in r:
                    X.say(f"  {k:24s} {r['auc']:.3f} [{r['ci'][0]:.3f},{r['ci'][1]:.3f}] p {r['p']:.4f} holm {res[ls]['holm'][k]:.4f} n {r['n_creative']}/{r['n_stubborn']}")
                else:
                    X.say(f"  {k:24s}", r)
            out.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
