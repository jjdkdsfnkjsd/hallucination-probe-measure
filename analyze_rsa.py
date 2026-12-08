#!/usr/bin/env python
"""ORGAD-AUDIT, RSA add-on of BPR. Exploratory, local, CPU. Plan: BPR_PLAN.md ("추가: RSA 보조 분석 계획").

  python analyze_rsa.py results/<greedy>/out results/<s1>/out

Writes results_rsa.json into the s1 directory. The unit is the question: permutation and bootstrap resample questions,
never the entries of a distance matrix.
"""
import argparse
import difflib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

import analyze as A
import analyze_ext as AX
import analyze_x as X
import analyze_bpr as B

N_PERM, SEED = 1000, A.BOOT_SEED
FEATURES = ["p_correct", "p_wrong", "p_refuse", "p_largest_wrong_cluster", "n_wrong_clusters", "n_distinct_answers",
            "entropy", "abs_correct_minus_largest", "p_unclustered"]
BEYOND = FEATURES[2:]


# ---------------------------------------------------------------- behaviour features
def behaviour_features(s_recs, lab):
    rows, chk = [], 0
    for r in s_recs:
        S = r["samples"]
        tmp = [dict(correct=int(s[lab] == 1), exact_u=s["exact_u"], valid_u=int(bool(s["valid_u"]) and s[lab] is not None)) for s in S]
        correct = sum(t["correct"] for t in tmp)
        wrong_valid = [t["exact_u"] for t in tmp if not t["correct"] and t["valid_u"]]
        ctr = A.clusters(wrong_valid)                              # the statistic the type definition uses
        n_wrong, largest = len(ctr), (max(ctr.values()) if ctr else 0)
        beh = [B.behaviour(s, lab) for s in S]
        refuse = beh.count("F")
        chk = max(chk, abs(refuse - ctr.get("NO ANSWER", 0)))
        unclustered = B.K - correct - len(wrong_valid)
        cats = np.array([correct] + list(ctr.values()) + [unclustered], float)
        p = cats[cats > 0] / cats.sum()
        rows.append([correct / B.K, beh.count("E") / B.K, refuse / B.K, largest / B.K, n_wrong, n_wrong + (correct > 0),
                     float(-(p * np.log(p)).sum()), abs(correct - largest) / B.K, unclustered / B.K])
    return np.array(rows, float), chk


# ---------------------------------------------------------------- distance matrices
def rdm_cos(M, center=True):
    M = M - M.mean(0) if center else M
    U = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    return 1 - U @ U.T


def rdm_euc(M):
    M = np.asarray(M, np.float64)
    sq = (M ** 2).sum(1)
    return np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * M @ M.T, 0))


def rdm_abs(v):
    v = np.asarray(v, float)
    return np.abs(v[:, None] - v[None])


def rdm_z(F):
    F = F[:, F.std(0) > 0]
    return rdm_euc((F - F.mean(0)) / F.std(0))


def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (np.sqrt((a @ a) * (b @ b)) + 1e-300))


def resid(v, Q):
    return v - Q @ (Q.T @ v) if Q is not None else v


def basis(cols):
    if not cols:
        return None
    return np.linalg.qr(np.column_stack([np.ones(len(cols[0]))] + cols))[0]


def stat(a, b, cs):
    """(Partial) Spearman of two upper-triangle vectors given confound vectors cs."""
    ra, rb = rankdata(a), rankdata(b)
    Q = basis([rankdata(c) for c in cs])
    return pearson(resid(ra, Q), resid(rb, Q))


def rsa(Da, Db, Cs=(), n_boot=1000, n_perm=N_PERM, seed=SEED):
    """Da: matrix whose question order is permuted. Returns rho, question-permutation p (one-sided), question bootstrap CI."""
    n = len(Da)
    iu = np.triu_indices(n, 1)
    a, b, cs = Da[iu], Db[iu], [C[iu] for C in Cs]
    ra, rb = rankdata(a), rankdata(b)
    Q = basis([rankdata(c) for c in cs])
    eb = resid(rb, Q)
    obs = pearson(resid(ra, Q), eb)
    out = dict(rho=obs, n_questions=int(n))
    rng = np.random.default_rng(seed)
    if n_perm:
        Ra = np.zeros((n, n))
        Ra[iu] = ra
        Ra = Ra + Ra.T
        null = np.empty(n_perm)
        for i in range(n_perm):
            p = rng.permutation(n)
            null[i] = pearson(resid(Ra[np.ix_(p, p)][iu], Q), eb)
        out.update(perm_p=float((1 + (null >= obs).sum()) / (1 + n_perm)), null_q975=float(np.percentile(null, 97.5)))
    if n_boot:
        bo = np.empty(n_boot)
        for i in range(n_boot):
            idx = np.sort(rng.integers(0, n, n))
            I, J = np.triu_indices(n, 1)
            keep = idx[I] != idx[J]
            ii, jj = idx[I[keep]], idx[J[keep]]
            bo[i] = stat(Da[ii, jj], Db[ii, jj], [C[ii, jj] for C in Cs])
        out["ci"] = A.ci(bo)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("greedy")
    ap.add_argument("s1")
    args = ap.parse_args()
    g_recs, s_recs = X.load_recs(args.greedy, "greedy"), X.load_recs(args.s1, "s1")
    AX.annotate(g_recs, False)
    AX.annotate(s_recs, True)
    D = B.load_all(args.greedy, args.s1, g_recs, s_recs)
    out = Path(args.s1) / "results_rsa.json"
    res = dict(features=FEATURES, r1={}, r1_raw_cosine={}, r1_beyond_accuracy={}, r2={}, r3={}, r3_spaces={}, sensitivity={}, checks={})

    def save():
        out.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    gv, sv = D["gv"], D["nvec"] > 0
    Sg = [r["samples"][0] for r in g_recs]
    feats = {}
    for lab in B.LABELS:
        feats[lab], chk = behaviour_features(s_recs, lab)
        res["checks"][f"max_abs_diff_refusal_count_vs_definition_no_ans|{B.LABEL_NAME[lab]}"] = int(chk)
        res["sensitivity"][f"feature_means|{B.LABEL_NAME[lab]}"] = {
            k: dict(greedy_vector=float(feats[lab][gv, i].mean()), no_greedy_vector=float(feats[lab][~gv, i].mean())) for i, k in enumerate(FEATURES)}
    res["checks"]["n_greedy_vector"] = int(gv.sum())
    res["checks"]["n_without_greedy_vector"] = int((~gv).sum())

    # ---------------- R1: behaviour features vs greedy vectors, every stored layer
    q1 = np.where(gv)[0]
    for lab in B.LABELS:
        L = B.LABEL_NAME[lab]
        Db = rdm_z(feats[lab][q1])
        for li, layer in enumerate(B.LAYERS):
            Dh = rdm_cos(D["G"][q1, li])
            res["r1"][f"{L}|L{layer}"] = rsa(Db, Dh, n_boot=1000 if layer == 14 else 300)
            res["r1_raw_cosine"][f"{L}|L{layer}"] = rsa(Db, rdm_cos(D["G"][q1, li], False), n_boot=0)
            X.say("R1", L, layer, res["r1"][f"{L}|L{layer}"])
        res["r1_beyond_accuracy"][L] = rsa(rdm_z(feats[lab][q1][:, 2:]), rdm_cos(D["G"][q1, B.L14]))
        save()
    ps = {k: v["perm_p"] for k, v in res["r1"].items()}
    res["r1_holm"] = AX.holm(ps)

    # ---------------- confound matrices on the R1 set
    def confounds(q, lab):
        tok = D["tok"][q]
        strs = [str(Sg[i]["exact_u"]).strip().lower() for i in q]
        n = len(q)
        Ds = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                Ds[i, j] = Ds[j, i] = 1 - difflib.SequenceMatcher(None, strs[i], strs[j], autojunk=False).ratio()
        return dict(difficulty=[rdm_abs(D["ncorrect"][lab][q] / B.K)],
                    greedy_correct=[(D["gcorr"][lab][q][:, None] != D["gcorr"][lab][q][None]).astype(float)],
                    probability=[rdm_abs(tok[:, i]) for i in range(3)],
                    length=[rdm_abs([len(g_recs[i]["question"]) for i in q]), rdm_abs([Sg[i]["n_tokens"] for i in q])],
                    answer_string=[Ds],
                    vector_rate=[rdm_abs(D["nvec"][q] / B.K)])
    CONDS = ["difficulty", "greedy_correct", "probability", "length", "answer_string", "all"]

    def cond_list(C, name):
        if name == "all":
            return [m for k in CONDS[:-1] for m in C[k]]
        if name == "all+vector_rate":
            return [m for k in CONDS[:-1] + ["vector_rate"] for m in C[k]]
        return C[name]

    # ---------------- R3 on R1 (layer 14)
    conf1 = {}
    for lab in B.LABELS:
        L = B.LABEL_NAME[lab]
        conf1[lab] = C = confounds(q1, lab)
        Db, Dh = rdm_z(feats[lab][q1]), rdm_cos(D["G"][q1, B.L14])
        res["r3"][L] = {"none": res["r1"][f"{L}|L14"]}
        for name in CONDS:
            res["r3"][L][name] = rsa(Db, Dh, cond_list(C, name))
            X.say("R3", L, name, res["r3"][L][name])
            save()
        res["r3"][L]["holm"] = AX.holm({k: res["r3"][L][k]["perm_p"] for k in CONDS})
        res["sensitivity"][f"r1_L14_control_all+vector_rate|{L}"] = rsa(Db, Dh, cond_list(C, "all+vector_rate"))
        m = D["nvec"][q1] >= 15
        res["sensitivity"][f"r1_L14_at_least_15_s1_vectors|{L}"] = rsa(rdm_z(feats[lab][q1[m]]), rdm_cos(D["G"][q1[m], B.L14]))
        save()

    # ---------------- R2: spaces at layer 14
    for lab in B.LABELS:
        L = B.LABEL_NAME[lab]
        cD, cE = D["cnt"][lab]["D"], D["cnt"][lab]["E"]
        sets = dict(Q_all=np.where(gv & sv)[0], Q_both=np.where(gv & (cD > 0) & (cE > 0))[0])
        for sname, q in sets.items():
            nv = D["nvec"][q][:, None]
            S = np.concatenate([cD[q][:, None] / nv * D["mean"][lab]["D"][q], cE[q][:, None] / nv * D["mean"][lab]["E"][q]], 1)
            spaces = dict(G=rdm_cos(D["G"][q, B.L14]), V=rdm_cos(D["V"][q, B.L14]), S=rdm_euc(S))
            if sname == "Q_both":
                spaces["mD"], spaces["mE"] = rdm_cos(D["mean"][lab]["D"][q]), rdm_cos(D["mean"][lab]["E"][q])
            Db = rdm_z(feats[lab][q])
            C = confounds(q, lab)
            entry = dict(n_questions=int(len(q)), pairs={}, vs_behaviour={}, vs_behaviour_control_all={})
            names = list(spaces)
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    entry["pairs"][f"{a}~{b}"] = rsa(spaces[a], spaces[b])
                entry["vs_behaviour"][a] = rsa(Db, spaces[a])
                entry["vs_behaviour_control_all"][a] = rsa(Db, spaces[a], cond_list(C, "all"), n_boot=0)
                X.say("R2", L, sname, a, entry["vs_behaviour"][a], entry["vs_behaviour_control_all"][a])
            res["r2"][f"{L}|{sname}"] = entry
            save()
    save()
    print("wrote", out)


if __name__ == "__main__":
    main()
