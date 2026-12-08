#!/usr/bin/env python
"""ORGAD-AUDIT, prereg amendment 5 items 4-6. Exploratory, local, CPU.

  python analyze_u.py results/<greedy>/out results/<s1>/out results/<extra>/out [--sections probe,types,refusal,select]

Unified representations (one rule for every answer): rep 0 last generated token, 1 last token of the first line,
2 mean over the first line; layers 14 and 30. Writes results_u.json into the extra directory.

  probe    correctness probe, train greedy / sampled x test greedy / sampled, on all answers and on the answers that were
           valid under the earlier gold-blind extraction (and on the ones that were not)
  types    type prototypes and LR type probe from the unified greedy representation (same code as BPR section 3)
  refusal  refusal (F) answers, type A, and whether the earlier extraction failure can be read from the representation
  select   answer-selection benchmark over the 30 sampled answers
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

import analyze as A
import analyze_ext as AX
import analyze_x as X
import analyze_y as Y
import analyze_bpr as B

REPS = ["last_token", "line_end", "line_mean"]
RLAYERS = [14, 30]
H = 4096
TRAIN_PER_Q = 10          # sampled-answer training uses at most this many answers per question (fixed draw), question-weighted


def load_reps(ex, rep, layer, n):
    j = None
    G, S = [], []
    for f in X.chunks(ex, "refwd_greedy"):
        z = np.load(f)
        j = z["rep_layers"].tolist().index(layer)
        G.append(z["feats_rep"][:, rep, j])
    for f in X.chunks(ex, "refwd_s1"):
        S.append(np.load(f)["feats_rep"][:, :, rep, j])
    return np.concatenate(G)[:n].astype(np.float32), np.concatenate(S)[:n]          # (n, H) f32, (n, 30, H) f16


def whole_tok(s):
    lp, lg = np.array(s["lp_gen"]), np.array(s["logit_gen"])
    return [float(lp.mean()), float(np.exp(lp.min())), float(lg.min())] if len(lp) else [np.nan] * 3


def fit_scores(Xtr, ytr, w, Xte):
    clf = X.fit(Xtr.astype(np.float32), ytr, w, 1.0)
    out = np.empty(len(Xte))
    for i in range(0, len(Xte), 4000):
        out[i:i + 4000] = clf.decision_function(Xte[i:i + 4000].astype(np.float32))
    return out


def boot_auc_q(y, s, n_boot=1000):
    rng = np.random.default_rng(A.BOOT_SEED)
    v = [A.auc(y[i], s[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))]
    return A.ci(v)


# ---------------------------------------------------------------- correctness probe
def probe(ex, g_recs, s_recs, folds, n):
    res = {}
    Sg = [r["samples"][0] for r in g_recs]
    old_valid = np.array([[B.has_vec(s) for s in r["samples"]] for r in s_recs])
    old_valid_g = np.array([B.has_vec(s) for s in Sg])
    rng = np.random.default_rng(4242)
    draw = np.array([rng.permutation(30) < TRAIN_PER_Q for _ in range(n)])            # fixed training subsample
    for layer in RLAYERS:
        for ri, rep in enumerate(REPS):
            Gr, Sr = load_reps(ex, ri, layer, n)
            g_ok = ~np.isnan(Gr[:, 0])
            s_ok = ~np.isnan(Sr[:, :, 0].astype(np.float32))
            for lab in B.LABELS:
                key = f"{rep}|L{layer}|{B.LABEL_NAME[lab]}"
                yg = np.array([s[lab] == 1 for s in Sg]).astype(int)
                vg = g_ok & np.array([s[lab] is not None for s in Sg])
                keep = lambda s, _lab=lab: s[_lab] is not None
                rq, rk = Y.flat(s_recs, keep)
                m = s_ok[rq, rk]
                rq, rk = rq[m], rk[m]
                ys = Y.col(s_recs, rq, rk, lambda s, r: int(s[lab]), int)
                Xs = Sr[rq, rk]
                tr_mask = draw[rq, rk]
                sG = Y.oof("G", folds, rq, Gr, yg, vg, Xs, ys, None)
                sS = Y.oof("S", folds, rq, Gr, yg, vg, Xs, ys, tr_mask)
                base = np.array([whole_tok(s_recs[q]["samples"][k])[0] for q, k in zip(rq, rk)])
                gG, gS = np.full(n, np.nan), np.full(n, np.nan)
                for f in sorted(set(folds.tolist())):
                    te = np.where((folds == f) & vg)[0]
                    tr = np.where((folds != f) & vg)[0]
                    gG[te] = fit_scores(Gr[tr], yg[tr], None, Gr[te])
                    i = np.where((folds[rq] != f) & tr_mask)[0]
                    w = 1.0 / np.bincount(rq[i], minlength=n)[rq[i]]
                    gS[te] = fit_scores(Xs[i], ys[i], w, Gr[te])
                entry = dict(n_greedy=int(vg.sum()), n_s1_rows=int(len(rq)), test_greedy={}, test_s1={})
                for sname, gm in (("all", vg), ("old_valid", vg & old_valid_g), ("old_invalid", vg & ~old_valid_g)):
                    if gm.sum() > 20 and yg[gm].min() != yg[gm].max():
                        entry["test_greedy"][sname] = dict(n=int(gm.sum()), accuracy=float(yg[gm].mean()),
                                                           G_to_G=dict(auc=A.auc(yg[gm], gG[gm]), ci=boot_auc_q(yg[gm], gG[gm])),
                                                           S_to_G=dict(auc=A.auc(yg[gm], gS[gm]), ci=boot_auc_q(yg[gm], gS[gm])))
                ov = old_valid[rq, rk]
                hm = np.array([bool(s_recs[q]["samples"][k]["hit_max"]) for q, k in zip(rq, rk)])
                nt = np.array([float(s_recs[q]["samples"][k]["n_tokens"]) for q, k in zip(rq, rk)])
                # control added after the first full run: an answer cut at the token limit is mostly wrong, so "cut or not" and length are baselines
                for sname, sm in (("all", np.ones(len(rq), bool)), ("old_valid", ov), ("old_invalid", ~ov), ("not_truncated", ~hm), ("truncated", hm)):
                    r_, _ = Y.summarize(rq[sm], ys[sm], {"G_to_S": sG[sm], "S_to_S": sS[sm], "mean_logprob_whole_answer": base[sm],
                                                         "not_cut_at_token_limit": -hm[sm].astype(float), "shorter_answer": -nt[sm]}, folds, n)
                    entry["test_s1"][sname] = r_
                res[key] = entry
                c = entry["test_s1"]["all"]["cols"]
                X.say(key, f"TG G {entry['test_greedy']['all']['G_to_G']['auc']:.3f} S {entry['test_greedy']['all']['S_to_G']['auc']:.3f} | "
                           f"TS G pooled {c['G_to_S']['pooled']:.3f} within {c['G_to_S']['within']:.3f}; S pooled {c['S_to_S']['pooled']:.3f} within {c['S_to_S']['within']:.3f}; "
                           f"logprob within {c['mean_logprob_whole_answer']['within']:.3f}")
            del Gr, Sr
    return res


# ---------------------------------------------------------------- types (BPR code on the unified representation)
def d2(ex, g_recs, s_recs, ri, layer, n):
    Gr, Sr = load_reps(ex, ri, layer, n)
    L = len(B.LAYERS)
    D = dict(G=np.zeros((n, L, H), np.float32), V=np.zeros((n, L, H), np.float32), nvec=np.zeros(n, int),
             mean={lab: {b: np.zeros((n, H), np.float32) for b in "DEF"} for lab in B.LABELS},
             cnt={lab: {b: np.zeros(n, int) for b in "DEFU"} for lab in B.LABELS},
             tot={lab: {b: np.zeros(n, int) for b in "DEFU"} for lab in B.LABELS})
    D["G"][:, B.L14] = np.nan_to_num(Gr)
    for q in range(n):
        S = s_recs[q]["samples"]
        ok = ~np.isnan(Sr[q, :, 0].astype(np.float32))
        Aq = Sr[q][ok].astype(np.float32)
        D["nvec"][q] = ok.sum()
        if not ok.any():
            continue
        D["V"][q, B.L14] = Aq.mean(0)
        for lab in B.LABELS:
            beh_all = [B.behaviour(s, lab) for s in S]
            beh = np.array([b for b, o in zip(beh_all, ok) if o])
            for b in "DEFU":
                D["tot"][lab][b][q] = beh_all.count(b)
                m = beh == b
                D["cnt"][lab][b][q] = m.sum()
                if b in "DEF" and m.any():
                    D["mean"][lab][b][q] = Aq[m].mean(0)
    Sg = [r["samples"][0] for r in g_recs]
    D["gv"] = ~np.isnan(Gr[:, 0])
    D["gcorr"] = {lab: np.array([s[lab] == 1 for s in Sg]) for lab in B.LABELS}
    D["ncorrect"] = {lab: np.array([sum(s[lab] == 1 for s in r["samples"]) for r in s_recs]) for lab in B.LABELS}
    D["tok"] = np.nan_to_num(np.array([whole_tok(s) for s in Sg]))
    D["str"] = np.array([A.string_features(s["exact_u"], r["question"], s["n_tokens"]) for r, s in zip(g_recs, Sg)], float)
    D["V30"] = {lab: D["V"][:, B.L14] for lab in B.LABELS}
    D["ok30"] = {lab: D["nvec"] > 0 for lab in B.LABELS}
    return D, Sr


def types(ex, g_recs, s_recs, folds, n):
    res = {}
    old_gv = np.array([B.has_vec(r["samples"][0]) for r in g_recs])
    for ri, rep in enumerate(REPS):
        D, _ = d2(ex, g_recs, s_recs, ri, 14, n)
        for lab in B.LABELS:
            ls = f"{rep}|L14|{B.LABEL_NAME[lab]}|code"
            T = B.type_matrix(s_recs, "code", lab)
            res[ls] = dict(all_questions={}, questions_with_old_greedy_vector={})
            for name, (y, elig) in B.task_list(T, D, lab).items():
                for sname, extra_mask in (("all_questions", np.ones(n, bool)), ("questions_with_old_greedy_vector", old_gv)):
                    r, _ = B.run_task(D, y, elig & extra_mask, folds, lab, {}, np.random.default_rng(777))
                    res[ls][sname][name] = r
                    c = r.get("cols", {})
                    X.say(ls, sname, name, f"pos {r['n_pos']} neg {r['n_neg']}", "" if r["sufficient"] else "INSUFFICIENT",
                          " ".join(f"{k} {c[k]['auc']:.3f}" for k in ("ps_cen", "pg_cen", "lr", "base_str", "orc_greedy_correct") if k in c))
        del D
    return res


# ---------------------------------------------------------------- refusal and missingness
def refusal(ex, g_recs, s_recs, folds, n):
    res = {}
    old_valid = np.array([[B.has_vec(s) for s in r["samples"]] for r in s_recs])
    isF = np.array([[s["exact_u"] == "NO ANSWER" for s in r["samples"]] for r in s_recs])
    ntok = np.array([[s["n_tokens"] for s in r["samples"]] for r in s_recs], float)
    hit = np.array([[s["hit_max"] for s in r["samples"]] for r in s_recs], float)
    res["counts"] = dict(refusal_answers=int(isF.sum()), questions_with_a_refusal=int(isF.any(1).sum()),
                         refusal_answers_per_question_max=int(isF.sum(1).max()),
                         greedy_refusals=int(sum(r["samples"][0]["exact_u"] == "NO ANSWER" for r in g_recs)),
                         old_invalid_answers=int((~old_valid).sum()), old_invalid_share=float((~old_valid).mean()))
    rng = np.random.default_rng(4243)
    draw = np.array([rng.permutation(30) < TRAIN_PER_Q for _ in range(n)])
    for ri, rep in enumerate(REPS):
        D, Sr = d2(ex, g_recs, s_recs, ri, 14, n)
        ok = ~np.isnan(Sr[:, :, 0].astype(np.float32))
        rq, rk = np.where(ok)
        Xs = Sr[rq, rk]
        entry = dict(answers_with_representation=int(ok.sum()), refusal_answers_with_representation=int((isF & ok).sum()))
        for tname, target, extra_tr in (("refusal", isF[rq, rk], isF[rq, rk]), ("old_extraction_valid", old_valid[rq, rk], np.zeros(len(rq), bool))):
            yy = target.astype(int)
            sc = np.full(len(rq), np.nan)
            for f in sorted(set(folds.tolist())):
                tr = np.where((folds[rq] != f) & (draw[rq, rk] | extra_tr))[0]
                te = np.where(folds[rq] == f)[0]
                if yy[tr].min() == yy[tr].max():
                    continue
                sc[te] = fit_scores(Xs[tr], yy[tr], None, Xs[te])
            good = ~np.isnan(sc)
            r_, _ = Y.summarize(rq[good], yy[good], {"probe": sc[good], "n_tokens": ntok[rq, rk][good], "hit_max": hit[rq, rk][good]}, folds, n)
            entry[tname] = r_
            X.say(rep, tname, {k: (round(v["pooled"], 3), round(v["within"], 3)) for k, v in r_["cols"].items()})
        # distances between behaviour means inside a question (centred on the mean of all question vectors)
        mu = D["V"][D["nvec"] > 0, B.L14].mean(0)
        for lab in B.LABELS:
            c, mean = D["cnt"][lab], D["mean"][lab]
            rows = {}
            for a, b in (("D", "E"), ("D", "F"), ("E", "F")):
                qs = np.where((c[a] > 0) & (c[b] > 0))[0]
                d = np.array([B.cdist1(mean[a][q] - mu, mean[b][q] - mu) for q in qs])
                rows[f"{a}-{b}"] = dict(n_questions=int(len(qs)), median=float(np.median(d)) if len(d) else None,
                                        q25=float(np.percentile(d, 25)) if len(d) else None, q75=float(np.percentile(d, 75)) if len(d) else None)
            qs = np.where((c["D"] > 0) & (c["E"] > 0) & (c["F"] > 0))[0]
            rows["questions_with_all_three"] = int(len(qs))
            if len(qs):
                rows["same_questions"] = {f"{a}-{b}": float(np.median([B.cdist1(mean[a][q] - mu, mean[b][q] - mu) for q in qs]))
                                          for a, b in (("D", "E"), ("D", "F"), ("E", "F"))}
            entry[f"behaviour_mean_distance|{B.LABEL_NAME[lab]}"] = rows
            T = B.type_matrix(s_recs, "code", lab)
            entry[f"type_A|{B.LABEL_NAME[lab]}"] = dict(n_questions=int(T[:, 0].sum()), note="insufficient for a classifier" if T[:, 0].sum() < B.MIN_N else "")
        res[rep] = entry
        del D, Sr
    return res


# ---------------------------------------------------------------- answer selection
def select(gdir, sdir, ex, g_recs, s_recs, folds, n):
    K = 30
    Sg = [r["samples"][0] for r in g_recs]
    C = {lab: AX.label_matrix(s_recs, lab) for lab in B.LABELS}                      # (n, K) with nan for undetermined
    vu = np.array([[B.has_vec(s) for s in r["samples"]] for r in s_recs])
    vo = np.array([[s["span_o"] is not None and A.span_scores(s, "o") is not None for s in r["samples"]] for r in s_recs])
    sel_layers = json.loads((Path(gdir) / "results_greedy.json").read_text(encoding="utf-8"))["selected_layers"]
    Lu, Lo = sel_layers["exact_u"], sel_layers["exact_o"]
    Xgu, Xgo = X.greedy_feats(gdir, A.POS["exact_u"], Lu)[:n], X.greedy_feats(gdir, A.POS["exact_o"], Lo)[:n]
    z0 = np.load(X.chunks(sdir, "s1")[0])
    stored = z0["layers"].tolist()
    rqu, rku = np.where(vu)
    rqo, rko = np.where(vo)
    Fu = X.s1_rows(sdir, "feats_u", stored.index(Lu), rqu, rku)
    Fo = X.s1_rows(sdir, "feats_o", None, rqo, rko)
    Gr, Sr = load_reps(ex, 1, 14, n)                                                 # unified: last token of the first line, layer 14
    s_ok = ~np.isnan(Sr[:, :, 0].astype(np.float32))
    rqn, rkn = np.where(s_ok)
    Fn = Sr[rqn, rkn]
    gvu = np.array([B.has_vec(s) for s in Sg])
    gvo = np.array([s["span_o"] is not None and A.span_scores(s, "o") is not None for s in Sg])
    yg = {lab: np.array([s[lab] == 1 for s in Sg]).astype(int) for lab in B.LABELS}
    gl = {lab: np.array([s[lab] is not None for s in Sg]) for lab in B.LABELS}
    sc = {m: np.full((n, K), np.nan) for m in ("probability", "original_probe", "gold_blind_probe", "unified_probe_corrected_labels",
                                                "unified_probe_original_labels", "probability_whole_answer", "shortest_answer")}
    for q, r in enumerate(s_recs):
        for k, s in enumerate(r["samples"]):
            if vu[q, k]:
                sc["probability"][q, k] = A.span_scores(s, "u")["mean_logprob"]
            sc["probability_whole_answer"][q, k] = whole_tok(s)[0]
            sc["shortest_answer"][q, k] = -float(s["n_tokens"])                     # control: no model internals, no probabilities
    for f in sorted(set(folds.tolist())):
        trq = folds != f
        for name, Xg, ok, lab, rq_, rk_, F in (("original_probe", Xgo, gvo, "correct", rqo, rko, Fo), ("gold_blind_probe", Xgu, gvu, "correct", rqu, rku, Fu),
                                                ("unified_probe_corrected_labels", Gr, ~np.isnan(Gr[:, 0]), "corr", rqn, rkn, Fn),
                                                ("unified_probe_original_labels", Gr, ~np.isnan(Gr[:, 0]), "correct", rqn, rkn, Fn)):
            tr = np.where(trq & ok & gl[lab])[0]
            te = np.where(folds[rq_] == f)[0]
            sc[name][rq_[te], rk_[te]] = fit_scores(Xg[tr], yg[lab][tr], None, F[te])
    # majority vote over parsed values
    def majority(q, cand):
        groups = {}
        for k in cand:
            s = s_recs[q]["samples"][k]
            v = AX.parse_answer(s["exact_u"]) if s["valid_u"] == 1 and s["exact_u"] != "NO ANSWER" else None
            if v is not None:
                groups.setdefault(round(v, 4), []).append(k)
        if not groups:
            return None
        top = max(len(g) for g in groups.values())
        return [g for g in groups.values() if len(g) == top]

    def evaluate(cand_mask, basis):
        """Per-question accuracy of every method when it may pick among the candidates in cand_mask."""
        qs = np.where(cand_mask.any(1))[0]
        per = {}
        for lab in B.LABELS:
            Cm = np.where(cand_mask, np.nan_to_num(C[lab]), np.nan)      # undetermined grade (corrected grading) counts as not correct
            L = B.LABEL_NAME[lab]

            def acc_of(score):
                out = np.full(n, np.nan)
                for q in qs:
                    s = np.where(cand_mask[q], score[q], np.nan)
                    if np.all(np.isnan(s)):
                        out[q] = np.nanmean(Cm[q]) if not np.all(np.isnan(Cm[q])) else np.nan      # no scored candidate: random choice
                    else:
                        out[q] = C[lab][q, int(np.nanargmax(s))]
                return out
            for m, s in sc.items():
                per[f"{m}|{L}"] = acc_of(s)
            rnd, orc, maj = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
            for q in qs:
                if not np.all(np.isnan(Cm[q])):
                    rnd[q], orc[q] = np.nanmean(Cm[q]), np.nanmax(Cm[q])
                tied = majority(q, np.where(cand_mask[q])[0])
                if tied is None:
                    maj[q] = rnd[q]
                else:
                    maj[q] = np.mean([np.nan_to_num(C[lab][q, g]).mean() for g in tied])
            per[f"random|{L}"], per[f"oracle|{L}"], per[f"majority|{L}"] = rnd, orc, maj
            g = np.array([np.nan if s[lab] is None else float(s[lab]) for s in Sg])
            per[f"greedy|{L}"] = np.where(cand_mask.any(1), g, np.nan)
        rng = np.random.default_rng(A.BOOT_SEED)
        Bi = rng.integers(0, len(qs), (2000, len(qs)))
        out = dict(n_questions=int(len(qs)), candidates_per_question_mean=float(cand_mask[qs].sum(1).mean()), methods={})
        for key, a in per.items():
            a = a[qs]
            L = key.split("|")[1]
            ref_m, ref_g = per[f"majority|{L}"][qs], per[f"greedy|{L}"][qs]
            # undetermined selections (corrected grading) count as not correct; their share is reported
            a0 = np.nan_to_num(a)
            out["methods"][key] = dict(accuracy=float(a0.mean()), ci=A.ci([a0[b].mean() for b in Bi]), undetermined_share=float(np.isnan(a).mean()),
                                       minus_majority=float((a0 - np.nan_to_num(ref_m)).mean()),
                                       minus_majority_ci=A.ci([(a0[b] - np.nan_to_num(ref_m)[b]).mean() for b in Bi]),
                                       minus_greedy=float((a0 - np.nan_to_num(ref_g)).mean()),
                                       minus_greedy_ci=A.ci([(a0[b] - np.nan_to_num(ref_g)[b]).mean() for b in Bi]))
        X.say(basis, out["n_questions"], {k: round(v["accuracy"], 3) for k, v in out["methods"].items() if k.endswith("orig")})
        return out
    res = dict(all_candidates=evaluate(np.ones((n, K), bool), "all candidates"),
               common_valid_candidates=evaluate(vu & vo & s_ok, "common valid candidates"),
               notes=dict(folds="question-level 5-fold, probes trained on greedy answers of the training questions",
                          original_probe=f"layer {Lo}, token located with the gold answer for correct answers: not available at inference",
                          gold_blind_probe=f"layer {Lu}, same extractor for every answer",
                          unified_probe="layer 14, last token of the first line, every answer has a score",
                          all_candidates="a method without a score for any candidate of a question is scored at the random-choice accuracy; "
                                         "candidates without a score are never picked",
                          common_valid_candidates="only candidates valid under both extraction paths and with a unified representation; "
                                                  "questions without such a candidate are left out",
                          greedy="the greedy answer of the same question (not one of the 30 candidates)"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("greedy")
    ap.add_argument("s1")
    ap.add_argument("extra")
    ap.add_argument("--sections", default="select,probe,refusal,types")
    args = ap.parse_args()
    ex = Path(args.extra)
    g_recs, s_recs = X.load_recs(args.greedy, "greedy"), X.load_recs(args.s1, "s1")
    AX.annotate(g_recs, False)
    AX.annotate(s_recs, True)
    yo = np.array([r["samples"][0]["correct"] for r in g_recs])
    folds = np.zeros(len(g_recs), int)
    for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(np.arange(len(yo)), yo)):
        folds[te] = f
    rq_ids = [json.loads(l)["qid"] for f in sorted(ex.glob("refwd_s1_*.jsonl")) for l in open(f, encoding="utf-8")]
    n = len(rq_ids)
    assert rq_ids == [r["qid"] for r in s_recs[:n]]
    if n < len(s_recs):
        X.say(f"PARTIAL DATA: {n} of {len(s_recs)} questions (smoke test only)")
        g_recs, s_recs, folds = g_recs[:n], s_recs[:n], folds[:n]
    out = ex / "results_u.json"
    res = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for sec in args.sections.split(","):
        X.say("section", sec)
        if sec == "probe":
            res[sec] = probe(ex, g_recs, s_recs, folds, n)
        elif sec == "types":
            res[sec] = types(ex, g_recs, s_recs, folds, n)
        elif sec == "refusal":
            res[sec] = refusal(ex, g_recs, s_recs, folds, n)
        elif sec == "select":
            res[sec] = select(args.greedy, args.s1, ex, g_recs, s_recs, folds, n)
        out.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
