#!/usr/bin/env python
"""ORGAD-AUDIT, amendment 13: POST-HOC robustness check on single-line answers only. CPU; stored answers, extractions, vectors and probe scores.

  python analyze_oneline.py results/<greedy>/out results/<s1>/out results/<extra with s2>/out results/<train run>/out

A sampled answer is kept when its stored text has no line break: there the first line is the whole answer, so the first-line scope of
alternative grader version 1 (G1) has no effect. Every block is computed twice with the same code: on all answers ("all") and on the
single-line answers ("single_line"). Probes are the existing train-split probes (scores_t_<variant>.npz); nothing is refitted except
inside y3-style block 5, which refits the same probe as analyze_t.y3 from the unchanged train-split answers.
Writes oneline_check/results_oneline.json. No existing file is changed. Behaviour types are not recomputed.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

import analyze as A
import analyze_ext as AX
import analyze_t as T
import analyze_x as X
import analyze_y as AY
from grade_g2 import grade

OUT = Path(__file__).parent / "oneline_check"
GR = ("G0", "G1", "G2")
say = X.say


def lab3(recs):
    """(n, K) arrays: G0, G1, G2 (1/0/nan), single-line flag, cut flag, token count."""
    f = lambda v: np.nan if v is None else float(v)
    Y = {g: np.zeros((len(recs), len(recs[0]["samples"]))) for g in GR}
    one, cut, ntok = (np.zeros(Y["G0"].shape, bool), np.zeros(Y["G0"].shape, bool), np.zeros(Y["G0"].shape))
    for q, r in enumerate(recs):
        for k, s in enumerate(r["samples"]):
            Y["G0"][q, k], Y["G1"][q, k] = f(s["correct"]), f(s["corr"])
            Y["G2"][q, k] = f(grade(s["text"], r["question"], r["label"], s["hit_max"])[0])
            one[q, k], cut[q, k], ntok[q, k] = "\n" not in s["text"], bool(s["hit_max"]), s["n_tokens"]
    return Y, one, cut, ntok


def qboot(fn, n, B=2000):
    rng = np.random.default_rng(A.BOOT_SEED)
    v = np.array([fn(rng.integers(0, n, n)) for _ in range(B)], float)
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def gradings(Y, mask):
    """Counts per grading and pairwise disagreement on the masked answers; question bootstrap."""
    n = mask.shape[0]
    out = dict(n_answers=int(mask.sum()), n_questions=int(mask.any(1).sum()), counts={}, pairs={})
    for g in GR:
        y = Y[g]
        c, w, u = (mask & (y == 1)).sum(1), (mask & (y == 0)).sum(1), (mask & np.isnan(y)).sum(1)
        tot = mask.sum(1)
        both = int(((c > 0) & (w > 0)).sum())
        out["counts"][g] = dict(correct=int(c.sum()), wrong=int(w.sum()), undetermined=int(u.sum()), correct_share=float(c.sum() / tot.sum()),
                                wrong_share=float(w.sum() / tot.sum()), undetermined_share=float(u.sum() / tot.sum()),
                                correct_share_of_determined=float(c.sum() / max((c + w).sum(), 1)),
                                correct_share_ci=qboot(lambda b: c[b].sum() / max(tot[b].sum(), 1), n), questions_with_both_classes=both)
    for a, b in (("G0", "G1"), ("G0", "G2"), ("G1", "G2")):
        det = mask & ~np.isnan(Y[a]) & ~np.isnan(Y[b])
        dis = det & (Y[a] != Y[b])
        a1b0, a0b1 = det & (Y[a] == 1) & (Y[b] == 0), det & (Y[a] == 0) & (Y[b] == 1)
        apos = det & (Y[a] == 1)
        d_, n_, x_, p_ = dis.sum(1), det.sum(1), a1b0.sum(1), apos.sum(1)
        out["pairs"][f"{a} vs {b}"] = dict(
            both_determined=int(det.sum()), disagree=int(dis.sum()), disagreement_rate=float(dis.sum() / max(det.sum(), 1)),
            disagreement_rate_ci=qboot(lambda bb: d_[bb].sum() / max(n_[bb].sum(), 1), n),
            a_correct_b_wrong=int(a1b0.sum()), a_wrong_b_correct=int(a0b1.sum()),
            share_of_a_correct_that_b_rejects=float(a1b0.sum() / max(apos.sum(), 1)),
            share_of_a_correct_that_b_rejects_ci=qboot(lambda bb: x_[bb].sum() / max(p_[bb].sum(), 1), n),
            at_least_one_undetermined=int((mask & (np.isnan(Y[a]) | np.isnan(Y[b]))).sum()))
    allw = mask & (Y["G0"] == 1) & (Y["G1"] == 0) & (Y["G2"] == 0)
    out["G0_correct_rejected_by_both_G1_and_G2"] = dict(n=int(allw.sum()), share_of_G0_correct=float(allw.sum() / max((mask & (Y["G0"] == 1)).sum(), 1)))
    return out


def composition(recs, Y, one, cut, ntok):
    """What the single-line filter selects: the stated selection-bias table."""
    def side(m):
        per_q = m.sum(1)
        return dict(n_answers=int(m.sum()), questions_with_at_least_one=int((per_q > 0).sum()), answers_per_question_median=float(np.median(per_q)),
                    answers_per_question_quartiles=[float(np.percentile(per_q, 25)), float(np.percentile(per_q, 75))],
                    cut_at_token_limit_share=float(cut[m].mean()), tokens_mean=float(ntok[m].mean()),
                    G0_correct_share=float((Y["G0"][m] == 1).mean()), G1_correct_share_of_determined=float(np.nanmean(Y["G1"][m])),
                    G1_undetermined_share=float(np.isnan(Y["G1"][m]).mean()), G2_undetermined_share=float(np.isnan(Y["G2"][m]).mean()))
    share = one.mean(1)
    acc = (Y["G0"] == 1).mean(1)
    from scipy.stats import spearmanr
    return dict(single_line=side(one), multi_line=side(~one), questions_all_single_line=int((share == 1).sum()), questions_no_single_line=int((share == 0).sum()),
                spearman_question_single_line_share_vs_G0_accuracy=float(spearmanr(share, acc)[0]),
                digits_of_gold_mean=dict(single_line=float(np.mean([len(str(int(abs(r["label"])))) for r, m in zip(recs, one) for _ in range(int(m.sum()))])),
                                         multi_line=float(np.mean([len(str(int(abs(r["label"])))) for r, m in zip(recs, one) for _ in range(int((~m).sum()))]))))


def slim(r):
    """s_cells output without bootstrap clutter: unchanged content."""
    return r


def block_2x2(D, S, masks):
    cells = {k: (S[tuple(k.split("|")[0:1]) + (k.split("|")[1][6:],)], D.Ys[k.split("|")[2][5:]]) for k in T.TWO_BY_TWO.values()}
    common = D.vsu & D.vso & ~np.isnan(D.Ys["corr"])
    return {name: T.s_cells(cells, common & m, T.PAIRS_22, T.INTER_22) for name, m in masks.items()}


def block_within(D, S, masks, variant, Y):
    """Blocks 3 and 4: every extraction with its own-label probe, baselines, and the gold-blind probe under G2; same rows inside a call."""
    base = D.token_baselines()
    out = {}
    for ev in T.LABS:
        strs = D.string_scores(ev, D.keep[variant])[1]
        cells = {T.cell(e, ev, ev): (S[(e, ev)], D.Ys[ev]) for e in T.EXTS}
        cells.update({f"{k}|eval_{ev}": (a[1], D.Ys[ev]) for k, a in base.items() if k.endswith("(whole answer)") or k.endswith("(gold_blind span)")})
        cells[f"answer_string (train split)|eval_{ev}"] = (strs, D.Ys[ev])
        pairs = [(f"probe {e} - answer_string", T.cell(e, ev, ev), f"answer_string (train split)|eval_{ev}") for e in T.EXTS]
        pairs += [(f"probe gold_blind - {k}", T.cell("gold_blind", ev, ev), f"{k}|eval_{ev}") for k in base if k.endswith("(gold_blind span)") or k.endswith("(whole answer)")]
        common = D.vsu & D.vso & ~np.isnan(D.Ys["corr"])
        out[f"eval_{ev}"] = {name: T.s_cells(cells, common & m, pairs) for name, m in masks.items()}
    # the existing gold-blind and line-end probes scored against G2 (whole-answer rule grader), rows: gold-blind valid and G2 determined
    cells = {f"{e}|train_{tr}|eval_G2": (S[(e, tr)], Y["G2"]) for e in ("gold_blind", "line_end") for tr in T.LABS}
    cells["answer_string (train split, corr)|eval_G2"] = (D.string_scores("corr", D.keep[variant])[1], Y["G2"])
    out["eval_G2"] = {name: T.s_cells(cells, D.vsu & m, [("probe gold_blind (train corr) - answer_string", "gold_blind|train_corr|eval_G2", "answer_string (train split, corr)|eval_G2")])
                      for name, m in masks.items()}
    return out


def block_y3(D, keep_name, s2, n_s2, preds):
    """analyze_t.y3 for the S2 column, with an extra answer filter. preds: name -> function(sample) -> bool."""
    keep = D.keep[keep_name]
    L6 = X.LAYERS
    Ft = AY.feats_multi(D.tdir, "train", A.POS["exact_u"], [14])
    str_t = np.array([A.string_features(s["exact_u"], r["question"], s["n_tokens"]) for r, s in zip(D.t, D.St)], float)
    n = D.n
    one_fold = np.zeros(n, int)
    qpos = {r["qid"]: i for i, r in enumerate(D.g)}
    recs = s2[:n_s2]
    res = dict(train_rows=keep_name, s2_questions=len(recs), labels={})
    for key in ("corr", "correct"):
        vt = np.array([AY.ok(s, "u") and s[key] is not None for s in D.St]) & keep
        yt = np.array([int(s[key]) if s[key] is not None else 0 for s in D.St])
        idx = np.where(vt)[0]
        probe = X.fit(Ft[idx, 0].astype(np.float32), yt[idx], None, 1.0)
        smodel = A.string_model().fit(str_t[idx], yt[idx])
        out = dict(n_train_used=int(len(idx)))
        for name, pred in preds.items():
            rq, rk = AY.flat(recs, lambda s: AY.ok(s, "u") and s[key] is not None and pred(s))
            ys = AY.col(recs, rq, rk, lambda s, r: int(s[key]), int)
            cols = {"probe L14": T.score_chunks(probe, AY.rows_feats(D.ex, "s2", "feats_u", None, rq, rk))}
            cols.update(AY.base_cols(recs, rq, rk, "u"))
            cols["answer_string (train split)"] = smodel.decision_function(np.array(
                [A.string_features(recs[q]["samples"][k]["exact_u"], recs[q]["question"], recs[q]["samples"][k]["n_tokens"]) for q, k in zip(rq, rk)], float))
            gq = np.array([qpos[recs[q]["qid"]] for q in rq])
            r, diff = AY.summarize(gq, ys, cols, one_fold, n, n_boot=A.N_BOOT)
            best = max([k for k in cols if not k.startswith("probe")], key=lambda k: r["cols"][k]["within"])
            r["probe_minus_answer_string"] = diff("probe L14", "answer_string (train split)")
            r["probe_minus_best_baseline"] = dict(diff("probe L14", best), best_baseline=best)
            r["probe_minus_answer_string_pooled"] = diff("probe L14", "answer_string (train split)", "pooled")
            out[name] = r
            say(f"y3 [{keep_name}, S2 {len(recs)}] {key} {name}: answers {r['n_answers']}, questions within {r['n_questions_within']}, probe {r['cols']['probe L14']['within']:.3f}, "
                f"string {r['cols']['answer_string (train split)']['within']:.3f}, diff {r['probe_minus_answer_string']['diff']:+.3f} {r['probe_minus_answer_string']['ci']}")
        res["labels"][key] = out
    return res


def examples(recs, Y, one, n=12):
    """Single-line answers on which the gradings split, for reading (first n by question order)."""
    out = []
    for q, r in enumerate(recs):
        for k, s in enumerate(r["samples"]):
            if one[q, k] and len({Y[g][q, k] for g in GR if not np.isnan(Y[g][q, k])}) > 1 and len(out) < n and (not out or out[-1]["qid"] != r["qid"]):
                out.append(dict(qid=r["qid"], gold=r["label"], G0=Y["G0"][q, k], G1=Y["G1"][q, k], G2=Y["G2"][q, k], extracted=s["exact_u"], answer=s["text"]))
    return out


def main():
    gdir, sdir, ex, tdir = sys.argv[1:5]
    OUT.mkdir(exist_ok=True)
    D = T.Data(gdir, sdir, ex, tdir)
    s2 = X.load_recs(ex, "s2")
    AX.annotate(s2, True)
    res = dict(label="POST-HOC robustness check (amendment 13), designed after all results were seen; existing probes and stored scores; no GPU",
               filter="sampled answers whose stored text contains no line break (first line = whole answer)")
    sets = {}
    for name, recs in (("first_set", D.s), ("second_set", s2), ("second_set_first_200_questions", s2[:200])):
        Y, one, cut, ntok = lab3(recs)
        sets[name] = (Y, one)
        res.setdefault("composition", {})[name] = composition(recs, Y, one, cut, ntok)
        everything = np.ones(one.shape, bool)
        res.setdefault("gradings", {})[name] = dict(all=gradings(Y, everything), single_line=gradings(Y, one), multi_line=gradings(Y, ~one))
        res.setdefault("examples_single_line_gradings_split", {})[name] = examples(recs, Y, one)
        c = res["composition"][name]
        say(f"{name}: single-line {c['single_line']['n_answers']} / multi-line {c['multi_line']['n_answers']}; "
            + "; ".join(f"{p} {res['gradings'][name]['all']['pairs'][p]['disagreement_rate']:.3f} -> {res['gradings'][name]['single_line']['pairs'][p]['disagreement_rate']:.3f}"
                        for p in res["gradings"][name]["all"]["pairs"]))
    save = lambda: (OUT / "results_oneline.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8", newline="\n")
    save()
    Y1, one1 = sets["first_set"]
    masks = dict(all=np.ones(one1.shape, bool), single_line=one1, multi_line=~one1)
    for v in ("dedup", "as_is"):
        z = np.load(Path(tdir) / f"scores_t_{v}.npz")
        S = {(e, l): z[f"s|{e}|{l}"].astype(float) for e in T.EXTS for l in T.LABS}
        res.setdefault("two_by_two", {})[v] = block_2x2(D, S, masks)
        for name, r in res["two_by_two"][v].items():
            say(f"2x2 [{v}] {name}: answers {r['n_answers']}, questions {r['n_questions']}; " + "; ".join(
                f"{c} {r['cells'][k]['within']:.3f} (q {r['cells'][k]['n_questions_within']})" for c, k in T.TWO_BY_TWO.items())
                + f"; interaction {r['differences']['within']['interaction (A-B)-(C-D)']['diff']:+.3f} {r['differences']['within']['interaction (A-B)-(C-D)']['ci']}")
        save()
        if v == "dedup":
            res["within_and_baselines"] = {v: block_within(D, S, masks, v, Y1)}
            save()
    one_pred = lambda s: "\n" not in s["text"]
    preds = dict(all=lambda s: True, single_line=one_pred, multi_line=lambda s: not one_pred(s))
    res["independent_resample"] = {f"exact3|s2_{n}": block_y3(D, "exact3", s2, n, preds) for n in (200, 650)}
    save()
    say("done")


if __name__ == "__main__":
    main()
