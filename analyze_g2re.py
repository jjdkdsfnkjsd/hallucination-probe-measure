#!/usr/bin/env python
"""ORGAD-AUDIT, amendment 14: POST-HOC EXPLORATORY re-analysis of the core probe experiments with the labels of alternative grader
version 2 (G2). Run by the author's decision although G2 missed the validity criterion of amendment 7 (that record is unchanged, and
analyze_g2.py still refuses to run its own sensitivity stage). G2 has not been validated by independent human review. CPU only.

  python analyze_g2re.py results/<greedy>/out results/<s1>/out results/<extra with s2>/out results/<train run>/out

Writes g2_reanalysis/results_g2re.json and g2_reanalysis/scores_g2_dedup.npz. No existing file is changed.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

import analyze as A
import analyze_ext as AX
import analyze_t as T
import analyze_x as X
import analyze_y as AY
from grade_g2 import grade

OUT = Path(__file__).parent / "g2_reanalysis"
V = "dedup"
GS = ("G0", "G1", "G2")
KEY = dict(G0="correct", G1="corr", G2="G2")
say = X.say


def add_g2(recs):
    for r in recs:
        for s in r["samples"]:
            s["G2"] = grade(s["text"], r["question"], r["label"], s["hit_max"])[0]


def composition(D, Y, E, E_old):
    cut = np.array([[bool(s["hit_max"]) for s in r["samples"]] for r in D.s])
    ntok = np.array([[s["n_tokens"] for s in r["samples"]] for r in D.s])
    und = np.isnan(Y["G2"])

    def side(m):
        return dict(n_answers=int(m.sum()), questions=int(m.any(1).sum()), cut_share=float(cut[m].mean()), tokens_mean=float(ntok[m].mean()),
                    G0_correct_share=float((Y["G0"][m] == 1).mean()), G1_correct_share_of_determined=float(np.nanmean(Y["G1"][m])),
                    G2_correct_share_of_determined=float(np.nanmean(Y["G2"][m])) if (~und[m]).any() else None)
    return dict(first_set_all=side(np.ones(und.shape, bool)), G2_determined=side(~und), G2_undetermined=side(und),
                G2_undetermined_share_among_cut=float(und[cut].mean()), G2_undetermined_share_among_complete=float(und[~cut].mean()),
                evaluation_set_amendment_14=side(E), evaluation_set_earlier_G1_only=side(E_old),
                in_earlier_set_but_not_in_this_one=side(E_old & ~E), questions_without_any_G2_determined_answer=int((~(~und).any(1)).sum()))


def refit(D, yt, det, sel):
    """One probe per extraction on the train split with the given labels, layer and C as selected for the G1 label; scores of the first set."""
    out, rec = {}, {}
    keep = D.keep[V]
    for ext in T.EXTS:
        Xt, layers, vt = D.train_x(ext)
        L, C = sel[f"{ext}|corr"]["s1"]["layer"], sel[f"{ext}|corr"]["s1"]["C"]
        idx = np.where(vt & det & keep)[0]
        clf = LogisticRegression(C=C, random_state=0).fit(Xt[idx, layers.index(L)].astype(np.float32), yt[idx])
        Xs, rq, rk = D.s1_x(ext, L)
        sc = np.full(D.vsu.shape, np.nan)
        sc[rq, rk] = T.score_chunks(clf, Xs)
        out[ext] = sc
        rec[ext] = dict(layer=L, C=C, n_train=int(len(idx)), train_accuracy=float(yt[idx].mean()))
    return out, rec


def first_set(D, res):
    stored = json.loads((Path(D.tdir) / "results_t.json").read_text(encoding="utf-8"))["strict"]["variants"][V]
    sel = stored["selection"]
    z = np.load(Path(D.tdir) / f"scores_t_{V}.npz")
    P = {(e, "G0"): z[f"s|{e}|orig"].astype(float) for e in T.EXTS}
    P.update({(e, "G1"): z[f"s|{e}|corr"].astype(float) for e in T.EXTS})
    Y = dict(G0=D.Ys["orig"], G1=D.Ys["corr"], G2=AX.label_matrix(D.s, "G2"))
    f = lambda v: np.nan if v is None else float(v)
    yt = {g: np.array([f(s[KEY[g]]) for s in D.St]) for g in GS}
    # check of the recipe: the G1 probe refitted here against the stored G1 scores
    chk, _ = refit(D, np.nan_to_num(yt["G1"]).astype(int), ~np.isnan(yt["G1"]), sel)
    res["recipe_check_max_abs_difference_to_stored_G1_scores"] = {e: float(np.nanmax(np.abs(chk[e] - P[(e, "G1")]))) for e in T.EXTS}
    say(f"recipe check {res['recipe_check_max_abs_difference_to_stored_G1_scores']}")
    R, rec = refit(D, np.nan_to_num(yt["G2"]).astype(int), ~np.isnan(yt["G2"]), sel)
    res["refit_with_G2_labels"] = rec
    for e in T.EXTS:
        P[(e, "G2")] = R[e]
    np.savez_compressed(OUT / f"scores_g2_{V}.npz", **{f"s|{e}|G2": R[e].astype(np.float32) for e in T.EXTS})
    # baselines
    D.dett["g2"], D.yt["g2"] = ~np.isnan(yt["G2"]), np.nan_to_num(yt["G2"]).astype(int)
    strs = dict(G0=D.string_scores("orig", D.keep[V])[1], G1=D.string_scores("corr", D.keep[V])[1], G2=D.string_scores("g2", D.keep[V])[1])
    base = {k: a[1] for k, a in D.token_baselines().items() if k.endswith("(whole answer)") or k.endswith("(gold_blind span)")}
    E_old = D.vsu & D.vso & ~np.isnan(Y["G1"])
    E = E_old & ~np.isnan(Y["G2"])
    res["composition"] = composition(D, Y, E, E_old)
    c = lambda e, tr, ev: f"{e}|train_{tr}|eval_{ev}"
    cells = {}
    for e in T.EXTS:
        for g in GS:
            cells[c(e, g, g)] = (P[(e, g)], Y[g])
        cells[c(e, "G1", "G2")] = (P[(e, "G1")], Y["G2"])
        cells[c(e, "G0", "G2")] = (P[(e, "G0")], Y["G2"])
    for g in GS:
        cells[f"answer_string (train split, {g})|eval_{g}"] = (strs[g], Y[g])
        for k, a in base.items():
            cells[f"{k}|eval_{g}"] = (a, Y[g])
    pairs = []
    for g in GS:
        for e in T.EXTS:
            pairs.append((f"probe {e} - answer_string | {g}", c(e, g, g), f"answer_string (train split, {g})|eval_{g}"))
        for k in base:
            pairs.append((f"probe gold_blind - {k} | {g}", c("gold_blind", g, g), f"{k}|eval_{g}"))
    for e in T.EXTS:
        pairs += [(f"grading G2 - G1 | {e}", c(e, "G2", "G2"), c(e, "G1", "G1")), (f"grading G1 - G0 | {e}", c(e, "G1", "G1"), c(e, "G0", "G0")),
                  (f"grading G2 - G0 | {e}", c(e, "G2", "G2"), c(e, "G0", "G0")),
                  (f"existing G1 probe: eval G2 - eval G1 | {e}", c(e, "G1", "G2"), c(e, "G1", "G1")),
                  (f"eval G2: refitted G2 probe - existing G1 probe | {e}", c(e, "G2", "G2"), c(e, "G1", "G2"))]
    o, b = "original", "gold_blind"
    inter = [("interaction G0 vs G1", c(o, "G0", "G0"), c(o, "G1", "G1"), c(b, "G0", "G0"), c(b, "G1", "G1")),
             ("interaction G0 vs G2 (refitted G2 probes)", c(o, "G0", "G0"), c(o, "G2", "G2"), c(b, "G0", "G0"), c(b, "G2", "G2")),
             ("interaction G0 vs G2 (existing G1 probes scored with G2)", c(o, "G0", "G0"), c(o, "G1", "G2"), c(b, "G0", "G0"), c(b, "G1", "G2")),
             ("interaction G1 vs G2", c(o, "G1", "G1"), c(o, "G2", "G2"), c(b, "G1", "G1"), c(b, "G2", "G2"))]
    res["first_set_same_answers"] = T.s_cells(cells, E, pairs, inter)
    old = {k: v for k, v in cells.items() if "G2" not in k}
    res["first_set_earlier_evaluation_set"] = T.s_cells(old, E_old, [p for p in pairs if "G2" not in p[0]], inter[:1])
    r = res["first_set_same_answers"]
    say(f"first set: {r['n_answers']} answers, {r['n_questions']} questions; " + "; ".join(
        f"{k} {v['within']:.3f} (q {v['n_questions_within']})" for k, v in r["cells"].items() if k.startswith(("original", "gold_blind"))))
    say("; ".join(f"{k} {v['diff']:+.3f} {np.round(v['ci'], 3).tolist()}" for k, v in r["differences"]["within"].items() if k.startswith("interaction")))


def second_set(D, s2, n_s2):
    """Layer-14 gold-blind probe, C = 1 (the Y3 procedure of amendment 4), on the answers of the second set that G1 and G2 both determine."""
    keep = D.keep["exact3"]
    Ft = AY.feats_multi(D.tdir, "train", A.POS["exact_u"], [14])
    str_t = np.array([A.string_features(s["exact_u"], r["question"], s["n_tokens"]) for r, s in zip(D.t, D.St)], float)
    recs = s2[:n_s2]
    qpos = {r["qid"]: i for i, r in enumerate(D.g)}
    probes, smodels, ntr = {}, {}, {}
    for g in GS:
        idx = np.where(np.array([AY.ok(s, "u") and s[KEY[g]] is not None for s in D.St]) & keep)[0]
        yt = np.array([int(D.St[i][KEY[g]]) for i in idx])
        probes[g] = X.fit(Ft[idx, 0].astype(np.float32), yt, None, 1.0)
        smodels[g] = A.string_model().fit(str_t[idx], yt)
        ntr[g] = int(len(idx))
    out = dict(s2_questions=len(recs), n_train_used=ntr, sets={})
    for set_name, pred in (("G1_and_G2_determined", lambda s: s["corr"] is not None and s["G2"] is not None), ("earlier_set_G1_determined", lambda s: s["corr"] is not None)):
        rq, rk = AY.flat(recs, lambda s: AY.ok(s, "u") and pred(s))
        Xs = AY.rows_feats(D.ex, "s2", "feats_u", None, rq, rk)
        sc = {g: T.score_chunks(probes[g], Xs) for g in GS}
        sf = np.array([A.string_features(recs[q]["samples"][k]["exact_u"], recs[q]["question"], recs[q]["samples"][k]["n_tokens"]) for q, k in zip(rq, rk)], float)
        basec = AY.base_cols(recs, rq, rk, "u")
        gq = np.array([qpos[recs[q]["qid"]] for q in rq])
        block = {}
        for g in (GS if set_name.startswith("G1_and") else ("G0", "G1")):
            ys = AY.col(recs, rq, rk, lambda s, r: int(s[KEY[g]]), int)
            cols = {f"probe L14 (trained {g})": sc[g]}
            if g == "G2":
                cols["probe L14 (trained G1, existing probe)"] = sc["G1"]
            cols.update(basec)
            cols[f"answer_string (trained {g})"] = smodels[g].decision_function(sf)
            r, diff = AY.summarize(gq, ys, cols, np.zeros(D.n, int), D.n, n_boot=A.N_BOOT)
            nonp = [k for k in cols if not k.startswith("probe")]
            best = max(nonp, key=lambda k: r["cols"][k]["within"])
            r["differences"] = {f"{p} - {k}": diff(p, k) for p in cols if p.startswith("probe") for k in nonp}
            r["best_baseline"] = best
            block[f"eval_{g}"] = r
            main = f"probe L14 (trained {g})"
            d = r["differences"][f"{main} - answer_string (trained {g})"]
            say(f"second set {n_s2} [{set_name}] eval {g}: answers {r['n_answers']}, questions within {r['n_questions_within']}, probe {r['cols'][main]['within']:.3f}, "
                f"string {r['cols'][f'answer_string (trained {g})']['within']:.3f}, diff {d['diff']:+.3f} {np.round(d['ci'], 3).tolist()}, best baseline {best} {r['cols'][best]['within']:.3f}")
        out["sets"][set_name] = block
    return out


def main():
    gdir, sdir, ex, tdir = sys.argv[1:5]
    OUT.mkdir(exist_ok=True)
    D = T.Data(gdir, sdir, ex, tdir)
    s2 = X.load_recs(ex, "s2")
    AX.annotate(s2, True)
    for recs in (D.t, D.s, s2):
        add_g2(recs)
    res = dict(label="POST-HOC EXPLORATORY (amendment 14). G2 missed the validity criterion of amendment 7 and has not been validated by independent human review; "
                     "run by the author's decision as a separate analysis. Undetermined answers removed; all cells of a block use the same answers.",
               variant="dedup (train rows whose question also occurs in test removed); second set: exact3, as in the Y3 judgement")
    save = lambda: (OUT / "results_g2re.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8", newline="\n")
    first_set(D, res)
    save()
    res["second_set"] = {f"s2_{n}": second_set(D, s2, n) for n in (200, 650)}
    save()
    say("done")


if __name__ == "__main__":
    main()
