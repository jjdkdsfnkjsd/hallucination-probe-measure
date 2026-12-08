#!/usr/bin/env python
"""ORGAD-AUDIT, amendment 6 addendum item 7: sensitivity to the token limit of the sampled answers. POST-HOC, EXPLORATORY.

  python analyze_tok.py results/<greedy>/out results/<s1>/out results/<extra with refwd_s1 and s2>/out results/<train run>/out results/<tok run>/out

100 test questions drawn with numpy default_rng(20261207), independent of any result. 30 answers per question with max_new_tokens 512
(S1 and S2: 100), same sampling settings. S1 and the 512-token set come from different random draws, so any difference between them
contains sampling noise; S1 against S2 (both 100 tokens, different seeds) on the same 100 questions is the reference for that noise.
Writes results_tok.json in the tok-run directory.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

import analyze as A
import analyze_bpr as B
import analyze_ext as AX
import analyze_s2 as S2
import analyze_t as T
import analyze_x as X

VARIANT = "dedup"


def describe(recs):
    out = {}
    S = [s for r in recs for s in r["samples"]]
    out["answers"] = len(S)
    out["cut_at_token_limit"] = float(np.mean([s["hit_max"] for s in S]))
    out["questions_with_any_cut_answer"] = float(np.mean([any(s["hit_max"] for s in r["samples"]) for r in recs]))
    out["tokens_mean"] = float(np.mean([s["n_tokens"] for s in S]))
    out["tokens_median"] = float(np.median([s["n_tokens"] for s in S]))
    out["several_lines"] = float(np.mean(["\n" in s["text"].replace("</s>", "").strip() for s in S]))
    out["accuracy_original_grading"] = float(np.mean([s["correct"] for s in S]))
    det = [s for s in S if s["corr"] is not None]
    out["corrected_grade_undetermined"] = float(1 - len(det) / len(S))
    out["accuracy_corrected_grading_among_determined"] = float(np.mean([s["corr"] for s in det]))
    out["accuracy_corrected_grading_undetermined_as_wrong"] = float(np.mean([s["corr"] == 1 for s in S]))
    out["gold_blind_extraction_valid"] = float(np.mean([B.has_vec(s) for s in S]))
    out["original_extraction_valid"] = float(np.mean([s["span_o"] is not None for s in S]))
    return out


def paired_q(a, b, rng):
    d = np.asarray(a) - np.asarray(b)
    bi = rng.integers(0, len(d), (2000, len(d)))
    return dict(diff=float(d.mean()), ci=A.ci(d[bi].mean(1)))


def main():
    gdir, sdir, ex, tdir = sys.argv[1:5]
    kdirs = [Path(p) for p in sys.argv[5:]]          # the run stopped once (out of memory) and was continued: folders in run order
    kdir = kdirs[-1]
    D = T.Data(gdir, sdir, ex, tdir)
    tok = [r for d in kdirs for r in X.load_recs(d, "tok")]
    AX.annotate(tok, True)
    pick = json.loads((kdirs[0] / "tok_qids.json").read_text())
    assert [r["qid"] for r in tok] == pick[:len(tok)], "records are not the fixed questions in the fixed order"
    qpos = {r["qid"]: i for i, r in enumerate(D.s)}
    qi = np.array([qpos[r["qid"]] for r in tok])
    s1 = [D.s[i] for i in qi]
    s2_all = X.load_recs(ex, "s2")
    AX.annotate(s2_all, True)
    s2_by = {r["qid"]: r for r in s2_all}
    s2 = [s2_by[r["qid"]] for r in tok]
    rng = np.random.default_rng(A.BOOT_SEED)
    res = dict(label="post-hoc exploratory", n_questions=len(tok), n_questions_planned=len(pick), runs=[d.parent.name for d in kdirs], k=30, max_new_tokens=dict(s1=100, s2=100, tok=512),
               note="S1/S2/512 are separate random draws; the S1-S2 column is the sampling-noise reference for every S1-512 difference",
               sets=dict(s1_100=describe(s1), s2_100=describe(s2), tok_512=describe(tok)))
    # per-question accuracy and truncation, paired over questions
    per = lambda recs, f: np.array([np.mean([f(s) for s in r["samples"]]) for r in recs])
    res["paired_over_questions"] = {
        name: dict(tok_minus_s1=paired_q(per(tok, f), per(s1, f), rng), s2_minus_s1=paired_q(per(s2, f), per(s1, f), rng))
        for name, f in (("accuracy_original_grading", lambda s: s["correct"]), ("accuracy_corrected_grading_undetermined_as_wrong", lambda s: s["corr"] == 1),
                        ("corrected_grade_undetermined", lambda s: s["corr"] is None), ("cut_at_token_limit", lambda s: s["hit_max"]),
                        ("gold_blind_extraction_valid", lambda s: B.has_vec(s)))}
    # types
    res["types"] = {}
    for key in B.LABELS:
        M = {name: B.type_matrix(recs, "code", key) for name, recs in (("s1", s1), ("s2", s2), ("tok", tok))}
        block = {}
        for a, b in (("s1", "tok"), ("s1", "s2"), ("s2", "tok")):
            cmp_, diff = S2.compare(M[a], M[b], A.TYPES, rng)
            block[f"{a}_vs_{b}"] = dict(overall=cmp_["_overall"], per_type={t: {k: cmp_[t][k] for k in ("n_s1", "n_s2", "n_both", "kappa")} for t in A.TYPES})
        d1, d2 = (M["s1"] != M["tok"]).any(1).astype(float), (M["s1"] != M["s2"]).any(1).astype(float)
        block["change_rate_tok_minus_change_rate_s2"] = paired_q(d1, d2, rng)
        block["type_counts"] = {name: dict(zip(A.TYPES, m.sum(0).astype(int).tolist())) for name, m in M.items()}
        res["types"][B.LABEL_NAME[key]] = block
    # probes trained on the train split (layer and C as selected inside train for the S1 target)
    sel = json.loads((Path(tdir) / "results_t.json").read_text(encoding="utf-8"))["strict"]["variants"][VARIANT]["selection"]
    keep = D.keep[VARIANT]
    z = [np.load(f) for d in kdirs for f in X.chunks(d, "tok")]
    t_layers, t_rep_layers = z[0]["layers"].tolist(), z[0]["rep_layers"].tolist()
    Fu, Fo, Fr = (np.concatenate([a[k] for a in z]) for k in ("feats_u", "feats_o", "feats_rep"))
    n, K = len(tok), 30
    Yt = {lab: AX.label_matrix(tok, T.KEY[lab]) for lab in T.LABS}
    vu = np.array([[B.has_vec(s) for s in r["samples"]] for r in tok])
    vo = np.array([[s["span_o"] is not None and A.span_scores(s, "o") is not None for s in r["samples"]] for r in tok])
    zs = np.load(Path(tdir) / f"scores_t_{VARIANT}.npz")
    cells_tok, cells_s1 = {}, {}
    for ext in T.EXTS:
        Xt, layers, vt = D.train_x(ext)
        for lab in T.LABS:
            r = sel[f"{ext}|{lab}"]["s1"]
            idx = np.where(vt & D.dett[lab] & keep)[0]
            clf = LogisticRegression(C=r["C"], random_state=0).fit(Xt[idx, layers.index(r["layer"])].astype(np.float32), D.yt[lab][idx])
            if ext in T.UNI:
                Xk = Fr[:, :, T.UNI[ext], t_rep_layers.index(r["layer"])]
                ok = ~np.isnan(Xk[:, :, 0].astype(np.float32))
            elif ext == "original":
                Xk, ok = Fo, vo
            else:
                Xk, ok = Fu[:, :, t_layers.index(r["layer"])], vu
            sc = np.full((n, K), np.nan)
            sc[ok] = clf.decision_function(np.nan_to_num(Xk[ok].astype(np.float32)))
            for ev in T.LABS:
                cells_tok[T.cell(ext, lab, ev)] = (sc, Yt[ev])
                cells_s1[T.cell(ext, lab, ev)] = (zs[f"s|{ext}|{lab}"][qi].astype(float), D.Ys[ev][qi])
    res["probe"] = {}
    for name, cells, masks in (("tok_512", cells_tok, dict(original=vo, gold_blind=vu)), ("s1_100", cells_s1, dict(original=D.vso[qi], gold_blind=D.vsu[qi]))):
        block = {}
        for ext in T.EXTS:
            for ev in T.LABS:
                k = T.cell(ext, ev, ev)
                r = T.s_cells({k: cells[k]}, masks.get(ext, np.ones((n, K), bool)))
                block[k] = dict(n_answers=r["n_answers"], n_questions=r["n_questions"], **r.get("cells", {}).get(k, {}))
        res["probe"][name] = block
    res["probe"]["note"] = ("train-split probes (variant dedup; layer and C chosen inside train for the S1 target), each extraction on its own valid answers; "
                            "matched train and evaluation label. 100 questions: intervals are wide.")
    (kdir / "results_tok.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("sets", "paired_over_questions")}, indent=1))
    for lab, b in res["types"].items():
        print(lab, {k: (round(v["overall"]["any_type_differs"], 3), v["overall"]["any_type_differs_ci"]) for k, v in b.items() if "_vs_" in k})
    for name in ("tok_512", "s1_100"):
        print(name, {k: (round(v.get("pooled", np.nan), 3), round(v.get("within", np.nan), 3)) for k, v in res["probe"][name].items()})


if __name__ == "__main__":
    main()
