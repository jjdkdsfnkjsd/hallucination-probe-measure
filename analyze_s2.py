#!/usr/bin/env python
"""ORGAD-AUDIT, S2 (independent second set of 30 samples). Prereg amendment 2 (E2-B, first 200 questions) and
amendment 5 items 2-3 (exploratory extension).

  python analyze_s2.py results/<greedy>/out results/<s1>/out results/<extra>/out

The analysis set is the largest of the pre-fixed prefixes (200, 300, 450, 650 questions of s2_qids.json) that finished.
Writes results_s2.json into the extra directory and the preregistered E2-B block into results_ext.json of the s1 directory.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

import analyze as A
import analyze_ext as AX
import analyze_x as X
import analyze_bpr as B

SETS = [200, 300, 450, 650]
TOP = {"A": ["A"], "B": ["B1", "B2"], "C": ["C1", "C2"], "D": ["D"], "E": ["E1", "E2"]}
N_BOOT = 2000


def stats(samples, lab):
    tmp = [dict(correct=int(s[lab] == 1), exact_u=s["exact_u"], valid_u=int(bool(s["valid_u"]) and s[lab] is not None)) for s in samples]
    correct = sum(t["correct"] for t in tmp)
    ctr = A.clusters([t["exact_u"] for t in tmp if not t["correct"] and t["valid_u"]])
    largest = max(ctr.values()) if ctr else 0
    cats = np.array([correct] + list(ctr.values()) + [max(0, len(tmp) - correct - sum(1 for t in tmp if not t["correct"] and t["valid_u"]))], float)
    p = cats[cats > 0] / cats.sum()
    return dict(accuracy=correct / len(tmp), correct=correct, n_wrong_clusters=len(ctr), n_distinct=len(ctr) + (correct > 0),
                entropy=float(-(p * np.log(p)).sum()), top_wrong_share=largest / len(tmp), largest=largest)


def kappa(a, b):
    return np.nan if (a.min() == a.max() and b.min() == b.max()) else float(cohen_kappa_score(a, b))


def boot(fn, n, rng):
    v = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        try:
            v.append(fn(i))
        except Exception:
            v.append(np.nan)
    return A.ci(v)


def compare(Xm, Ym, names, rng):
    n = len(Xm)
    out = {}
    for i, t in enumerate(names):
        a, b = Xm[:, i], Ym[:, i]
        out[t] = dict(share_s1=float(a.mean()), share_s2=float(b.mean()), n_s1=int(a.sum()), n_s2=int(b.sum()), n_both=int((a & b).sum()),
                      agreement=float((a == b).mean()), kappa=kappa(a, b), kappa_ci=boot(lambda j: kappa(a[j], b[j]), n, rng),
                      kept_in_s2_given_s1=float((a & b).sum() / a.sum()) if a.sum() else None,
                      jaccard_of_question_sets=float((a & b).sum() / (a | b).sum()) if (a | b).sum() else None)
    inter, union = (Xm & Ym).sum(1), (Xm | Ym).sum(1)
    jac = np.where(union == 0, 1.0, inter / np.maximum(union, 1))
    diff = (Xm != Ym).any(1)
    typed = union > 0
    out["_overall"] = dict(mean_jaccard=float(jac.mean()), mean_jaccard_ci=boot(lambda j: jac[j].mean(), n, rng),
                           any_type_differs=float(diff.mean()), any_type_differs_ci=boot(lambda j: diff[j].mean(), n, rng),
                           questions_with_a_type_in_either_set=int(typed.sum()),
                           mean_jaccard_among_typed=float(jac[typed].mean()) if typed.any() else None,
                           any_type_differs_among_typed=float(diff[typed].mean()) if typed.any() else None)
    return out, diff


def label_of(row, names):
    on = [t for t, v in zip(names, row) if v]
    return "+".join(on) if on else "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("greedy")
    ap.add_argument("s1")
    ap.add_argument("extra")
    args = ap.parse_args()
    ex = Path(args.extra)
    s_recs = X.load_recs(args.s1, "s1")
    s2 = [json.loads(l) for f in sorted(ex.glob("s2_*.jsonl")) for l in open(f, encoding="utf-8")]
    AX.annotate(s_recs, True)
    AX.annotate(s2, True)
    order = json.loads((ex / "s2_qids.json").read_text())
    assert [r["qid"] for r in s2] == order[:len(s2)], "S2 records are not in the fixed order"
    done = len(s2)
    use = max([k for k in SETS if k <= done], default=0)
    res = dict(questions_finished=done, analysis_set=use, fixed_sets=SETS, k=30,
               note="questions finished beyond the analysis set are not used" if done > use else "")
    print(f"S2: {done} questions finished, analysis set = first {use}")
    if use == 0:
        (ex / "results_s2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        return
    by_q = {r["qid"]: r for r in s_recs}
    rng = np.random.default_rng(A.BOOT_SEED)
    # preregistered E2-B: first 200 questions, original grading, as defined in amendment 2
    if done >= 200:
        e2b = AX.e2b(s_recs, s2[:200])
        res["e2b_prereg_first_200"] = e2b
        p = Path(args.s1) / "results_ext.json"
        ext = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        ext["e2b"] = e2b
        p.write_text(json.dumps(ext, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    for n_set in [k for k in SETS if k <= use]:
        P1 = [by_q[r["qid"]] for r in s2[:n_set]]
        P2 = s2[:n_set]
        block = {}
        for lab in B.LABELS:
            L = B.LABEL_NAME[lab]
            S1 = [stats(r["samples"], lab) for r in P1]
            S2 = [stats(r["samples"], lab) for r in P2]
            corr = {}
            for k in ("accuracy", "n_wrong_clusters", "n_distinct", "entropy", "top_wrong_share"):
                a, b = np.array([s[k] for s in S1], float), np.array([s[k] for s in S2], float)
                corr[k] = dict(pearson=float(np.corrcoef(a, b)[0, 1]), pearson_ci=boot(lambda j: np.corrcoef(a[j], b[j])[0, 1], n_set, rng),
                               spearman=float(spearmanr(a, b)[0]), mean_s1=float(a.mean()), mean_s2=float(b.mean()),
                               mean_abs_diff=float(np.abs(a - b).mean()))
            block[f"stat_correlation|{L}"] = corr
            c1, c2 = np.array([s["correct"] for s in S1]), np.array([s["correct"] for s in S2])
            block[f"majority_label_flip|{L}"] = dict(share=float(((c1 >= 15) != (c2 >= 15)).mean()),
                                                     all_correct_in_s1=int((c1 == 30).sum()), of_which_all_correct_in_s2=int(((c1 == 30) & (c2 == 30)).sum()),
                                                     never_correct_in_s1=int((c1 == 0).sum()), of_which_never_correct_in_s2=int(((c1 == 0) & (c2 == 0)).sum()))
            for rule in ("code", "paper"):
                Xm = np.array([[B.types_of(r["samples"], rule, lab)[t] for t in A.TYPES] for r in P1], bool)
                Ym = np.array([[B.types_of(r["samples"], rule, lab)[t] for t in A.TYPES] for r in P2], bool)
                fine, diff = compare(Xm, Ym, A.TYPES, rng)
                Xt = np.column_stack([Xm[:, [A.TYPES.index(t) for t in ts]].any(1) for ts in TOP.values()])
                Yt = np.column_stack([Ym[:, [A.TYPES.index(t) for t in ts]].any(1) for ts in TOP.values()])
                top, diff_top = compare(Xt, Yt, list(TOP), rng)
                tr = Counter((label_of(a, A.TYPES), label_of(b, A.TYPES)) for a, b in zip(Xm, Ym))
                tr_top = Counter((label_of(a, list(TOP)), label_of(b, list(TOP))) for a, b in zip(Xt, Yt))
                entry = dict(fine=fine, top=top,
                             transitions=[dict(s1=a, s2=b, n=c) for (a, b), c in tr.most_common()],
                             transitions_top=[dict(s1=a, s2=b, n=c) for (a, b), c in tr_top.most_common()],
                             same_exact_type_set=float(np.mean([label_of(a, A.TYPES) == label_of(b, A.TYPES) for a, b in zip(Xm, Ym)])))
                if rule == "code":
                    # questions whose S1 counts lie within 2 of a threshold of the code definition (K = 30)
                    lg = np.array([s["largest"] for s in S1])
                    nw = np.array([s["n_wrong_clusters"] for s in S1])
                    near = (np.abs(c1 - 15) <= 2) | (c1 >= 28) | (c1 <= 2) | (np.abs(lg - 15) <= 2) | (np.abs(nw - 10) <= 2)
                    parts = {"correct count within 2 of 15": np.abs(c1 - 15) <= 2, "correct count 28-30": c1 >= 28, "correct count 0-2": c1 <= 2,
                             "largest wrong cluster within 2 of 15": np.abs(lg - 15) <= 2, "wrong clusters within 2 of 10": np.abs(nw - 10) <= 2}
                    d_ = diff.astype(float)
                    entry["near_threshold"] = dict(
                        n_near=int(near.sum()), n_far=int((~near).sum()),
                        any_type_differs_near=float(d_[near].mean()) if near.any() else None,
                        any_type_differs_far=float(d_[~near].mean()) if (~near).any() else None,
                        difference_ci=boot(lambda j: d_[j][near[j]].mean() - d_[j][~near[j]].mean(), n_set, rng),
                        by_threshold={k: dict(n=int(m.sum()), any_type_differs=float(d_[m].mean()) if m.any() else None) for k, m in parts.items()})
                block[f"{L}|{rule}"] = entry
                o = fine["_overall"]
                print(f"n={n_set} {L}|{rule}: Jaccard {o['mean_jaccard']:.3f}, any differs {o['any_type_differs']:.3f}, same set {entry['same_exact_type_set']:.3f}; "
                      + " ".join(f"{t} k={fine[t]['kappa']:.2f}" for t in A.TYPES if fine[t]["kappa"] == fine[t]["kappa"]))
        res[f"n{n_set}"] = block
    (ex / "results_s2.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("wrote", ex / "results_s2.json")


if __name__ == "__main__":
    main()
