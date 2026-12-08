#!/usr/bin/env python
"""ORGAD-AUDIT, amendment 9: descriptive sensitivity of G1 / G2 labels to the numeric comparison. POST-HOC.

  python analyze_strict.py <greedy> <s1> <extra with s2> <train run> <tok run 1> <tok run 2>

reported = numparse.same_number (|x - gold| < 0.005, or equal after rounding to the gold's decimals); strict = |x - gold| < 0.005 only.
Neither is a test of mathematical equivalence (units, percent/fraction, equivalent expressions are not handled by either).
No grader is changed and no new grader is defined: the value each grader extracts is the stored one, only the comparison differs.
Writes g2_audit/strict_sensitivity.json and g2_audit/strict_questions.csv.
"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import analyze as A
import analyze_bpr as B
import analyze_ext as AX
import analyze_x as X
from grade_g2 import grade

OUT = Path(__file__).parent / "g2_audit"
ROUND_ASK = re.compile(r"(?i)\bround(ed|ing)?\s+(to|up|down|off|your|the answer)\b|\bnearest\b|\bapproximate(ly)?\b|\bestimate\b|\babout how\b|\bto the closest\b")  # first version matched 'round trip' and 'first round'; corrected after looking at the 4 flagged questions
LABELS = dict(G1=("corr", "corr_strict"), G2=("g2", "g2_strict"))


def strict(v, gold):
    return None if v is None else int(abs(v - gold) < 0.005)


def add_g2(recs):
    for r in recs:
        for s in r["samples"]:
            lab, info = grade(s["text"], r["question"], r["label"], s["hit_max"])
            s["g2"], s["g2_value"], s["g2_strict"] = lab, info["value"], strict(info["value"], r["label"])


def rates(recs, key):
    S = [s for r in recs for s in r["samples"]]
    n, det, cor = len(S), sum(s[key] is not None for s in S), sum(s[key] == 1 for s in S)
    return dict(answers=n, correct=cor, wrong=det - cor, undetermined=n - det, correct_share_of_all_answers=cor / n,
                accuracy_among_determined=cor / max(1, det), coverage=det / n, undetermined_rate=1 - det / n)


def per_question(recs, a, b):
    ca = np.array([sum(s[a] == 1 for s in r["samples"]) for r in recs])
    cb = np.array([sum(s[b] == 1 for s in r["samples"]) for r in recs])
    d = ca - cb
    k = len(recs[0]["samples"])
    out = dict(questions=len(recs), questions_with_a_changed_count=int((d != 0).sum()), change_distribution={str(int(v)): int(c) for v, c in sorted(Counter(d[d != 0].tolist()).items())},
               majority_label_flips=int(((ca >= k / 2) != (cb >= k / 2)).sum()), some_correct_to_none_correct=int(((ca > 0) & (cb == 0)).sum()),
               all_correct_to_not_all=int(((ca == k) & (cb < k)).sum()), mean_correct_count_reported=float(ca.mean()), mean_correct_count_strict=float(cb.mean()))
    types = {}
    for rule in ("code", "paper"):
        Ma, Mb = B.type_matrix(recs, rule, a), B.type_matrix(recs, rule, b)
        types[rule] = dict(count_reported=dict(zip(A.TYPES, Ma.sum(0).tolist())), count_strict=dict(zip(A.TYPES, Mb.sum(0).tolist())),
                           questions_changed_per_type=dict(zip(A.TYPES, (Ma != Mb).sum(0).tolist())),
                           questions_with_any_type_change=int((Ma != Mb).any(1).sum()),
                           changed_qids=[recs[i]["qid"] for i in np.where((Ma != Mb).any(1))[0]])
    out["types"] = types
    return out, ca, cb


def main():
    gdir, sdir, ex, tdir = sys.argv[1:5]
    kdirs = [Path(p) for p in sys.argv[5:]]
    sets = dict(greedy_test=(X.load_recs(gdir, "greedy"), False), train_greedy=(X.load_recs(tdir, "train"), False), s1=(X.load_recs(sdir, "s1"), True),
                s2=(X.load_recs(ex, "s2"), True), tok512=([r for d in kdirs for r in X.load_recs(d, "tok")], True))
    res = dict(note="reported = numparse.same_number; strict = |x - gold| < 0.005. Neither is a test of mathematical equivalence.", rates={}, per_question={}, questions={})
    rows = {}
    for name, (recs, fl) in sets.items():
        AX.annotate(recs, fl)
        add_g2(recs)
        res["rates"][name] = dict(G0=rates(recs, "correct"), **{f"{g}_{w}": rates(recs, k) for g, ks in LABELS.items() for w, k in zip(("reported", "strict"), ks)})
        for r in recs:
            for g, (a, b) in LABELS.items():
                vk = "final_value" if g == "G1" else "g2_value"
                fb = [s for s in r["samples"] if s[a] == 1 and s[b] == 0]
                if fb:
                    row = rows.setdefault(r["qid"] if name != "train_greedy" else f"train:{r['qid']}", dict(
                        qid=r["qid"], split="train" if name == "train_greedy" else "test", gold=r["label"], question_asks_for_rounding=int(bool(ROUND_ASK.search(r["question"]))),
                        question=r["question"].strip()))
                    row[f"{name}_{g}_fallback_answers"] = len(fb)
                    row[f"{name}_{g}_values"] = "; ".join(f"{v:g} x{c}" for v, c in Counter(s[vk] for s in fb).most_common())
        print(name, {k: (v["correct"], v["undetermined"], round(v["accuracy_among_determined"], 4)) for k, v in res["rates"][name].items()}, flush=True)
    counts = {}
    for name in ("s1", "s2", "tok512"):
        recs = sets[name][0]
        if name == "tok512":                                   # two runs of the same 100 questions: per-run records
            continue
        res["per_question"][name] = {}
        for g, (a, b) in LABELS.items():
            pq, ca, cb = per_question(recs, a, b)
            res["per_question"][name][g] = pq
            counts[(name, g)] = (ca, cb)
            print(name, g, {k: v for k, v in pq.items() if k != "types"}, {r: (t["questions_with_any_type_change"], t["questions_changed_per_type"]) for r, t in pq["types"].items()}, flush=True)
    # questions that ask for rounding
    test = sets["s1"][0]
    ask = [r["qid"] for r in test if ROUND_ASK.search(r["question"])]
    fbq = sorted({v["qid"] for k, v in rows.items() if v["split"] == "test"})
    res["rounding"] = dict(pattern=ROUND_ASK.pattern, test_questions_that_ask_for_rounding=len(ask), qids=ask,
                           test_questions_with_a_fallback_label=len(fbq),
                           of_them_ask_for_rounding=sum(q in ask for q in fbq),
                           fallback_labels_s1={g: dict(total=sum(v.get(f"s1_{g}_fallback_answers", 0) for v in rows.values() if v["split"] == "test"),
                                                       in_questions_that_ask_for_rounding=sum(v.get(f"s1_{g}_fallback_answers", 0) for v in rows.values()
                                                                                              if v["split"] == "test" and v["question_asks_for_rounding"])) for g in LABELS})
    # the two questions with 29 and 17 fallback labels
    by = {n: {r["qid"]: r for r in sets[n][0]} for n in ("greedy_test", "s1", "s2")}
    for qid in (629, 178):
        d = dict(question=by["s1"][qid]["question"].strip(), gold=by["s1"][qid]["label"], asks_for_rounding=bool(ROUND_ASK.search(by["s1"][qid]["question"])))
        for n in ("greedy_test", "s1", "s2"):
            r = by[n][qid]
            d[n] = dict(answers=len(r["samples"]), G0=sum(s["correct"] for s in r["samples"]),
                        **{f"{g}_{w}": dict(correct=sum(s[k] == 1 for s in r["samples"]), wrong=sum(s[k] == 0 for s in r["samples"]), undetermined=sum(s[k] is None for s in r["samples"]))
                           for g, ks in LABELS.items() for w, k in zip(("reported", "strict"), ks)},
                        G1_values=dict(Counter(f"{s['final_value']:g}" if s["final_value"] is not None else "none" for s in r["samples"]).most_common(6)),
                        G2_values=dict(Counter(f"{s['g2_value']:g}" if s["g2_value"] is not None else "none" for s in r["samples"]).most_common(6)))
            if n != "greedy_test":
                d[n]["types"] = {f"{g}|{rule}": dict(reported=[t for t in A.TYPES if B.types_of(r["samples"], rule, a)[t]], strict=[t for t in A.TYPES if B.types_of(r["samples"], rule, b)[t]])
                                 for g, (a, b) in LABELS.items() for rule in ("code", "paper")}
        d["example_answer_s1"] = next(s["text"].replace("</s>", "") for s in by["s1"][qid]["samples"] if s["corr"] == 1 and s["corr_strict"] == 0)
        res["questions"][str(qid)] = d
        print(qid, json.dumps({k: v for k, v in d.items() if k not in ("question",)}, ensure_ascii=False)[:1500], flush=True)
    print(json.dumps(res["rounding"])[:600])
    (OUT / "strict_sensitivity.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    cols = ["qid", "split", "gold", "question_asks_for_rounding"] + sorted({k for v in rows.values() for k in v if k not in ("qid", "split", "gold", "question_asks_for_rounding", "question")}) + ["question"]
    with open(OUT / "strict_questions.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(sorted(rows.values(), key=lambda v: (v["split"], -v.get("s1_G1_fallback_answers", 0), v["qid"])))


if __name__ == "__main__":
    main()
