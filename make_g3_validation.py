#!/usr/bin/env python
"""ORGAD-AUDIT follow-up study: independent validation sample and blind review material for alternative grader version 3 (grade_g3.py). POST-HOC.

  python make_g3_validation.py <greedy> <s1> <extra with s2> <train run>

Development data  = every answer or question shown in an earlier review or audit file (listed in g3_validation/dev_questions.json).
Validation sample = drawn here with a fixed seed from answers never reviewed:
  single   200 answers  greedy answers of train-split questions (other questions than the test split; one answer per question)
  repeated 240 answers  first repeated-generation set (S1), answers never reviewed; stratified by whether the question is a development question
  diagnostic 80 answers hard cases picked by grader behaviour among unreviewed answers; NEVER used for the pass criterion
The reviewer sees question + answer only. Grader outputs of the frozen grade_g3.py go to a separate file the reviewer does not open.
"""
import csv
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

import analyze_x as X
from grade_g2 import grade as grade2
from grade_g3 import grade3

ROOT = Path(__file__).parent
OUT = ROOT / "g3_validation"
SEED = 20261208
N_SINGLE, N_REPEATED, N_DIAG = 200, 240, 80


def dev_sets():
    test_q, train_q, answers = set(), set(), set()
    for f in sorted(glob.glob(str(ROOT / "g2_audit" / "*.csv")) + glob.glob(str(ROOT / "label_audit" / "*.csv")) + glob.glob(str(ROOT / "results" / "*" / "out" / "label_review*.csv"))):
        if "greedy_all_three_gradings" in f:           # a table of all 650 greedy answers and labels; its rows were not read one by one
            continue
        R = list(csv.DictReader(open(f, encoding="utf-8-sig")))
        if not R or "qid" not in R[0]:
            continue
        for x in R:
            st = (x.get("set") or x.get("split") or "").lower()
            if "train" in st:
                train_q.add(int(x["qid"]))
            else:
                test_q.add(int(x["qid"]))
            if "sample" in x and x.get("set") in ("s1", "s2", "tok512", "greedy_test"):
                answers.add((x["set"], int(x["qid"]), int(x["sample"])))
    test_q |= {7, 36, 629, 178, 492}
    for f in ("RULE_DECISIONS.md", "q7_q36_all_answers.md", "NUMCMP_AUDIT.md"):
        test_q |= {int(m) for m in re.findall(r"문항 (\d+)", (ROOT / "g2_audit" / f).read_text(encoding="utf-8"))}
    return test_q, train_q, answers


def html(items, phase, title):
    tpl = (ROOT / "g3_validation_review_template.html").read_text(encoding="utf-8")
    return tpl.replace("/*ITEMS*/[]", json.dumps(items, ensure_ascii=False)).replace("/*PHASE*/1", str(phase)).replace("__TITLE__", title)


def main():
    gdir, sdir, ex, tdir = sys.argv[1:5]
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    test_q, train_q, seen = dev_sets()
    s1, s2, train = X.load_recs(sdir, "s1"), X.load_recs(ex, "s2"), X.load_recs(tdir, "train")
    all_test = sorted(r["qid"] for r in s1)
    (OUT / "dev_questions.json").write_text(json.dumps(dict(
        note="Questions whose answers were shown in an earlier review or audit. grade_g3.py was written looking only at answers of these questions.",
        test_split_development_questions=sorted(test_q), test_split_other_questions=sorted(set(all_test) - test_q),
        train_split_development_questions=sorted(train_q), reviewed_answers=len(seen)), indent=1), encoding="utf-8")
    pool = []                                             # (set, stratum, rec, sample index)
    single = [("train_greedy", "single generation, train-split question", r, 0) for r in train if r["qid"] not in train_q]
    rep_dev = [("s1", "repeated generation, development question", r, k) for r in s1 if r["qid"] in test_q for k in range(len(r["samples"])) if ("s1", r["qid"], k) not in seen]
    rep_new = [("s1", "repeated generation, question never reviewed", r, k) for r in s1 if r["qid"] not in test_q for k in range(len(r["samples"]))]
    n_dev = round(N_REPEATED * len(rep_dev) / (len(rep_dev) + len(rep_new)))
    pick = dict(single=[single[i] for i in rng.choice(len(single), N_SINGLE, replace=False)],
                repeated=[rep_dev[i] for i in rng.choice(len(rep_dev), n_dev, replace=False)] + [rep_new[i] for i in rng.choice(len(rep_new), N_REPEATED - n_dev, replace=False)])
    chosen = {(s, r["qid"], k) for v in pick.values() for s, _, r, k in v}
    # diagnostic set: unreviewed answers, outside the random samples, where the graders behave in a way that is hard to get right
    cand = {}
    rest = [x for x in single if (x[0], x[2]["qid"], 0) not in chosen] + [x for x in rep_new if (x[0], x[2]["qid"], x[3]) not in chosen] \
        + [("s2", "repeated generation (second set), question never reviewed", r, k) for r in s2 if r["qid"] not in test_q for k in range(len(r["samples"]))]
    for it in rest:
        s = it[2]["samples"][it[3]]
        l3, a = grade3(s["text"], it[2]["question"], it[2]["label"], s["hit_max"])
        _, b = grade2(s["text"], it[2]["question"], it[2]["label"], s["hit_max"])
        v2, v3 = b["value"], a["value"]
        if a["status"] == "AMBIGUOUS":
            c = "version 3 says ambiguous"
        elif s["hit_max"] and v3 is not None:
            c = "cut answer, version 3 gives a value"
        elif (v2 is None) != (v3 is None) or (v2 is not None and abs(v2 - v3) > 0.005):
            c = "versions 2 and 3 extract different values"
        elif "answer stated first" in a["rule"] or "several numbers" in a["rule"]:
            c = "version 3 used a low-certainty rule"
        else:
            continue
        cand.setdefault(c, []).append(it)
    diag = []
    for c in sorted(cand):
        idx = rng.choice(len(cand[c]), min(N_DIAG // 4, len(cand[c])), replace=False)
        diag += [(s, f"diagnostic: {c}", r, k) for s, _, r, k in (cand[c][i] for i in idx)]
    pick["diagnostic"] = diag
    rows = [(grp, *it) for grp, v in pick.items() for it in v]
    order = rng.permutation(len(rows))
    key, blind, frozen, items = [], [], [], []
    for rid, j in enumerate(order):
        grp, st, stratum, r, k = rows[j]
        s = r["samples"][k]
        text = s["text"].replace("</s>", "")
        l3, a = grade3(s["text"], r["question"], r["label"], s["hit_max"])
        l2, b = grade2(s["text"], r["question"], r["label"], s["hit_max"])
        key.append(dict(review_id=rid, group=grp, stratum=stratum, set=st, qid=r["qid"], sample=k, gold=r["label"], cut_at_token_limit=int(bool(s["hit_max"]))))
        blind.append(dict(review_id=rid, question=r["question"].strip(), full_answer=text, answer_was_cut_at_token_limit="yes" if s["hit_max"] else "no",
                          status="", final_answer="", location="", note=""))
        frozen.append(dict(review_id=rid, G3_label="undetermined" if l3 is None else l3, G3_status=a["status"], G3_value="" if a["value"] is None else a["value"], G3_unit=a["unit"] or "",
                           G3_percent=int(a["pct"]), G3_kind=a["kind"] or "", G3_rule=a["rule"], G3_statement=a["statement"], G3_comparison=a["compare"],
                           G2_label="undetermined" if l2 is None else l2, G2_value="" if b["value"] is None else b["value"], G0_label=int(s["correct"])))
        items.append(dict(id=rid, q=r["question"].strip(), a=text, cut=bool(s["hit_max"])))

    def write(name, R):
        with open(OUT / name, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(R[0]))
            w.writeheader()
            w.writerows(R)
    write("validation_key.csv", key)
    write("blind_phase1.csv", blind)
    write("frozen_grader_outputs_DO_NOT_OPEN_BEFORE_REVIEW.csv", frozen)
    (OUT / "review_phase1.html").write_text(html(items, 1, "ORGAD 채점 검증: 1단계 (최종 답 읽기, 정답 숨김)"), encoding="utf-8")
    sha = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in ("grade_g3.py", "grade_g2.py", "numparse.py")}
    from collections import Counter
    info = dict(seed=SEED, sizes={g: len(v) for g, v in pick.items()}, strata=dict(Counter(k["stratum"] for k in key)),
                pools=dict(single=len(single), repeated_development_question=len(rep_dev), repeated_question_never_reviewed=len(rep_new),
                           diagnostic_candidates={c: len(v) for c, v in cand.items()}),
                development=dict(test_questions=len(test_q), test_questions_never_reviewed=len(set(all_test) - test_q), train_questions=len(train_q), reviewed_answers=len(seen)),
                cut_share={g: float(np.mean([k["cut_at_token_limit"] for k in key if k["group"] == g])) for g in pick},
                questions_in_sample={g: len({k["qid"] for k in key if k["group"] == g}) for g in pick}, sha256=sha)
    (OUT / "sample_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "sha256"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
