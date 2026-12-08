#!/usr/bin/env python
"""ORGAD-AUDIT follow-up study, amendment 11: 100 additional validation answers from test questions never reviewed. POST-HOC.

  python make_g3_validation_add.py <greedy> <s1>

The 520 rows drawn under amendment 10 are kept unchanged (review_id 0-519). The new rows get review_id 520-619, group "repeated_new_extra".
One answer per question, from 100 different questions; questions with no answer in the existing sample are taken first.
Also writes the description of the selection bias of the never-reviewed questions (existing graders only; version 3 is not used for it).
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import analyze_ext as AX
import analyze_x as X
from grade_g2 import grade as grade2
from grade_g3 import grade3
from make_g3_validation import html

ROOT = Path(__file__).parent
OUT = ROOT / "g3_validation"
SEED, N_ADD = 20261209, 100


def load(name):
    return list(csv.DictReader(open(OUT / name, encoding="utf-8-sig")))


def write(name, R):
    with open(OUT / name, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(R[0]))
        w.writeheader()
        w.writerows(R)


def main():
    gdir, sdir = sys.argv[1:3]
    key, blind, frozen = load("validation_key.csv"), load("blind_phase1.csv"), load("frozen_grader_outputs_DO_NOT_OPEN_BEFORE_REVIEW.csv")
    if len(key) != 520:
        sys.exit("the additional sample was already drawn")
    dev = json.loads((OUT / "dev_questions.json").read_text(encoding="utf-8"))
    new_q = set(dev["test_split_other_questions"])
    s1 = X.load_recs(sdir, "s1")
    rng = np.random.default_rng(SEED)
    used = {(k["set"], int(k["qid"]), int(k["sample"])) for k in key}
    q_in_sample = Counter(int(k["qid"]) for k in key if k["set"] in ("s1", "s2") and int(k["qid"]) in new_q)
    q_in_66 = Counter(int(k["qid"]) for k in key if k["stratum"] == "repeated generation, question never reviewed")
    recs = [r for r in s1 if r["qid"] in new_q]
    fresh = [r for r in recs if r["qid"] not in q_in_sample]
    other = [r for r in recs if r["qid"] in q_in_sample]
    order = [fresh[i] for i in rng.permutation(len(fresh))] + sorted([other[i] for i in rng.permutation(len(other))], key=lambda r: q_in_sample[r["qid"]])
    items = [dict(id=int(b["review_id"]), q=b["question"], a=b["full_answer"], cut=b["answer_was_cut_at_token_limit"] == "yes") for b in blind]
    add = []
    for r in order[:N_ADD]:
        ks = [k for k in range(len(r["samples"])) if ("s1", r["qid"], k) not in used]
        add.append((r, int(rng.choice(ks))))
    for j in rng.permutation(len(add)):
        r, k = add[j]
        rid, s = len(key), r["samples"][k]
        text = s["text"].replace("</s>", "")
        l3, a = grade3(s["text"], r["question"], r["label"], s["hit_max"])
        l2, b = grade2(s["text"], r["question"], r["label"], s["hit_max"])
        key.append(dict(review_id=rid, group="repeated_new_extra", stratum="repeated generation, question never reviewed (additional 100)", set="s1", qid=r["qid"], sample=k,
                        gold=r["label"], cut_at_token_limit=int(bool(s["hit_max"]))))
        blind.append(dict(review_id=rid, question=r["question"].strip(), full_answer=text, answer_was_cut_at_token_limit="yes" if s["hit_max"] else "no",
                          status="", final_answer="", location="", note=""))
        frozen.append(dict(review_id=rid, G3_label="undetermined" if l3 is None else l3, G3_status=a["status"], G3_value="" if a["value"] is None else a["value"], G3_unit=a["unit"] or "",
                           G3_percent=int(a["pct"]), G3_kind=a["kind"] or "", G3_rule=a["rule"], G3_statement=a["statement"], G3_comparison=a["compare"],
                           G2_label="undetermined" if l2 is None else l2, G2_value="" if b["value"] is None else b["value"], G0_label=int(s["correct"])))
        items.append(dict(id=rid, q=r["question"].strip(), a=text, cut=bool(s["hit_max"])))
    write("validation_key.csv", key)
    write("blind_phase1.csv", blind)
    write("frozen_grader_outputs_DO_NOT_OPEN_BEFORE_REVIEW.csv", frozen)
    (OUT / "review_phase1.html").write_text(html(items, 1, "ORGAD 채점 검증: 1단계 (최종 답 읽기, 정답 숨김)"), encoding="utf-8")
    # question overlap in the never-reviewed set of 66 + 100
    q166 = Counter(int(k["qid"]) for k in key if k["stratum"].startswith("repeated generation, question never reviewed"))
    # selection bias of the never-reviewed questions, described with the existing graders (original grader, alternative grader version 1)
    AX.annotate(s1, True)
    g = {r["qid"]: r for r in X.load_recs(gdir, "greedy")}
    AX.annotate(list(g.values()), False)

    def desc(qs):
        S = [s for r in s1 if r["qid"] in qs for s in r["samples"]]
        G = [g[q]["samples"][0] for q in qs]
        return dict(questions=len(qs), answers=len(S),
                    original_grader_correct_share=float(np.mean([s["correct"] for s in S])),
                    version1_determined_share=float(np.mean([s["corr"] is not None for s in S])),
                    version1_correct_share_of_all=float(np.mean([s["corr"] == 1 for s in S])),
                    original_and_version1_disagree_share=float(np.mean([s["corr"] is not None and s["corr"] != s["correct"] for s in S])),
                    cut_share=float(np.mean([bool(s["hit_max"]) for s in S])), mean_tokens=float(np.mean([s["n_tokens"] for s in S])),
                    single_generation_original_and_version1_disagree_share=float(np.mean([x["corr"] is None or x["corr"] != x["correct"] for x in G])),
                    single_generation_cut_share=float(np.mean([bool(x["hit_max"]) for x in G])))
    info = dict(seed=SEED, added=N_ADD, questions_never_reviewed=len(new_q), added_from_questions_without_any_answer_in_the_first_sample=min(N_ADD, len(fresh)),
                added_from_questions_already_in_the_first_sample=max(0, N_ADD - len(fresh)),
                never_reviewed_set_66_plus_100=dict(answers=sum(q166.values()), questions=len(q166), answers_per_question=dict(sorted(Counter(q166.values()).items())),
                                                    questions_shared_between_the_66_and_the_100=len(set(q_in_66) & {r["qid"] for r, _ in add})),
                cut_share_added=float(np.mean([int(k["cut_at_token_limit"]) for k in key if k["group"] == "repeated_new_extra"])),
                selection_bias=dict(note="first repeated-generation set; existing graders only", questions_never_reviewed=desc(new_q),
                                    development_questions=desc(set(dev["test_split_development_questions"])), all_test_questions=desc({r["qid"] for r in s1})))
    (OUT / "sample_info_add.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
