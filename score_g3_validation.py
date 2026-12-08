#!/usr/bin/env python
"""ORGAD-AUDIT follow-up study: scoring of the human review of the frozen validation sample for alternative grader version 3. POST-HOC.
Written and committed BEFORE any human review exists. Criteria: g3_validation/PROTOCOL.md.

  python score_g3_validation.py phase2 <phase 1 csv>                      -> g3_validation/blind_phase2.csv, review_phase2.html (gold shown, grader outputs hidden)
  python score_g3_validation.py score  <phase 1 csv> <phase 2 csv> [--first N] [--tag NAME]
                                                                           -> g3_validation/results_<tag>.json, scored_<tag>.csv

--first N: use only the first N answers of each random set in review order (any prefix of the order is a simple random sample).
N must be chosen before this script is run on the data (PROTOCOL.md, section 6).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from grade_g3 import nums3

OUT = Path(__file__).parent / "g3_validation"
N_BOOT, SEED = 2000, 20261208
THRESH = dict(extraction_agreement=0.90, judgement_agreement_three_way=0.90, grader_gives_a_value_when_the_reviewer_does=0.90)


def load(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def human_value(row):
    """Value of the reviewer's final answer as written ("12", "$3.50", "1/2", "25%", "1 hour 30 minutes"). None if no final answer."""
    if row.get("status", "").strip().upper() != "ANSWER":
        return None
    t = [x for x in nums3(row.get("final_answer", ""), words=True, allow_one=True) if x["kind"] != "clock"]
    return t[0]["value"] if t else None


def phase2(p1):
    K = {x["review_id"]: x for x in load(OUT / "validation_key.csv")}
    B = {x["review_id"]: x for x in load(OUT / "blind_phase1.csv")}
    rows, items = [], []
    for x in load(p1):
        k, b = K[x["review_id"]], B[x["review_id"]]
        rows.append(dict(review_id=x["review_id"], question=b["question"], full_answer=b["full_answer"], answer_was_cut_at_token_limit=b["answer_was_cut_at_token_limit"],
                         phase1_status=x.get("status", ""), phase1_final_answer=x.get("final_answer", ""), gold=k["gold"], judgement="", basis="", rounding_note=""))
        items.append(dict(id=int(x["review_id"]), q=b["question"], a=b["full_answer"], cut=b["answer_was_cut_at_token_limit"] == "yes", gold=f"{float(k['gold']):g}",
                          p1_status=x.get("status", ""), p1_final=x.get("final_answer", ""), p1_note=x.get("note", "")))
    with open(OUT / "blind_phase2.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tpl = (Path(__file__).parent / "g3_validation_review_template.html").read_text(encoding="utf-8")
    (OUT / "review_phase2.html").write_text(tpl.replace("/*ITEMS*/[]", json.dumps(items, ensure_ascii=False)).replace("/*PHASE*/1", "2")
                                            .replace("__TITLE__", "ORGAD 채점 검증: 2단계 (정오답 판정, 정답 공개)"), encoding="utf-8")
    print("wrote blind_phase2.csv and review_phase2.html:", len(rows), "answers")


def boot(q, fn, rng):
    """Percentile CI, resampling questions (answers of one question stay together)."""
    qs = sorted(set(q))
    idx = {a: np.where(np.array(q) == a)[0] for a in qs}
    vals = []
    for _ in range(N_BOOT):
        pick = np.concatenate([idx[a] for a in rng.choice(qs, len(qs), replace=True)])
        v = fn(pick)
        if v is not None:
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def metrics(R, rng):
    q = [x["qid"] for x in R]
    A = {k: np.array([x[k] for x in R], dtype=object) for k in ("ext_ok", "h_lab", "g3_lab", "g2_lab", "g0_lab", "h_has", "g3_has", "g2_ext_ok")}

    def rate(num, den=None):
        def f(ix):
            d = np.ones(len(ix), bool) if den is None else den[ix].astype(bool)
            return float(num[ix][d].astype(float).mean()) if d.sum() else None
        return f

    def stat(num, den=None):
        f = rate(num, den)
        ix = np.arange(len(R))
        n = len(R) if den is None else int(den.astype(bool).sum())
        return dict(value=f(ix), ci95=boot(q, f, rng), n=n)
    code = {"correct": "1", "wrong": "0", "undetermined": "undetermined"}
    hl, gl = np.array([code[h] for h in A["h_lab"]], dtype=object), A["g3_lab"]
    both = (hl != "undetermined") & (gl != "undetermined")
    out = dict(
        answers=len(R), questions=len(set(q)),
        extraction_agreement=stat(A["ext_ok"]),
        judgement_agreement_three_way=stat(hl == gl),
        grader_gives_a_value_when_the_reviewer_does=stat(A["g3_has"], A["h_has"]),
        reviewer_correct_graded_wrong=stat(gl == "0", hl == "1"),
        reviewer_correct_graded_undetermined=stat(gl == "undetermined", hl == "1"),
        reviewer_wrong_graded_correct=stat(gl == "1", hl == "0"),
        reviewer_wrong_graded_undetermined=stat(gl == "undetermined", hl == "0"),
        reviewer_undetermined_graded_correct_or_wrong=stat(gl != "undetermined", hl == "undetermined"),
        determinable_rate_grader=stat(gl != "undetermined"),
        determinable_rate_reviewer=stat(hl != "undetermined"),
        accuracy_where_both_determined=stat(hl == gl, both),
        comparison=dict(version2_extraction_agreement=stat(A["g2_ext_ok"]),
                        version2_judgement_agreement_three_way=stat(hl == A["g2_lab"]),
                        original_grader_judgement_agreement_three_way=stat(hl == np.array([str(g) for g in A["g0_lab"]], dtype=object))))
    return out


def score(p1, p2, first, tag):
    K = {x["review_id"]: x for x in load(OUT / "validation_key.csv")}
    G = {x["review_id"]: x for x in load(OUT / "frozen_grader_outputs_DO_NOT_OPEN_BEFORE_REVIEW.csv")}
    P1 = {x["review_id"]: x for x in load(p1)}
    P2 = {x["review_id"]: x for x in load(p2)}
    rng = np.random.default_rng(SEED)
    rows, seen = [], {}
    for rid in sorted(K, key=int):
        k, g = K[rid], G[rid]
        if rid not in P1 or not P1[rid].get("status", "").strip():
            continue
        grp = k["group"]
        seen[grp] = seen.get(grp, 0) + 1
        if first and grp in ("single", "repeated") and seen[grp] > first:
            continue
        hv = human_value(P1[rid])
        gv = None if g["G3_value"] == "" or g["G3_kind"] == "clock" else float(g["G3_value"])
        g2v = None if g["G2_value"] == "" else float(g["G2_value"])
        hj = (P2.get(rid, {}).get("judgement", "") or "").strip().lower()
        if hv is None and not hj:
            hj = "undetermined"
        same = lambda a, b: (a is None and b is None) or (a is not None and b is not None and abs(a - b) < 0.005)
        g3_lab = {"1": "1", "0": "0"}.get(g["G3_label"], "undetermined")
        rows.append(dict(review_id=rid, group=grp, stratum=k["stratum"], qid=k["set"] + ":" + k["qid"], cut=k["cut_at_token_limit"], gold=k["gold"],
                         reviewer_status=P1[rid]["status"].strip().upper(), reviewer_final_answer=P1[rid].get("final_answer", ""), reviewer_value="" if hv is None else hv,
                         reviewer_judgement=hj, G3_status=g["G3_status"], G3_value=g["G3_value"], G3_label=g["G3_label"], G3_rule=g["G3_rule"], G3_comparison=g["G3_comparison"],
                         ext_ok=int(same(hv, gv)), g2_ext_ok=int(same(hv, g2v)), h_lab=hj, g3_lab=g3_lab,
                         g2_lab={"1": "1", "0": "0"}.get(g["G2_label"], "undetermined"), g0_lab=g["G0_label"], h_has=int(hv is not None), g3_has=int(gv is not None)))
    missing = [r["review_id"] for r in rows if r["h_lab"] not in ("correct", "wrong", "undetermined")]
    if missing:
        sys.exit(f"phase 2 judgement missing for {len(missing)} answers, e.g. review_id {missing[:10]}")
    res = dict(reviewer="human", first=first, thresholds=THRESH, groups={},
               note="Criterion sets (amendment 11): single, repeated, and the answers of questions never reviewed (66 of the first sample + 100 added). "
                    "The 100 added answers are not part of 'repeated'. diagnostic is a hard-case set and is never used for the criterion.")
    for name, sel in (("single", lambda r: r["group"] == "single"), ("repeated", lambda r: r["group"] == "repeated"),
                      ("repeated, questions never reviewed (66 + additional 100)", lambda r: r["stratum"].startswith("repeated generation, question never reviewed")),
                      ("repeated, question never reviewed (the 66 of the first sample)", lambda r: r["stratum"] == "repeated generation, question never reviewed"),
                      ("repeated, question never reviewed (additional 100)", lambda r: r["group"] == "repeated_new_extra"),
                      ("repeated, development question", lambda r: r["stratum"] == "repeated generation, development question"),
                      ("single, complete answers", lambda r: r["group"] == "single" and r["cut"] == "0"), ("single, cut answers", lambda r: r["group"] == "single" and r["cut"] == "1"),
                      ("repeated, complete answers", lambda r: r["group"] == "repeated" and r["cut"] == "0"), ("repeated, cut answers", lambda r: r["group"] == "repeated" and r["cut"] == "1"),
                      ("diagnostic (not part of the criterion)", lambda r: r["group"] == "diagnostic")):
        R = [r for r in rows if sel(r)]
        if R:
            res["groups"][name] = metrics(R, rng)
    crit = {}
    for s in ("single", "repeated", "repeated, questions never reviewed (66 + additional 100)"):
        m = res["groups"].get(s)
        crit[s] = None if m is None else {k: dict(value=m[k]["value"], threshold=t, met=bool(m[k]["value"] >= t), ci95_lower_bound_at_least_threshold=bool(m[k]["ci95"] and m[k]["ci95"][0] >= t))
                                          for k, t in THRESH.items()}
    res["criterion"] = crit
    res["passed"] = bool(all(c is not None and all(v["met"] for v in c.values()) for c in crit.values()))
    (OUT / f"results_{tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(OUT / f"scored_{tag}.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for s, m in res["groups"].items():
        print(f"{s:42s} n={m['answers']:3d} extraction {m['extraction_agreement']['value']:.3f} {m['extraction_agreement']['ci95']}  judgement {m['judgement_agreement_three_way']['value']:.3f}"
              f"  value-when-reviewer-does {m['grader_gives_a_value_when_the_reviewer_does']['value']}")
    print("criterion:", json.dumps(crit, indent=1), "\nPASSED" if res["passed"] else "\nNOT PASSED")


if __name__ == "__main__":
    a = sys.argv[1:]
    first = int(a[a.index("--first") + 1]) if "--first" in a else None
    tag = a[a.index("--tag") + 1] if "--tag" in a else "human"
    if a[0] == "phase2":
        phase2(a[1])
    else:
        score(a[1], a[2], first, tag)
