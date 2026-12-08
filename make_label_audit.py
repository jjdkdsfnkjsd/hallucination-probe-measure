#!/usr/bin/env python
"""ORGAD-AUDIT, amendment 6 addendum item 6: material for auditing the corrected labels. CPU only.

  python make_label_audit.py results/<greedy>/out results/<s1>/out

Writes label_audit/:
  greedy_disagreements.csv         every greedy test answer where the original and the corrected label differ, with both labels
  greedy_blind.csv                 the same answers mixed with 60 random agreements, shuffled, labels and extraction hidden
  greedy_blind_key.csv             row id -> qid and the hidden columns (do not open before the review is finished)
  s1_stratified_sample.csv         stratified random sample of S1 answers (original label x corrected label / undetermined)
  s1_blind.csv, s1_blind_key.csv   blind version and key
  label_audit_summary.json         counts, and a diagnostic of the first-line rule of the corrected label on S1

The corrected label is an automatic rule. Earlier re-grading was done by a Claude subagent (model review), not by a person.
The human_label column is empty: no human review has been done.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import analyze_ext as AX
import analyze_x as X
from numparse import last_number

OUT = Path(__file__).parent / "label_audit"
SEED = 20261207
PER_STRATUM = 40


def row_of(setname, r, k, s):
    text = s["text"].replace("</s>", "")
    ln = last_number(text)
    full_last = ln[2] if ln else None
    return dict(set=setname, qid=r["qid"], sample=k, question=r["question"].strip(), full_answer=text, gold=r["label"],
                original_label=int(s["correct"]), corrected_label="" if s["corr"] is None else int(s["corr"]),
                undetermined=int(s["corr"] is None), extracted_final_answer=s["exact_u"], extraction_valid=int(bool(s["valid_u"])),
                value_used_by_corrected_label="" if s["final_value"] is None else s["final_value"], value_source=s["final_src"],
                cut_at_max_tokens=int(bool(s["hit_max"])), answer_has_several_lines=int("\n" in text.strip()),
                last_number_of_full_answer="" if full_last is None else full_last,
                last_number_of_full_answer_equals_gold="" if full_last is None else int(AX.same_number(full_last, r["label"]) == 1),
                kind=AX.disagreement_kind(s, r["label"]), model_review="", human_label="", human_note="")


def write(path, rows, fields=None):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields or list(rows[0]), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def blind(rows, rng, stem):
    order = rng.permutation(len(rows))
    b, key = [], []
    for i, j in enumerate(order):
        r = rows[j]
        b.append(dict(row_id=i, question=r["question"], gold=r["gold"], full_answer=r["full_answer"], cut_at_max_tokens=r["cut_at_max_tokens"],
                      human_label="", human_note=""))
        key.append(dict(row_id=i, **{k: r[k] for k in ("set", "qid", "sample", "original_label", "corrected_label", "undetermined", "extracted_final_answer",
                                                       "value_used_by_corrected_label", "kind")}))
    write(OUT / f"{stem}_blind.csv", b)
    write(OUT / f"{stem}_blind_key.csv", key)


def main():
    gdir, sdir = sys.argv[1], sys.argv[2]
    g_recs, s_recs = X.load_recs(gdir, "greedy"), X.load_recs(sdir, "s1")
    AX.annotate(g_recs, False)
    AX.annotate(s_recs, True)
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    summary = dict(seed=SEED, note="automatic rules and model review only; no human review has been done; undetermined is its own category and is never counted as wrong here")

    # greedy: all disagreements (an undetermined corrected label counts as a disagreement to review, listed separately)
    G = [row_of("greedy_test", r, 0, r["samples"][0]) for r in g_recs]
    dis = [x for x in G if x["undetermined"] or x["original_label"] != x["corrected_label"]]
    agree = [x for x in G if not x["undetermined"] and x["original_label"] == x["corrected_label"]]
    # carry over the earlier model review where it exists
    prev = Path(gdir) / "label_review_claude.csv"
    if prev.exists():
        rev = {int(r["qid"]): r for r in csv.DictReader(open(prev, encoding="utf-8-sig"))}
        col = "grade" if "grade" in next(iter(rev.values())) else None
        for x in G:
            if x["qid"] in rev and col:
                x["model_review"] = rev[x["qid"]][col]
        summary["model_review_source"] = dict(file=str(prev.name), column=col, rows=len(rev))
    write(OUT / "greedy_disagreements.csv", dis)
    pick = [agree[i] for i in rng.choice(len(agree), 60, replace=False)]
    blind(dis + pick, rng, "greedy")
    summary["greedy"] = dict(answers=len(G), disagreements=len(dis),
                             orig1_corr0=sum(x["original_label"] == 1 and x["corrected_label"] == 0 for x in G),
                             orig0_corr1=sum(x["original_label"] == 0 and x["corrected_label"] == 1 for x in G),
                             undetermined=sum(x["undetermined"] for x in G), agreements_added_to_blind_file=60,
                             cut_at_max_tokens_among_disagreements=sum(x["cut_at_max_tokens"] for x in dis))

    # S1: stratified random sample
    strata = {}
    for q, r in enumerate(s_recs):
        for k, s in enumerate(r["samples"]):
            strata.setdefault((int(s["correct"]), "undetermined" if s["corr"] is None else int(s["corr"])), []).append((q, k))
    rows, sizes = [], {}
    for key in sorted(strata, key=str):
        items = strata[key]
        take = [items[i] for i in rng.choice(len(items), min(PER_STRATUM, len(items)), replace=False)]
        sizes[f"orig{key[0]}_corr{key[1]}"] = dict(population=len(items), sampled=len(take), weight=len(items) / len(take))
        for q, k in take:
            x = row_of("s1", s_recs[q], k, s_recs[q]["samples"][k])
            x["stratum"] = f"orig{key[0]}_corr{key[1]}"
            x["stratum_weight"] = len(items) / len(take)
            rows.append(x)
    write(OUT / "s1_stratified_sample.csv", rows)
    blind(rows, rng, "s1")
    summary["s1_sample"] = dict(per_stratum=PER_STRATUM, strata=sizes, total=len(rows),
                                use="multiply by stratum_weight to estimate rates for all 19,500 answers")

    # diagnostic of the first-line rule: the corrected label of a sampled answer looks at the first line only (extraction prompt input and
    # last-number fallback), as the original code does for resampled answers; the original label looks at the whole answer.
    def diag(recs, first_line):
        c = Counter()
        for r in recs:
            for s in r["samples"]:
                text = s["text"].replace("</s>", "")
                multi = "\n" in text.strip()
                ln = last_number(text)
                full_ok = ln is not None and AX.same_number(ln[2], r["label"]) == 1
                key = ("u" if s["corr"] is None else int(s["corr"]))
                c["answers"] += 1
                c["several_lines"] += multi
                c[f"orig{int(s['correct'])}_corr{key}"] += 1
                if s["correct"] == 1 and s["corr"] == 0:
                    c["orig1_corr0|several_lines"] += multi
                    c["orig1_corr0|last_number_of_full_answer_equals_gold"] += full_ok
                    c["orig1_corr0|last_number_of_full_answer_equals_gold|not_cut"] += full_ok and not s["hit_max"]
                    c["orig1_corr0|last_number_equals_gold|several_lines"] += full_ok and multi
                if s["corr"] is None:
                    c["undetermined|last_number_of_full_answer_equals_gold"] += full_ok
                if s["correct"] == 1 and s["corr"] == 1:
                    c["orig1_corr1|last_number_of_full_answer_equals_gold"] += full_ok
                if s["correct"] == 0 and s["corr"] == 0:
                    c["orig0_corr0|last_number_of_full_answer_equals_gold"] += full_ok
        return dict(first_line_only=first_line, **{k: int(v) for k, v in sorted(c.items())})
    summary["first_line_rule_diagnostic"] = dict(
        explanation="For sampled answers the corrected label uses the extractor output computed from the first line only, else the last number of the first line. "
                    "An answer that reaches the gold value on a later line is then graded wrong. 'last number of the full answer equals gold' is a rough automatic "
                    "check of how often that may have happened; it is not a third label and has its own errors (e.g. a trailing remark after the answer).",
        s1=diag(s_recs, True), greedy=diag(g_recs, False))
    (OUT / "label_audit_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
