"""FINDINGS Part K (amendment 8, post-hoc): audit of the number parsing / comparison shared by G1 and G2, coverage of every grader,
and the wording rule for results that rest on G1. Reads g2_audit/numcmp_audit.json and g2_audit/review_scored_model.csv; computes nothing else."""
import csv
import json
from pathlib import Path

OUT = Path(__file__).parent / "g2_audit"
NAMES = dict(greedy_test="greedy, test (650)", train_greedy="greedy, train split (1,950)", s1="S1 (650 × 30)", s2="S2 (650 × 30)", tok512="512-token samples (100 × 30)")


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows] + [""]


def strict(v, gold):
    return "undetermined" if v in ("", None) else str(int(abs(float(v) - float(gold)) < 0.005))


def review_strict():
    """Three-way grade agreement with the model reviewer, reported rule and strict comparison (same weights as Part J)."""
    R = list(csv.DictReader(open(OUT / "review_scored_model.csv", encoding="utf-8-sig")))
    out = {}
    for grp in ("greedy_181", "s1_240"):
        num, W = dict(G0=0.0, G1=0.0, G2=0.0, G0s=0.0, G1s=0.0, G2s=0.0), 0.0
        for x in R:
            gs = x["groups"].split(";")
            if grp not in gs:
                continue
            w = x["weights"].split(";")[gs.index(grp)]
            w = float(w) if w else 1.0
            W += w
            rs = strict(x["reviewer_final_answer"], x["gold"])
            for g in ("G0", "G1", "G2"):
                num[g] += w * (x[f"{g}_grade_matches_reviewer"] == "1")
            num["G0s"] += w * (x["G0"] == rs)
            num["G1s"] += w * (strict(x["G1_value"], x["gold"]) == rs)
            num["G2s"] += w * (strict(x["G2_value"], x["gold"]) == rs)
        out[grp] = {k: v / W for k, v in num.items()}
    return out


def sections():
    p = OUT / "numcmp_audit.json"
    if not p.exists():
        return []
    J = json.loads(p.read_text(encoding="utf-8"))
    U, D, S = J["unit_tests"], J["data"], J["shared_functions"]
    L = ["# Part K. Amendment 8: number parsing and numeric comparison in G1 and G2; coverage; wording. Post-hoc", "",
         "Written after Part J. No new GPU work. `numparse.py`, G0, G1, G2 and every number in Parts A–J are unchanged. This part has no pass/fail criterion. "
         "The audit script was run once before the amendment text was committed (stated in `prereg.md`). Full tables: `g2_audit/NUMCMP_AUDIT.md`; "
         "cases: `g2_audit/numcmp_rounding_fallback_cases.csv`; code: `audit_numcmp.py`.", "",
         "## K1. What `numparse.same_number` returns", "",
         "Rule in the code: correct if |value − gold| < 0.005; otherwise correct if value and gold are equal after rounding both to the gold's number of decimals. "
         "For an integer gold the second condition accepts any value that rounds to it. 649 of the 650 test questions have an integer gold.", ""]
    L += table(["value", "gold", "returned", "decided by", "strict reading (|difference| < 0.005)"],
               [[x["value"], x["gold"], x["returned"], x["decided_by"], x["strict_reading"]] for x in U["same_number"]])
    nd = [x for x in U["numbers"] if x["differs_from_plain_reading"]]
    L += ["## K2. What `numparse.numbers` / `parse_answer` / the last-number fallback return", "",
          f"{len(U['numbers'])} fixed strings were parsed; {len(nd)} give something other than a plain reading:", ""]
    L += table(["text", "returned", "plain reading"], [[f"`{x['text']}`", x["returned"], x["plain_reading"]] for x in nd])
    L += ["Read correctly in the fixed cases: negative numbers after a space or at the start, decimals, simple fractions (`1/2`, `3 / 4`), percentages (as the number before `%`; "
          "no conversion between 50% and 0.5), thousands separators, `$` amounts, numbers attached to a unit word. Not read: exponent notation, mixed fractions, a leading-dot decimal, "
          "number words, times and dates (read as unrelated numbers).", "",
          "G1 path (`analyze_ext.annotate`), fixed cases:", ""]
    L += table(["extraction string", "valid", "scope text", "value used", "source"],
               [[f"`{x['extraction_string']}`", x["extraction_valid"], f"`{x['scope']}`", x["value_used"], x["source"]] for x in U["g1_path"]])
    L += ["When the extraction string has two different numbers, no digit, or is not valid, G1 falls back to the last number of the scope, whatever that number is "
          "(a quantity from the question, a count of unknowns, an unfinished step).", "",
          "## K3. G2 uses the same parsing and comparison", "",
          f"`grade_g2.py` imports `{S['grade_g2_imports'][0]}`; `grade_g2.same_number is numparse.same_number`: {S['grade_g2_same_number_is_numparse']}; "
          f"`grade_g2.numbers is numparse.numbers`: {S['grade_g2_numbers_is_numparse']}. Full source: `g2_audit/G2_SOURCE.md`. "
          "G2 differs from G1 only in *which* statement of the answer it reads (whole answer, located by text rules); every parsing limit of K2 and the rounding rule of K1 are inherited.", "",
          "## K4. Stored answers: correct labels that exist only through the rounding fallback", "",
          "correct (strict) = |value − gold| < 0.005 (`corr_strict`). Reported − strict = labels that depend on the fallback. No label goes the other way.", ""]
    rows = []
    for k, v in D.items():
        if k == "model_review":
            continue
        for g in ("G1", "G2"):
            a, fd = v[g], v[g]["fallback_abs_difference"]
            rows.append([NAMES[k], g, a["correct"], a["correct_strict"], a["correct_only_by_rounding_fallback"], f"{100 * a['share_of_correct_labels_that_depend_on_the_fallback']:.2f}%",
                         fd["questions"], f"{100 * a['accuracy_among_determined']:.1f}% → {100 * a['accuracy_among_determined_strict']:.1f}%",
                         f"{fd['below_0_05']} / {fd['from_0_05_to_0_25']} / {fd['from_0_25_to_0_5']}", fd["G0_correct_among_them"]])
    L += table(["answers", "grader", "correct (reported)", "correct (strict)", "only by rounding fallback", "share of correct labels", "questions involved",
                "accuracy among determined: reported → strict", "|value − gold|: < 0.05 / 0.05–0.25 / 0.25–0.5", "of them, G0 correct"], rows)
    m = D.get("model_review")
    rs = review_strict()
    L += ["The S1 cases are concentrated in a few questions (G1: 29 of 91 are one question, where the answer says $308.40 and the gold is 308; 17 are a question where the answer says "
          "16.67 and the gold is 17). The labels of Parts B–J were not recomputed with the strict comparison.", ""]
    if m:
        L += [f"Model review of Part J: the reviewer-derived grade was \"correct\" only through the fallback for {m['reviewer_grade_correct_only_by_rounding_fallback']} of {m['items']} answers. "
              "Criterion (i) of amendment 7 (extraction agreement) compares values with |difference| < 0.005 and is not affected. Three-way grade agreement with the reviewer, "
              "reported rule → strict comparison on both sides:", ""]
        L += table(["set", "G0", "G1", "G2"], [[n, *[f"{100 * rs[k][g]:.1f}% → {100 * rs[k][g + 's']:.1f}%" for g in ("G0", "G1", "G2")]]
                                               for k, n in (("greedy_181", "greedy 181 (unweighted)"), ("s1_240", "S1 240 (weighted)"))])
        L += ["The outcome of amendment 7 is unchanged: criterion (i) not met on the greedy set (88.95% < 90%), so the G2 re-analysis of the core results stays not run. "
              "The 90% threshold was not lowered.", ""]
    L += ["## K5. Coverage of every grader", "",
          "coverage = share of answers that receive a label (correct or wrong). Accuracy \"among determined\" is computed on a different subset of answers for each grader.", ""]
    rows = []
    for k, v in D.items():
        if k == "model_review":
            continue
        for g in ("G0", "G1", "G2"):
            a = v[g]
            c0 = "100.0%" if g == "G0" else f"{100 * a['coverage_cut=0']['coverage']:.1f}% of {a['coverage_cut=0']['answers']}"
            c1 = "100.0%" if g == "G0" else f"{100 * a['coverage_cut=1']['coverage']:.1f}% of {a['coverage_cut=1']['answers']}"
            rows.append([NAMES[k], g, v["answers"], a["determined"], f"{100 * a['coverage']:.1f}%", a["undetermined"], f"{100 * a['undetermined_rate']:.1f}%", c0, c1])
    L += table(["answers", "grader", "all", "labelled", "coverage", "undetermined", "undetermined rate", "coverage, complete answers", "coverage, answers cut at the token limit"], rows)
    L += ["G0 labels every answer, including cut ones, by substring. G1 labels a cut sampled answer whenever its first line contains a number. G2 labels few cut answers.", "",
          "## K6. How results that rest on G1 are to be read", "",
          "- The \"corrected grading\" of Parts B–I is G1: one measurement rule, with a first-line scope for sampled answers (J1), a last-number fallback (K2) and a rounding rule (K1). "
          "It has not been validated by human review.",
          "- Y3 and every other statement in Parts B–I that uses the corrected labels (the corrected-grading rows of the probe AUROC tables, the B and D cells of the 2×2, "
          "the corrected-grading columns of answer selection, the type labels) are **results reproduced under the G1 measurement rule**. They are not established evidence about "
          "the true correctness of the answers.",
          "- Model-review results (Part J) and any later human-review results are reported separately. Re-evaluating the amendment 7 criterion with human review was decided after "
          "the model-review outcome was known; it is a post-hoc decision.",
          "- If G2 does not meet the criterion, the core analyses are not formally re-evaluated with it. An analysis restricted to complete answers, if run, is a separate post-hoc "
          "exploratory analysis. None was run.",
          "- The 101-answer priority list (`human_priority_from_model_review.csv`) was selected because the graders and the reviewer disagree or are unsure. Agreement inside it "
          "says nothing about overall accuracy and is not used for the 90% criterion.", "",
          "## K7. Not done in amendment 8", "",
          "- Human review (the ten rules to fix first are in `g2_audit/RULE_DECISIONS.md`, with stored S2 answers as examples and no gold shown).",
          "- Recomputation of any earlier result with the strict comparison or with G2.",
          "- A complete-answers-only sensitivity analysis.", ""]
    return L
