"""FINDINGS.md Part J: amendment 7, grading sensitivity (G0 / G1 / G2). Reads g2_audit/*.json only."""
import json
from pathlib import Path

ROOT = Path(__file__).parent
G = ROOT / "g2_audit"
GR = ("G0", "G1", "G2")


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def pct(x, d=1):
    return "–" if x is None else f"{100 * x:.{d}f}%"


def st(d):
    return "–" if d is None else f"{100 * d['value']:.1f}% [{100 * d['ci'][0]:.1f}, {100 * d['ci'][1]:.1f}]"


def pp(d):
    return f"{100 * d['diff']:+.1f} [{100 * d['ci'][0]:+.1f}, {100 * d['ci'][1]:+.1f}]"


def sections():
    if not (G / "results_g2.json").exists():
        return []
    R = json.loads((G / "results_g2.json").read_text(encoding="utf-8"))
    M = json.loads((G / "results_review_model.json").read_text(encoding="utf-8")) if (G / "results_review_model.json").exists() else None
    names = dict(greedy_test="greedy, test (650)", train_greedy="greedy, train split (1,950)", s1="S1 (650 × 30)", s2="S2 (650 × 30)", tok512="512-token samples (100 × 30)")
    L = ["# Part J. Amendment 7: sensitivity to the grading rule (G0 / G1 / G2). Post-hoc, exploratory", "",
         "Defined after the amendment 6 results. No new GPU work. Nothing reported before this part was changed. **No grading is taken as the truth**; "
         "the question is how much the results move with the grading rule.", "",
         "- **G0**: the original code. Correct if the gold number string occurs anywhere in the whole answer (`run.correct_math` = `compute_correctness_math`).",
         "- **G1**: the grading called \"corrected\" in Parts B–I (`analyze_ext.annotate` with `numparse.py`, commit `afb1307`, unchanged). Value = the number in the "
         "gold-blind extraction string, else the last number in scope; scope = whole answer for greedy and train answers, **first line only for sampled answers**.",
         "- **G2**: `grade_g2.py` (frozen in commits `be9dcd1` + `8c45828` before it touched any review set). Reads the whole answer, locates the statement that gives the "
         "final answer with fixed text rules (answer markers, concluding statements, answer-first form), without the gold and without a model, then applies the same numeric "
         "comparison as G1. A cut answer gets a value only if it was writing its concluding statement or stated its answer first; otherwise it is undetermined.", "",
         "## J1. Where the first-line rule comes from", "",
         "- Original code, extraction: `extract_exact_answer.py` line 184 takes `resample_answers[idx].split(\"\\n\")[0]` for resampled answers, and line 186 computes the "
         "correctness that selects the extraction branch on that first line. Greedy answers of instruct models are used whole (lines 164–167).",
         "- Original code, grading: `resampling.py` line 82 and `resamples_utils.py` lines 21–25 grade the **whole** resampled answer.",
         "- This audit: `run.py` lines 254–260 port both (grading on the whole text, extraction input = first line). G1 then **grades** a sampled answer from that first-line "
         "extraction string, with a fallback to the last number of the first line (`analyze_ext.annotate`, `first_line=True`). Using the first line for *grading* is a choice "
         "made in this audit (amendment 2 implementation); the original code uses the first line only to *locate the answer token*.", "",
         "## J2. The three gradings on every answer set", ""]
    rows = []
    for k, nm in names.items():
        d = R["sets"][k]
        for g in GR:
            rows.append([nm, g, d[g]["correct"], d[g]["wrong"], d[g]["undetermined"], pct(d[g]["accuracy_among_determined"]),
                         pct(d[g]["accuracy_undetermined_not_counted_as_correct"]), pct(d["cut_at_token_limit"])])
    L += table(["answers", "grading", "correct", "wrong", "undetermined", "accuracy among determined", "correct / all answers", "cut at token limit"], rows)
    rows = []
    for k, nm in names.items():
        d = R["sets"][k]
        for a, b in (("G0", "G1"), ("G0", "G2"), ("G1", "G2")):
            x = d[f"agree_{a}_{b}"]
            rows.append([nm, f"{a} vs {b}", x["n_both_determined"], pct(x["agreement"]), x["a1_b0"], x["a0_b1"]])
    L += table(["answers", "pair", "both determined", "agreement", "first correct, second wrong", "first wrong, second correct"], rows)
    L += ["S1, G2 within each G0 × G1 cell:", ""]
    L += table(["G0 × G1 cell", "G2 correct", "G2 wrong", "G2 undetermined"],
               [[k, v.get("G2=1", 0), v.get("G2=0", 0), v.get("G2=undetermined", 0)] for k, v in R["s1_strata_G0_G1_under_G2"].items()])
    L += ["G2 rule confidence (share of answers): " + "; ".join(
        f"{names[k]}: " + ", ".join(f"{c} {pct(R['sets'][k]['g2_confidence'].get(c, 0) / R['sets'][k]['answers'])}" for c in ("high", "medium", "low", "none")) for k in names) + ".", ""]

    if M:
        L += ["## J3. Blind review of the final answers (model review; no human review yet)", "",
              f"{M['items_reviewed']} answers (`g2_audit/review_blind.csv`): the 181 greedy answers of I5, the 240 stratified S1 answers of I5, 120 of the 713 answers of J4 "
              "(stratified, seed 20261208) and 48 of the 512-token answers. The reviewer saw the question, the whole answer and whether it was cut; not the gold, not any grading. "
              "It recorded what the answer itself states as its final answer (`g2_audit/REVIEW_INSTRUCTIONS.md`). **The reviewer was a Claude subagent (three, one third of the rows each). "
              "This is model review, not human validation**, and there is one reviewer per row, so reviewer consistency is not measured. "
              f"Reviewer statuses: {M['status']}.", "",
              "Extraction agreement = the grader's extracted value equals the reviewer's final answer (both \"none\" counts as agreement). Grade agreement, three-way = "
              "the grader's label (correct / wrong / undetermined) equals the label obtained by comparing the reviewer's final answer with the gold (undetermined when the reviewer "
              "gave no value); G0 has no undetermined label. S1, 713 and 512-token rows are weighted to their populations.", ""]
        gn = dict(greedy_181="greedy: 121 G0/G1 disagreements + 60 agreements (unweighted; enriched for hard cases)", s1_240="S1 stratified sample (weighted to 19,500)",
                  s1_713_sample="sample of the 713 (weighted to 713)", tok512_sample="512-token sample (weighted to 3,000)")
        rows = []
        for k, o in M["groups"].items():
            rows.append([gn[k], o["n"], st(o["extraction_agreement"]["G1"]), st(o["extraction_agreement"]["G2"]),
                         *[st(o["grade_agreement_three_way"][g]) for g in GR], *[st(o["grade_agreement_where_both_determined"][g]) for g in GR]])
        L += table(["set", "n", "extraction agreement G1", "extraction agreement G2", "grade, three-way: G0", "G1", "G2", "grade, both determined: G0", "G1", "G2"], rows)
        rows = []
        for k, o in M["groups"].items():
            rows.append([gn[k], *[st(o["G2_extraction_agreement_by_confidence"][c]) + (f" (n={o['G2_extraction_agreement_by_confidence'][c]['n']})" if o["G2_extraction_agreement_by_confidence"][c] else "")
                                  for c in ("high", "medium", "low", "none")],
                         *[st(o["G2_extraction_agreement_by_cut"][c]) for c in ("0", "1")], str(o["G2_mismatch_kinds"])])
        L += table(["set", "G2 extraction agreement, confidence high", "medium", "low", "none (undetermined)", "complete answers", "cut answers", "kinds of G2 mismatch (count)"], rows)
        c = M.get("provisional_criterion")
        if c:
            L += ["**Provisional criterion fixed in amendment 7 before the review** (model review only): (i) G2 extraction agreement ≥ 90% on the greedy set and on the S1 sample; "
                  "(ii) on S1, G2's three-way grade agreement not below G0's and G1's.", "",
                  f"- (i) greedy {pct(c['i_extraction_agreement_at_least_090']['greedy_181'])}, S1 {pct(c['i_extraction_agreement_at_least_090']['s1_240_weighted'])} → "
                  f"**{'met' if c['i_extraction_agreement_at_least_090']['met'] else 'not met'}**.",
                  f"- (ii) S1: G0 {pct(c['ii_grade_agreement_G2_not_below_G0_G1_on_s1']['G0'])}, G1 {pct(c['ii_grade_agreement_G2_not_below_G0_G1_on_s1']['G1'])}, "
                  f"G2 {pct(c['ii_grade_agreement_G2_not_below_G0_G1_on_s1']['G2'])} → **{'met' if c['ii_grade_agreement_G2_not_below_G0_G1_on_s1']['met'] else 'not met'}**.",
                  f"- Overall: **{'met' if c['met'] else 'not met'}**. " + (
                      "The sensitivity re-analysis of the core results (amendment 7 item 5) was run and is marked provisional." if c["met"] else
                      "**The sensitivity re-analysis of the core results with G2 (amendment 7 item 5: probe AUROC, Y3, answer selection, type labels under G2) was therefore NOT run.** "
                      "G2 was not changed after the review; the review sets must not be used to tune it."), ""]
        L += ["What the model review says about G0 and G1 on S1 (per G0 × G1 stratum, 40 sampled answers each; see `g2_audit/review_scored_model.csv`): "
              "in the stratum *G0 correct, G1 wrong* (2,920 answers) the reviewer-derived grade was wrong for 21, correct for 11 and undetermined (answer cut) for 8 of 40; "
              "in *G0 correct, G1 undetermined* (892) it was correct for 18 and cut for 22; in *G0 wrong, G1 undetermined* (2,609) it was cut for 38 and wrong for 2. "
              "These are counts in a sample of 40 per stratum from one model reviewer.", ""]

    x = R["s1_713"]
    L += ["## J4. The 713 S1 answers: G0 correct, G1 wrong, last number of the whole answer equals the gold", "",
          f"{x['n']} answers; {x['cut']} were cut at the token limit. Full list with all three gradings: `g2_audit/s1_orig1_g1wrong_lastnumber_gold_all.csv`.", "",
          "By rule (G2 on all 713):", ""]
    L += table(["reading by G2", "answers"], [[k, v] for k, v in sorted(x["role_by_rule"].items())])
    L += [f"G2 label of the 713: correct {x['G2'].get('1', 0)}, wrong {x['G2'].get('0', 0)}, undetermined {x['G2'].get('undetermined', 0)} "
          f"(complete answers: {x['G2_by_cut']['cut=0']}; cut answers: {x['G2_by_cut']['cut=1']}).", ""]
    if M and "s1_713_sample" in M["groups"]:
        o = M["groups"]["s1_713_sample"]
        L += [f"By blind model review of a stratified random sample of {o['n']} (24 per rule-based stratum, seed 20261208), weighted to the 713:", ""]
        L += table(["role of the last number according to the reviewer", "sampled", "estimated share of the 713 [95% CI]", "estimated count"],
                   [[k, v["sampled"], st(v["estimated_share"]), f"{v['estimated_count_of_713']:.0f}"] for k, v in o["role_of_last_number_by_reviewer"].items()])
        g = o["reviewer_grade_weighted"]
        L += [f"Reviewer-derived grade of the 713 (weighted): correct {pct(g['1'])}, wrong {pct(g['0'])}, undetermined {pct(g['undetermined'])}. "
              f"G2's extraction agreed with the reviewer on {st(o['extraction_agreement']['G2'])} of them "
              f"(complete answers {st(o['G2_extraction_agreement_by_cut']['0'])}, cut answers {st(o['G2_extraction_agreement_by_cut']['1'])}): "
              "for cut answers the fixed rules and the reviewer often disagree on whether a final answer had been reached.", "",
              "Rule-based stratum against the reviewer (sample counts): " + "; ".join(f"{k}: {v}" for k, v in o["role_rule_vs_reviewer"].items() if v) + ".", ""]

    T = R["token_limit"]
    L += ["## J5. Token limit (100 vs 512) under each grading", "",
          f"The {T['n_questions']} questions of I7. S1 and S2: 100 new tokens; third set: 512. S2 − S1 is the sampling-noise reference.", ""]
    L += table(["set", "grading", "correct / all answers", "accuracy among determined", "undetermined"],
               [[k, g, pct(T["sets"][k][g]["accuracy_undetermined_not_counted_as_correct"]), pct(T["sets"][k][g]["accuracy_among_determined"]), T["sets"][k][g]["undetermined"]]
                for k in ("s1_100", "s2_100", "tok_512") for g in GR])
    L += table(["per-question mean, paired over questions (points)", "512 − S1 [95% CI]", "S2 − S1 [95% CI]"],
               [[k, pp(v["tok_minus_s1"]), pp(v["s2_minus_s1"])] for k, v in T["paired_over_questions"].items() if not k.startswith("G0 undetermined")])
    L += ["G1 does not move with the token limit because it reads the first line. G0 and G2 both move. For G2 the share of undetermined answers falls from about 37% to under 1%, "
          "so its 100-token and 512-token accuracies are computed on different kinds of answers; the row \"among determined\" still differs by more than the S2 − S1 reference.", "",
          "## J6. Questions 7 and 36", "",
          "Every answer (greedy and the 30 S1 samples) with G0, G1, G2 and the reason for each label: `g2_audit/q7_q36_all_answers.md`.", ""]
    L += table(["question (gold)", "answers", "G0 correct / wrong", "G1 correct / wrong / undetermined", "G2 correct / wrong / undetermined", "what happens"],
               [["7 (150)", "30 S1 samples, 14 cut", "20 / 10", "1 / 29 / 0", "17 / 5 / 8",
                 "the first line holds an intermediate result (50 pages, 10 books); the total 150 comes on a later line. G1 reads the first line and calls 19 of the 20 wrong; "
                 "G2 reads the conclusion (150 in 17 answers) and leaves 8 cut answers undetermined"],
                ["36 (9)", "30 S1 samples, 14 cut", "24 / 6", "4 / 25 / 1", "3 / 16 / 11",
                 "the answers compute 45 / 5 = 9 and then conclude with 10 or 17 folders, or state 45 first. G0 finds the string 9 in the working and calls 24 correct; "
                 "G1 and G2 read the stated conclusion"]])
    L += ["## J7. Not done, and what a human has to decide", "",
          "- No human has reviewed any label. `g2_audit/HUMAN_REVIEW.md` gives the procedure and the files.",
          "- The G2 sensitivity re-analysis of probe AUROC, Y3, answer selection and type labels was not run (J3).",
          "- Until a grading is validated by people, every result in Parts B–I that uses the \"corrected\" label on sampled answers (G1) depends on the first-line rule. "
          "This includes the corrected-label rows of I3 and I4 and the Y3 verdict of Part E.", ""]
    return L
