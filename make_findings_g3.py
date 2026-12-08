"""FINDINGS Part M (amendment 10, follow-up study, post-hoc): alternative grader version 3, its independent validation sample, and the status of the validation.
Reads g3_validation/sample_info.json and, when it exists, g3_validation/results_human.json; computes nothing."""
import json
from pathlib import Path

OUT = Path(__file__).parent / "g3_validation"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows] + [""]


def sections():
    f = OUT / "sample_info.json"
    if not f.exists():
        return []
    I = json.loads(f.read_text(encoding="utf-8"))
    d = I["development"]
    L = ["# Part M. Amendment 10 (follow-up study, post-hoc): alternative grader version 3 and its validation", "",
         "Names used here: *original grader* = the paper's substring grader (G0 in Parts J–L); *alternative grader version 1* = the corrected grading of Parts B–I (G1); "
         "*alternative grader version 2* = the whole-answer rule grader of amendment 7 (G2); *alternative grader version 3* = `grade_g3.py`, written for this follow-up. "
         "*First / second repeated-generation set* = S1 / S2. Nothing in Parts A–L was changed. No GPU was used.", "",
         "## M1. Why version 2 missed the 90% criterion", "",
         "Version 2 disagreed with the model reviewer on 87 of the 587 reviewed answers (20 of the 181 single-generation answers: 14 complete, 6 cut). "
         "By type, counted over the 587 answers after reading all 87: a cut answer where a final answer had been given but the grader returned none (29); a complete answer "
         "that states the answer first and then explains, where the grader took a number from the explanation (14); answers the reviewer called ambiguous (11); "
         "a cut answer where the first-stated value and a later computed value differ (10); an intermediate value of a cut answer taken as final (6); "
         "a computed value taken although the answer ends by saying the question cannot be answered (4); a computed value versus its stated rounding (4); "
         "number words and clock times not parsed (4); several numbers in one statement (2); the wrong number after an answer marker (2); one quantity given in two units (1). "
         "No mismatch came from decimal, fraction, negative-number or exponent parsing. The reference is a single model reviewer; 29 of the 87 depend on rules for cut answers "
         "that had not been fixed when the review was made. Details and examples: `g3_validation/G2_FAILURE_ANALYSIS.md`.", "",
         "## M2. Version 3", "",
         "Three stages: (A) extraction of the final answer from question and answer text, with no access to the gold answer; (B) comparison with the gold number: no substring "
         "matching, no rounding to an integer gold, rounding only when the question asks for it, fraction/decimal, percentage/fraction and unit conversion (time, money) "
         "when the question names the unit; (C) undetermined answers (none, cut, ambiguous, not comparable) kept as a separate label. Rule-based and deterministic. "
         "Stage B is not a general test of mathematical equivalence. Design, tolerance and fixed-case tests: `g3_validation/G3_DESIGN.md`.", "",
         "Development check only (the same 587 answers the rules were written on; agreement of the extracted value with the model reviewer; **not a validation**). "
         "Weighted = with the stratum weights used for the amendment 7 criterion:", ""]
    L += table(["development set", "n", "version 3, weighted", "version 2, weighted", "version 3, unweighted", "version 2, unweighted"],
               [["single generation 181 (no weights)", 181, "93.4%", "89.0%", "93.4%", "89.0%"], ["repeated generation 240", 240, "91.1%", "91.4%", "92.1%", "90.4%"],
                ["hard cases of the 713 sample", 120, "80.7%", "73.1%", "72.5%", "66.7%"], ["512-token answers", 48, "97.9%", "91.6%", "95.8%", "89.6%"]])
    L += ["**On the repeated-generation development set version 3 (91.1% weighted) is not above version 2 (91.4%).** No overall improvement of version 3 over version 2 is claimed. "
          "Unweighted, complete answers 93.8–97.5%, cut answers 58.3–87.5%. A further rule for cut answers (accept the last computed result when the asked noun follows it) was tried on "
          "the development data and lowered agreement (single 93.4% → 91.7%, repeated weighted 91.1% → 89.3%); it was not adopted.", "",
         "## M3. Independent validation sample (frozen before any human review)", ""]
    L += table(["set", "answers", "drawn from", "used for the criterion"],
               [["single generation", I["sizes"]["single"], f"greedy answers of train-split questions, {I['pools']['single']} answers, one per question; no test-split question", "yes"],
                ["repeated generation", I["sizes"]["repeated"],
                 f"first repeated-generation set, answers never reviewed: {I['strata']['repeated generation, question never reviewed']} from questions never reviewed "
                 f"(pool {I['pools']['repeated_question_never_reviewed']}), {I['strata']['repeated generation, development question']} other answers of development questions "
                 f"(pool {I['pools']['repeated_development_question']}); proportional", "yes"],
                ["repeated generation, questions never reviewed: additional 100 (amendment 11)", 100,
                 "first repeated-generation set, 100 different test questions never reviewed, one answer each; with the 66 above: 166 answers over 144 questions "
                 "(124 questions with 1 answer, 18 with 2, 2 with 3)", "yes, as a third set (the 66 + 100)"],
                ["diagnostic (hard cases)", I["sizes"]["diagnostic"], "unreviewed answers picked by grader behaviour, 20 per kind", "no"]])
    L += ["Selection bias of the never-reviewed questions (first repeated-generation set, existing graders): original grader and version 1 disagree on 2.5% of their answers "
          "(development questions 20.0%, all test questions 15.6%); cut answers 30.6% (45.2%, 41.5%); mean length 60.8 tokens (74.1, 70.7). The third set is easier than the population; "
          "meeting the criterion on it is not evidence about overall accuracy (`g3_validation/sample_info_add.json`).", "",
          "Judging rule for cut answers, decided by the author before review (amendment 11): a last computed result counts as the final answer when it is clearly the complete answer "
          "to the asked quantity, even without a concluding sentence; never merely because it is the last number; otherwise undetermined. The rule follows the human's semantic judgement "
          "and was not adapted to the grader. Version 3 was not changed; of the 29 development answers of this kind it matches the model reviewer on 10 and returns undetermined on 18.", ""]
    L += [f"Development data: {d['test_questions']} of the 650 test questions, {d['train_questions']} train questions, {d['reviewed_answers']} answers shown in earlier reviews or audits. "
          f"Only {d['test_questions_never_reviewed']} test questions were never reviewed. Limits: (1) the single-generation set could not be drawn from the test split, because all "
          "121 test answers on which the original grader and version 1 disagree had already been reviewed; (2) the repeated-generation set is separated by answer, not fully by question; "
          "(3) version 3 reuses sentence splitting and the answer-marker pattern of version 2, which was written with sight of unrecorded answers of the second repeated-generation set "
          "and the train split (no gold shown).", "",
          "Criterion fixed in `g3_validation/PROTOCOL.md` (revision 2) before review, for all three sets: extraction agreement ≥ 90%; three-way judgement agreement (correct / wrong / undetermined) ≥ 90%; "
          "the grader gives a value for ≥ 90% of the answers in which the reviewer reads a final answer. Also reported: false-negative and false-positive shares, determinable rates, "
          "accuracy where both determine, 95% CIs by question bootstrap. Expected half-width of a 95% CI near 90%: ±4.2 points (200 answers), ±3.8 points (240).", "",
          "## M4. Status", ""]
    r = OUT / "results_human.json"
    if r.exists():
        R = json.loads(r.read_text(encoding="utf-8"))
        rows = []
        for g, m in R["groups"].items():
            ci = lambda k: f"{100 * m[k]['value']:.1f}% [{100 * m[k]['ci95'][0]:.1f}, {100 * m[k]['ci95'][1]:.1f}]" if m[k]["value"] is not None and m[k]["ci95"] else "–"
            rows.append([g, m["answers"], ci("extraction_agreement"), ci("judgement_agreement_three_way"), ci("grader_gives_a_value_when_the_reviewer_does"),
                         ci("reviewer_correct_graded_wrong"), ci("reviewer_wrong_graded_correct"), ci("determinable_rate_grader"), ci("accuracy_where_both_determined")])
        L += table(["set", "n", "extraction agreement", "judgement agreement (3-way)", "value given when reviewer reads one", "reviewer correct → graded wrong",
                    "reviewer wrong → graded correct", "determinable (grader)", "accuracy where both determine"], rows)
        L += [f"Criterion {'met' if R['passed'] else 'NOT met'} (point estimates; see the CIs). One human reviewer.", ""]
    else:
        L += ["- **Human review has not been done.** Version 3 is not validated. No result of this audit uses it.",
              "- The re-run of the main experiments with version 3 (grader comparison, 2×2 and the analysis of the interaction, behaviour types, difficulty baseline, "
              "added information in the internal representations, answer selection, geometry) has not been run and will not be reported as a result before the criterion is met.",
              "- All of it can be computed from stored answers and representations on the local CPU; expected GPU cost 0 (`g3_validation/G3_DESIGN.md`, section 7).", ""]
    return L
