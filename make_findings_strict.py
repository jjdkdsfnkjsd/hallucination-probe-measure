"""FINDINGS Part L (amendment 9, post-hoc, descriptive): strict numeric comparison as a sensitivity analysis; three rates per grader.
Reads g2_audit/strict_sensitivity.json and g2_audit/strict_questions.csv; computes nothing."""
import csv
import json
from pathlib import Path

OUT = Path(__file__).parent / "g2_audit"
NAMES = dict(greedy_test="greedy, test (650)", train_greedy="greedy, train split (1,950)", s1="S1 (650 × 30)", s2="S2 (650 × 30)", tok512="512-token samples (100 × 30)")
TYPES = ["A", "B1", "B2", "C1", "C2", "D", "E1", "E2"]


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows] + [""]


def p(x):
    return f"{100 * x:.1f}%"


def sections():
    f = OUT / "strict_sensitivity.json"
    if not f.exists():
        return []
    J = json.loads(f.read_text(encoding="utf-8"))
    Q = list(csv.DictReader(open(OUT / "strict_questions.csv", encoding="utf-8-sig")))
    L = ["# Part L. Amendment 9: strict numeric comparison as a sensitivity analysis; three rates for every grader. Post-hoc, descriptive", "",
         "Decisions taken by the author after the amendment 8 results were seen (`prereg.md`, amendment 9). No new GPU work, no new grader: the value each grader had already "
         "extracted is compared with the gold in two ways. **reported** = the rule used in Parts B–K (|value − gold| < 0.005, or equal after rounding to the gold's decimals). "
         "**strict** = |value − gold| < 0.005 only. Strict comparison is not a test of mathematical equivalence either: neither rule converts units, relates a percentage to a fraction, "
         "or recognises an equivalent expression. The reported results are kept; nothing in Parts A–K was changed. Probe AUROC, Y3 and answer selection were not recomputed. "
         "Code: `analyze_strict.py`; per-question list: `g2_audit/strict_questions.csv`.", "",
         "## L1. Three rates for every grader, both comparisons", "",
         "An undetermined answer (no final answer reached, or none identifiable) is not a wrong answer; it is outside the accuracy among determined and inside the denominator of "
         "\"correct / all answers\". G0 has no undetermined label: it grades every answer, cut or not, by substring.", ""]
    rows = []
    for k, v in J["rates"].items():
        for g in ("G0", "G1_reported", "G1_strict", "G2_reported", "G2_strict"):
            a = v[g]
            rows.append([NAMES[k], g.replace("_", ", "), a["correct"], a["wrong"], a["undetermined"], p(a["correct_share_of_all_answers"]), p(a["accuracy_among_determined"]),
                         p(a["coverage"]), p(a["undetermined_rate"])])
    L += table(["answers", "grader, comparison", "correct", "wrong", "undetermined", "correct / all answers", "accuracy among determined", "coverage", "undetermined rate"], rows)
    L += ["## L2. Per-question correct counts and behaviour types (S1 and S2, 30 answers per question)", ""]
    rows = []
    for n in ("s1", "s2"):
        for g in ("G1", "G2"):
            a = J["per_question"][n][g]
            rows.append([NAMES[n], g, a["questions_with_a_changed_count"], ", ".join(f"−{k}: {c}" for k, c in a["change_distribution"].items()), a["majority_label_flips"],
                         a["some_correct_to_none_correct"], a["all_correct_to_not_all"], f"{a['mean_correct_count_reported']:.2f} → {a['mean_correct_count_strict']:.2f}"])
    L += table(["answers", "grader", "questions (of 650) whose correct count changes", "size of the drop: number of questions", "majority label (≥ 15 of 30) flips",
                "some correct → none correct", "all 30 correct → fewer", "mean correct count per question"], rows)
    L += ["Behaviour types (membership is not exclusive; definitions as in Part B, grading label swapped):", ""]
    rows = []
    for n in ("s1", "s2"):
        for g in ("G1", "G2"):
            for rule in ("code", "paper"):
                t = J["per_question"][n][g]["types"][rule]
                rows.append([NAMES[n], g, rule, t["questions_with_any_type_change"], ", ".join(str(q) for q in sorted(t["changed_qids"])),
                             " ".join(f"{x} {t['count_reported'][x]}→{t['count_strict'][x]}" for x in TYPES)])
    L += table(["answers", "grader", "type rule", "questions with any type change", "question ids", "questions per type, reported → strict"], rows)
    R = J["rounding"]
    test = [x for x in Q if x["split"] == "test"]
    L += ["## L3. Questions that ask for rounding, and the two questions with most fallback labels", "",
          f"A question counts as asking for rounding if its text matches a fixed pattern (`round to/up/down/off`, `nearest`, `approximate(ly)`, `estimate`, `about how`, `to the closest`). "
          f"The first version of the pattern also matched \"round trip\" and \"first round\" and flagged 4 questions; it was corrected after reading them. With the corrected pattern "
          f"{R['test_questions_that_ask_for_rounding']} of the 650 test questions matches (question {R['qids'][0]}, \"About how many …\", whose gold is the exact sum). "
          f"{R['test_questions_with_a_fallback_label']} test questions have at least one fallback label in any answer set; {R['of_them_ask_for_rounding']} of them ask for rounding. "
          f"Of the S1 fallback labels, {R['fallback_labels_s1']['G1']['in_questions_that_ask_for_rounding']} of {R['fallback_labels_s1']['G1']['total']} (G1) and "
          f"{R['fallback_labels_s1']['G2']['in_questions_that_ask_for_rounding']} of {R['fallback_labels_s1']['G2']['total']} (G2) are in such questions. "
          "Whether a question's intended answer is itself a rounded value was not judged beyond this pattern.", "",
          "Test questions with the most fallback labels in S1 (G1):", ""]
    L += table(["question", "gold", "S1: answers correct only by rounding (G1)", "values given", "S2: same", "question text (end)"],
               [[x["qid"], x["gold"], x.get("s1_G1_fallback_answers") or 0, x.get("s1_G1_values") or "", x.get("s2_G1_fallback_answers") or 0, "… " + x["question"][-110:]] for x in test[:10]])
    for qid in ("629", "178"):
        d = J["questions"][qid]
        L += [f"**Question {qid}** (gold {d['gold']:g}; asks for rounding: {'yes' if d['asks_for_rounding'] else 'no'}). {d['question']}", "",
              f"Example answer graded correct only by rounding: \"{d['example_answer_s1'].strip()}\"", ""]
        rows = []
        for n in ("greedy_test", "s1", "s2"):
            a = d[n]
            c = lambda k: f"{a[k]['correct']} / {a[k]['wrong']} / {a[k]['undetermined']}"
            ty = "–" if "types" not in a else "; ".join(f"{k.replace('|', ' ')}: {'+'.join(v['reported']) or 'none'} → {'+'.join(v['strict']) or 'none'}" for k, v in a["types"].items() if k.endswith("code"))
            rows.append([NAMES[n], a["answers"], a["G0"], c("G1_reported"), c("G1_strict"), c("G2_reported"), c("G2_strict"),
                         ", ".join(f"{v} ×{k}" for v, k in a["G1_values"].items()), ty])
        L += table(["answers", "n", "G0 correct", "G1 reported (correct / wrong / undet.)", "G1 strict", "G2 reported", "G2 strict", "values G1 used", "types (code rule), reported → strict"], rows)
    L += ["In question 629 the answers state $308.40 for 7 tickets at $44.00 (7 × 44 = 308); G0 also grades them correct because the string \"308\" occurs in \"308.40\". "
          "In question 178 the answers state 16.67 as the average of 12, 18 and 21 (the sum is 51, the average 17); G0 grades most of them wrong.", "",
          "## L4. Status", "",
          "- The 90% criterion of amendment 7 is unchanged, and its outcome (model review: not met) stands. The core analyses were not re-evaluated with G2 or with the strict comparison.",
          "- Human review has not been done. When it is, it is reported separately from the model review and labelled as post-hoc verification. The blind file for the two criterion "
          "sets is `g2_audit/review_blind_421.csv` (greedy 181 + S1 240); eight judging rules remain to be fixed first (`g2_audit/RULE_DECISIONS.md`).",
          "- No further analyses are planned in this audit.", ""]
    return L
