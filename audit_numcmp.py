#!/usr/bin/env python
"""ORGAD-AUDIT, amendment 8: audit of the number parsing and numeric comparison shared by G1 and G2. POST-HOC.

  python audit_numcmp.py <greedy> <s1> <extra with s2> <train run> <tok run 1> <tok run 2>

Changes nothing: numparse.py, analyze_ext.annotate and grade_g2.py are imported as they are. Part 1 records what the functions actually
return on fixed cases (no assertion decides the outcome; a column says what a strict reading would expect). Part 2 counts, in the stored
answers, the labels that depend on the rounding fallback of same_number. Writes g2_audit/numcmp_*.{json,md,csv}.
"""
import csv
import inspect
import json
import sys
from collections import Counter
from pathlib import Path

import analyze_ext as AX
import analyze_x as X
import grade_g2
import numparse
from grade_g2 import final_answer, grade
from numparse import last_number, numbers, parse_answer, same_number

OUT = Path(__file__).parent / "g2_audit"


def g1_value(exact_u, valid_u, scope):
    """The value G1 uses, by the same steps as analyze_ext.annotate (which works on records)."""
    rec = [dict(label=0.0, samples=[dict(text=scope, valid_u=valid_u, exact_u=exact_u)])]
    AX.annotate(rec, False)
    s = rec[0]["samples"][0]
    return s["final_value"], s["final_src"]


# value, gold, what a strict reading (same value, tolerance below half of the last printed digit of the gold) expects
COMPARE = [
    (12, 12, 1, "identical"), (120, 12, 0, "ten times the gold"), (12.4, 12, 0, "integer gold, off by 0.4"), (11.6, 12, 0, "integer gold, off by 0.4"),
    (12.5, 12, 0, "integer gold, off by 0.5 (Python rounds half to even)"), (11.5, 12, 0, "integer gold, off by 0.5"), (12.004, 12, 1, "inside the 0.005 tolerance"),
    (12.006, 12, 0, "just outside 0.005"), (0.49, 0, 0, "gold 0, value 0.49"), (-0.49, 0, 0, "gold 0, value -0.49"), (0.14, 0.1, 0, "gold 0.1, value 0.14"),
    (0.06, 0.1, 0, "gold 0.1, value 0.06"), (0.149, 0.15, 1, "gold 0.15, value 0.149 (inside 0.005)"), (0.154, 0.15, 1, "gold 0.15, value 0.154 (inside 0.005)"),
    (0.156, 0.15, 0, "gold 0.15, value 0.156"), (-12, 12, 0, "sign differs"), (-12, -12, 1, "negative gold"), (-12.4, -12, 0, "negative gold, off by 0.4"),
    (1200, 1200, 1, "large integer"), (1200.4, 1200, 0, "large integer gold, off by 0.4"), (33.33, 33.333333, 1, "gold with many decimals, value rounded to 2 (difference 0.0033, inside 0.005)"), (33.3, 33.333333, 0, "gold with many decimals, value rounded to 1"),
    (33.3333, 33.333333, 1, "gold with many decimals, value rounded to 4 (inside 0.005)"), (0.5, 50, 0, "fraction against percent"), (50, 0.5, 0, "percent against fraction"),
    (1.5, 150, 0, "dollars against cents"), (None, 12, None, "no value"),
]
# text, expected list of values under a plain reading
PARSE = [
    ("12", [12]), ("-12", [-12]), ("The answer is -12.", [-12]), ("10 - 12 = -2", [10, 12, -2]), ("10 -2", [10, 2]), ("10-2", [10, 2]), ("x - 5", [5]),
    ("3.14", [3.14]), (".5", [0.5]), ("0.5", [0.5]), ("12.", [12]), ("1/2", [0.5]), ("3 / 4", [0.75]), ("1 1/2", [1.5]), ("12/25/2020", ["a date, no number"]),
    ("1e3", [1000]), ("1.5e-3", [0.0015]), ("2 x 10^3", [2000]), ("50%", [50]), ("0.5%", [0.5]), ("1,234", [1234]), ("1,234,567.89", [1234567.89]),
    ("12,5", [12.5, "or 12 and 5"]), ("1,23", [1, 23]), ("$1,200.50", [1200.5]), ("$-5", [-5]), ("150pages", [150]), ("150 pages", [150]), ("x2", []), ("2x", [2]),
    ("step 3: 4 + 5 = 9 apples", [3, 4, 5, 9]), ("nine", [9]), ("1:00 pm", ["a time"]), ("5-6 hours", [5, 6]), ("3rd", [3]), ("(12)", [12]), ("12)", [12]),
    ("= 8.5, so 8 games", [8.5, 8]), ("1.5.3", ["unclear"]), ("≈ 20", [20]), ("7 1/2 cups", [7.5]), ("1 000", [1000, "or 1 and 0"]),
]
# extraction string -> value used by G1 for a short extracted answer
EXTRACT = ["12", "12 apples", "$1,200", "4 + 5 = 9", "9 (4 + 5)", "6 doctors and 16 nurses", "12 and 12", "between 5 and 6", "-3", "50%", "1/2 cup", "1.5e3",
           "nine", "NO ANSWER", "", "10 chefs are left, and 13 waiters are left", "2.5 dozen or 30 eggs", "12.0", "12 km (7 miles)", "x = 6.5"]
# (extraction string, valid flag, scope text): the path through annotate, including the last-number fallback
FALLBACK = [
    ("12 apples", 1, "She has 12 apples. 20 - 8 = 12", "extraction valid: the string decides"),
    ("6 doctors and 16 nurses", 1, "There are 6 doctors and 16 nurses left.", "extraction valid but two numbers: parse fails, last number of the scope is used"),
    ("twelve", 1, "She has twelve apples, 3 more than Tom.", "extraction valid, no digit in it: last number of the scope is used"),
    ("12", 0, "She gives away 8 of her 20 apples.", "extraction not valid: last number of the scope is used"),
    ("NO ANSWER", 1, "The problem cannot be solved with 3 unknowns.", "extraction says NO ANSWER: last number of the scope is used"),
    ("", 0, "It cannot be determined.", "no number anywhere: undetermined"),
    ("12", 0, "Total cost = $1200 +", "cut text: the last number of the scope is an unfinished step"),
    ("4 + 5 = 9", 1, "4 + 5 = 9 apples in total", "an equation as extraction string: number after '='"),
    ("12 km (7 miles)", 1, "It is 12 km (7 miles).", "two different numbers with units: parse fails, last number of the scope is used"),
]
# whole answers for G2 (text, question, cut)
G2CASES = [
    ("She has 12 apples left. (20 - 8)", "Lisa had 20 apples and gave away 8. How many are left?", 0),
    ("20 - 8 = 12.4, so about 12 apples.", "Lisa had 20 apples and gave away 8. How many are left?", 0),
    ("The total is 1,200 dollars.", "How much in total?", 0), ("The answer is -3 degrees.", "What is the temperature?", 0),
    ("The share is 50%.", "What share?", 0), ("He needs 1/2 cup.", "How much?", 0), ("That is 1.5e3 units.", "How many units?", 0),
    ("There are 6 doctors and 16 nurses left.", "11 doctors and 18 nurses; 5 doctors and 2 nurses quit. How many are left?", 0),
    ("Nine cupcakes were eaten.", "How many were eaten?", 0), ("First, 4 * 3 = 12. Then we add", "How many?", 1),
    ("Therefore, the total is 4 * 3 = 12 apples and", "How many?", 1), ("It cannot be determined.", "How many?", 0),
]


def f(v):
    return "None" if v is None else repr(round(v, 6)) if isinstance(v, float) else repr(v)


def unit_tests():
    res = dict(same_number=[], numbers=[], parse_answer=[], g1_path=[], g2_final_answer=[])
    for x, gold, strict, what in COMPARE:
        got = same_number(None if x is None else float(x), float(gold))
        first = None if x is None else int(abs(x - gold) < 0.005)
        res["same_number"].append(dict(value=x, gold=gold, case=what, returned=got, first_condition_abs_below_0_005=first,
                                       decided_by="no value" if x is None else "first condition" if first else "rounding fallback" if got == 1 else "both conditions fail",
                                       strict_reading=strict, differs_from_strict_reading=got != strict))
    for text, expect in PARSE:
        got = [round(v, 6) for _, _, v in numbers(text)]
        exp_num = [e for e in expect if not isinstance(e, str)]
        res["numbers"].append(dict(text=text, returned=got, plain_reading=expect, last_number=None if not got else got[-1],
                                   differs_from_plain_reading=got != [round(float(e), 6) for e in exp_num] or any(isinstance(e, str) for e in expect) and bool(got)))
    for s in EXTRACT:
        res["parse_answer"].append(dict(extraction_string=s, returned=parse_answer(s), numbers=[round(v, 6) for _, _, v in numbers(s)]))
    for exact, valid, scope, what in FALLBACK:
        v, src = g1_value(exact, valid, scope)
        res["g1_path"].append(dict(extraction_string=exact, extraction_valid=valid, scope=scope, case=what, value_used=v, source=src))
    for text, q, cut in G2CASES:
        r = final_answer(text, q, bool(cut))
        res["g2_final_answer"].append(dict(answer=text, cut=cut, value=r["value"], rule=r["rule"], confidence=r["confidence"]))
    return res


def strict(v, gold):
    return None if v is None else int(abs(v - gold) < 0.005)


def data_counts(gdir, sdir, ex, tdir, kdirs):
    sets = dict(greedy_test=(X.load_recs(gdir, "greedy"), False), train_greedy=(X.load_recs(tdir, "train"), False), s1=(X.load_recs(sdir, "s1"), True),
                s2=(X.load_recs(ex, "s2"), True), tok512=([r for d in kdirs for r in X.load_recs(d, "tok")], True))
    res, rows = {}, []
    for name, (recs, first_line) in sets.items():
        AX.annotate(recs, first_line)
        n = sum(len(r["samples"]) for r in recs)
        out = dict(answers=n, gold_is_integer=sum(float(r["label"]).is_integer() for r in recs), questions=len(recs))
        cov = {}
        for cutflag in ("all", 0, 1):
            S = [(r, s) for r in recs for s in r["samples"] if cutflag == "all" or int(bool(s["hit_max"])) == cutflag]
            cov[f"cut={cutflag}"] = dict(answers=len(S))
        for g in ("G1", "G2"):
            c = Counter()
            for r in recs:
                for k, s in enumerate(r["samples"]):
                    if g == "G1":
                        v, labv = s["final_value"], s["corr"]
                    else:
                        if "g2v" not in s:
                            lab2, info = grade(s["text"], r["question"], r["label"], s["hit_max"])
                            s["g2v"], s["g2lab"] = info["value"], lab2
                        v, labv = s["g2v"], s["g2lab"]
                    st = strict(v, r["label"])
                    c["determined"] += v is not None
                    c["correct"] += labv == 1
                    c["correct_strict"] += st == 1
                    if labv == 1 and st == 0:
                        c["correct_only_by_rounding_fallback"] += 1
                        rows.append(dict(set=name, grader=g, qid=r["qid"], sample=k, gold=r["label"], value=v, abs_difference=abs(v - r["label"]),
                                         G0=int(s["correct"]), cut=int(bool(s["hit_max"])), question=r["question"].strip(), answer=s["text"].replace("</s>", "")))
                    if labv == 0 and st == 1:
                        c["strict_correct_but_label_wrong"] += 1
            det = c["determined"]
            out[g] = dict(determined=det, coverage=det / n, undetermined=n - det, undetermined_rate=1 - det / n, correct=c["correct"], correct_strict=c["correct_strict"],
                          correct_only_by_rounding_fallback=c["correct_only_by_rounding_fallback"],
                          share_of_correct_labels_that_depend_on_the_fallback=c["correct_only_by_rounding_fallback"] / max(1, c["correct"]),
                          accuracy_among_determined=c["correct"] / max(1, det), accuracy_among_determined_strict=c["correct_strict"] / max(1, det),
                          strict_correct_but_label_wrong=c["strict_correct_but_label_wrong"])
        out["G0"] = dict(determined=n, coverage=1.0, undetermined=0, undetermined_rate=0.0, correct=sum(s["correct"] for r in recs for s in r["samples"]))
        # coverage by cut
        for g, key in (("G1", "final_value"), ("G2", "g2v")):
            for cf in (0, 1):
                S = [s for r in recs for s in r["samples"] if int(bool(s["hit_max"])) == cf]
                out[g][f"coverage_cut={cf}"] = dict(answers=len(S), determined=sum(s[key] is not None for s in S),
                                                    coverage=sum(s[key] is not None for s in S) / max(1, len(S)))
        # questions affected, and the difference by size
        fb = [x for x in rows if x["set"] == name]
        for g in ("G1", "G2"):
            d = [x["abs_difference"] for x in fb if x["grader"] == g]
            out[g]["fallback_abs_difference"] = dict(n=len(d), below_0_05=sum(v < 0.05 for v in d), from_0_05_to_0_25=sum(0.05 <= v < 0.25 for v in d),
                                                     from_0_25_to_0_5=sum(0.25 <= v <= 0.5 for v in d), above_0_5=sum(v > 0.5 for v in d),
                                                     questions=len({x["qid"] for x in fb if x["grader"] == g}),
                                                     G0_correct_among_them=sum(x["G0"] for x in fb if x["grader"] == g))
        res[name] = out
        print(name, {g: (out[g]["determined"], round(out[g]["coverage"], 3), out[g].get("correct"), out[g].get("correct_strict"), out[g].get("correct_only_by_rounding_fallback"),
                         out[g].get("strict_correct_but_label_wrong")) for g in ("G0", "G1", "G2")}, flush=True)
    with open(OUT / "numcmp_rounding_fallback_cases.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    # the reviewer-derived grade of amendment 7 also went through same_number
    p = OUT / "review_scored_model.csv"
    if p.exists():
        R = list(csv.DictReader(open(p, encoding="utf-8-sig")))
        ch = [x for x in R if x["reviewer_final_answer"] != "" and x["reviewer_grade"] == "1" and abs(float(x["reviewer_final_answer"]) - float(x["gold"])) >= 0.005]
        res["model_review"] = dict(items=len(R), reviewer_grade_correct_only_by_rounding_fallback=len(ch), review_ids=[x["review_id"] for x in ch],
                                   note="criterion (i) of amendment 7 (extraction agreement) compares values with |difference| < 0.005 and does not use the fallback")
    return res


def md(u, d):
    def table(head, rows):
        return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows] + [""]
    L = ["# Audit of the number parsing and numeric comparison used by G1 and G2 (amendment 8, post-hoc)", "",
         "The functions are imported unchanged; the tables record what they return. \"strict reading\" / \"plain reading\" is what a reader would expect, "
         "given for comparison only.", "", "## 1. `numparse.same_number(value, gold)`", "",
         "Rule: correct if |value − gold| < 0.005; otherwise correct if value and gold are equal after rounding both to the number of decimals of the gold "
         "(0 decimals for an integer gold).", ""]
    L += table(["value", "gold", "case", "returned", "first condition", "decided by", "strict reading", "differs"],
               [[x["value"], x["gold"], x["case"], x["returned"], x["first_condition_abs_below_0_005"], x["decided_by"], x["strict_reading"],
                 "**yes**" if x["differs_from_strict_reading"] else ""] for x in u["same_number"]])
    L += ["## 2. `numparse.numbers(text)` (all numbers; `last_number` is the last of them)", ""]
    L += table(["text", "returned", "plain reading", "differs"], [[f"`{x['text']}`", x["returned"], x["plain_reading"], "**yes**" if x["differs_from_plain_reading"] else ""] for x in u["numbers"]])
    L += ["## 3. `numparse.parse_answer(extraction string)` (G1: value of the extraction string)", ""]
    L += table(["extraction string", "numbers found", "returned"], [[f"`{x['extraction_string']}`", x["numbers"], x["returned"]] for x in u["parse_answer"]])
    L += ["## 4. G1 path through `analyze_ext.annotate`, including the last-number fallback", ""]
    L += table(["extraction string", "valid", "scope text", "case", "value used", "source"],
               [[f"`{x['extraction_string']}`", x["extraction_valid"], f"`{x['scope']}`", x["case"], x["value_used"], x["source"]] for x in u["g1_path"]])
    L += ["## 5. G2 `grade_g2.final_answer` on the same kinds of input", ""]
    L += table(["answer", "cut", "value", "rule", "confidence"], [[f"`{x['answer']}`", x["cut"], x["value"], x["rule"], x["confidence"]] for x in u["g2_final_answer"]])
    if d:
        L += ["## 6. Stored answers: labels that depend on the rounding fallback", "",
              "correct (strict) = |value − gold| < 0.005 only (`corr_strict` in `annotate`). The difference to the reported label is exactly the rounding fallback.", ""]
        L += table(["answers", "grader", "determined", "correct (reported)", "correct (strict)", "correct only by rounding fallback", "share of correct labels", "questions involved",
                    "|value − gold|: < 0.05 / 0.05–0.25 / 0.25–0.5 / > 0.5"],
                   [[k, g, v[g]["determined"], v[g]["correct"], v[g]["correct_strict"], v[g]["correct_only_by_rounding_fallback"],
                     f"{100 * v[g]['share_of_correct_labels_that_depend_on_the_fallback']:.2f}%", v[g]["fallback_abs_difference"]["questions"],
                     " / ".join(str(v[g]["fallback_abs_difference"][x]) for x in ("below_0_05", "from_0_05_to_0_25", "from_0_25_to_0_5", "above_0_5"))]
                    for k, v in d.items() if k != "model_review" for g in ("G1", "G2")])
        L += ["## 7. Coverage of every grader", "", "coverage = answers that get a label (correct or wrong) / all answers.", ""]
        L += table(["answers", "grader", "all answers", "determined", "coverage", "undetermined", "undetermined rate", "coverage, complete answers", "coverage, cut answers"],
                   [[k, g, v["answers"], v[g]["determined"], f"{100 * v[g]['coverage']:.1f}%", v[g]["undetermined"], f"{100 * v[g]['undetermined_rate']:.1f}%",
                     "100.0%" if g == "G0" else f"{100 * v[g]['coverage_cut=0']['coverage']:.1f}% of {v[g]['coverage_cut=0']['answers']}",
                     "100.0%" if g == "G0" else f"{100 * v[g]['coverage_cut=1']['coverage']:.1f}% of {v[g]['coverage_cut=1']['answers']}"]
                    for k, v in d.items() if k != "model_review" for g in ("G0", "G1", "G2")])
        if "model_review" in d:
            m = d["model_review"]
            L += [f"Model review of amendment 7: of {m['items']} reviewed answers, the reviewer-derived grade was \"correct\" only through the rounding fallback in "
                  f"{m['reviewer_grade_correct_only_by_rounding_fallback']} (review ids {m['review_ids']}). {m['note']}.", ""]
    return "\n".join(L)


def main():
    u = unit_tests()
    d = data_counts(*sys.argv[1:5], [Path(p) for p in sys.argv[5:]]) if len(sys.argv) > 5 else None
    src = dict(numparse=inspect.getsource(numparse), grade_g2=inspect.getsource(grade_g2))
    uses = dict(grade_g2_imports=[ln for ln in src["grade_g2"].splitlines() if ln.startswith(("from numparse", "import numparse"))],
                grade_g2_same_number_is_numparse=grade_g2.same_number is numparse.same_number, grade_g2_numbers_is_numparse=grade_g2.numbers is numparse.numbers,
                analyze_ext_same_number_is_numparse=AX.same_number is numparse.same_number)
    (OUT / "numcmp_audit.json").write_text(json.dumps(dict(unit_tests=u, data=d, shared_functions=uses), indent=1, default=str), encoding="utf-8")
    (OUT / "NUMCMP_AUDIT.md").write_text(md(u, d), encoding="utf-8")
    print(uses)
    for x in u["same_number"]:
        print(f"same_number({x['value']}, {x['gold']}) = {x['returned']}  [{x['decided_by']}] strict {x['strict_reading']}  {'<-- differs' if x['differs_from_strict_reading'] else ''}")
    for x in u["numbers"]:
        if x["differs_from_plain_reading"]:
            print("numbers", repr(x["text"]), "->", x["returned"], " plain:", x["plain_reading"])
    for x in u["parse_answer"]:
        print("parse_answer", repr(x["extraction_string"]), "->", x["returned"])
    for x in u["g1_path"]:
        print("G1", repr(x["extraction_string"]), x["extraction_valid"], repr(x["scope"]), "->", x["value_used"], x["source"])
    for x in u["g2_final_answer"]:
        print("G2", repr(x["answer"]), "->", x["value"], "|", x["rule"])


if __name__ == "__main__":
    main()
