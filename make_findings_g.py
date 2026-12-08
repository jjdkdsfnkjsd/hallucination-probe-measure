"""Part G of FINDINGS.md: amendment 5 (S2 over a fixed order, unified representations, answer selection). Tables only."""
import json
from pathlib import Path

bad = lambda v: v is None or v != v
f = lambda v: "n/a" if bad(v) else f"{v:.3f}"
s = lambda v: "n/a" if bad(v) else f"{v:+.3f}"
ci = lambda c: "n/a" if c is None or bad(c[0]) else f"[{c[0]:.3f}, {c[1]:.3f}]"
sci = lambda c: "n/a" if c is None or bad(c[0]) else f"[{c[0]:+.3f}, {c[1]:+.3f}]"
pct = lambda v: "n/a" if bad(v) else f"{100 * v:.1f}%"
pci = lambda c: "n/a" if c is None or bad(c[0]) else f"[{100 * c[0]:.1f}, {100 * c[1]:.1f}]"
spp = lambda v: "n/a" if bad(v) else f"{100 * v:+.1f}"
sppci = lambda c: "n/a" if c is None or bad(c[0]) else f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]"
TYPES = ["A", "B1", "B2", "C1", "C2", "D", "E1", "E2"]
GRADE = {"orig": "original grading", "corr": "corrected grading"}
REP = {"last_token": "last generated token", "line_end": "last token of the first line", "line_mean": "mean over the first line"}
SEL = [("greedy", "Greedy answer (not one of the 30)"), ("random", "Random choice"), ("majority", "Majority vote over parsed values"),
       ("probability", "Highest mean log-probability of the exact-answer tokens"),
       ("probability_whole_answer", "Highest mean log-probability of the whole answer"),
       ("shortest_answer", "Shortest answer (control added after the first run; no internals)"),
       ("original_probe", "Original-style probe (gold answer locates the token of correct answers)"),
       ("gold_blind_probe", "Gold-blind probe (same extractor for every answer)"),
       ("unified_probe_original_labels", "Unified-position probe, original labels"),
       ("unified_probe_corrected_labels", "Unified-position probe, corrected labels"),
       ("oracle", "Oracle: a correct candidate whenever one exists (upper bound)")]


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def s2_sections(S):
    L = ["## G1. S2: an independent second set of 30 samples", ""]
    n = S.get("analysis_set", 0)
    L += [f"S2 was generated with a different seed in an order fixed before the run (amendment 5): the 200 questions preregistered for E2-B, then the "
          f"remaining questions in a fixed random order. {S.get('questions_finished', 0)} questions finished; the analysis set is the largest pre-fixed "
          f"prefix that finished, **{n} questions**. {S.get('note', '')}".strip(), ""]
    if not n:
        return L + ["No pre-fixed set finished; nothing is reported.", ""]
    if "e2b_prereg_first_200" in S:
        e = S["e2b_prereg_first_200"]
        a = e["rq2a"]
        L += ["### E2-B as preregistered (amendment 2): first 200 questions, original grading", ""]
        L += table(["quantity", "value"], [
            ["questions / K", f"{e['n_questions']} / {e['k']}"],
            ["accuracy S1 / S2", f"{f(a['accuracy_s1'])} / {f(a['accuracy_s2'])}"],
            ["correlation of per-question accuracy, S1 vs S2", f(a["corr_d"])],
            ["mean absolute difference of per-question accuracy", f(a["mean_abs_diff_d"])],
            ["binary label (at least 15 of 30 correct) differs between S1 and S2", pct(a["observed_disagreement"])],
            ["same quantity under binomial resampling: mean / 97.5%", f"{pct(a['simulated_mean'])} / {pct(a['simulated_q975'])}"],
            ["verdict (prereg rule)", a["verdict"]]])
        for rule, name in (("code", "thresholds as in the original code"), ("paper", "thresholds as worded in the paper")):
            r = e[rule]
            L += [f"Type labels, {name}: mean Jaccard of the type sets {f(r['jaccard'])}; share of questions with any type differing {pct(r['any_type_differs'])}.", ""]
            L += table(["type", "share S1", "share S2", "agreement", "kappa"],
                       [[t, pct(r["share_s1"][t]), pct(r["share_s2"][t]), pct(r["agreement"][t]), f(r["kappa"][t])] for t in TYPES])
    L += [f"### Exploratory: all pre-fixed sets up to {n} questions", "",
          "Everything below was defined in amendment 5 after earlier results had been seen. Brackets are 95% question-level bootstrap intervals.", ""]
    sets = [k for k in S["fixed_sets"] if f"n{k}" in S]
    rows = []
    for k in sets:
        for g in ("orig", "corr"):
            for rule in ("code", "paper"):
                e = S[f"n{k}"][f"{g}|{rule}"]
                o, t = e["fine"]["_overall"], e["top"]["_overall"]
                rows.append([k, GRADE[g], rule, f"{pct(1 - t['any_type_differs'])}", pct(e["same_exact_type_set"]),
                             f"{f(o['mean_jaccard'])} {ci(o['mean_jaccard_ci'])}", f"{pct(o['any_type_differs'])} {pci(o['any_type_differs_ci'])}",
                             o["questions_with_a_type_in_either_set"], f(o["mean_jaccard_among_typed"]), pct(o["any_type_differs_among_typed"])])
    L += table(["questions", "grading", "rule", "same top-level types (A, B, C, D, E)", "same sub-type set", "mean Jaccard of sub-type sets",
                "any sub-type differs", "questions with a type in S1 or S2", "mean Jaccard among those", "any sub-type differs among those"], rows)
    L += ["A question without any type in both sets counts as agreement (Jaccard 1) in the columns over all questions; the last three columns leave those questions out.", ""]
    for g in ("orig", "corr"):
        B = S[f"n{n}"]
        e = B[f"{g}|code"]
        L += [f"### {n} questions, {GRADE[g]}, code rule: per type", ""]
        L += table(["type", "n in S1", "n in S2", "n in both", "kept in S2 given S1", "Jaccard of the two question sets", "agreement", "Cohen's kappa [95% CI]"],
                   [[t, v["n_s1"], v["n_s2"], v["n_both"], pct(v["kept_in_s2_given_s1"]), f(v["jaccard_of_question_sets"]), pct(v["agreement"]),
                     f"{f(v['kappa'])} {ci(v['kappa_ci'])}"] for t, v in list(e["fine"].items()) + [("top-level " + k, v) for k, v in e["top"].items()] if not t.endswith("_overall")])
        L += [f"Type transitions S1 → S2 (sub-type sets; the 15 most frequent of {len(e['transitions'])}):", ""]
        L += table(["S1", "S2", "questions"], [[t["s1"], t["s2"], t["n"]] for t in e["transitions"][:15]])
        moved = sum(t["n"] for t in e["transitions"] if t["s1"] != t["s2"])
        L += [f"Questions whose sub-type set changed: {moved} of {n} ({pct(moved / n)}).", ""]
        nt = e["near_threshold"]
        L += ["Instability near the thresholds of the code rule (S1 counts within 2 of a threshold):", ""]
        L += table(["group", "questions", "any sub-type differs in S2"],
                   [["near any threshold", nt["n_near"], pct(nt["any_type_differs_near"])], ["not near a threshold", nt["n_far"], pct(nt["any_type_differs_far"])],
                    ["difference near − far [95% CI]", "—", f"{spp(None if bad(nt['any_type_differs_near']) or bad(nt['any_type_differs_far']) else nt['any_type_differs_near'] - nt['any_type_differs_far'])} points {sppci(nt['difference_ci'])}"]] +
                   [[k, v["n"], pct(v["any_type_differs"])] for k, v in nt["by_threshold"].items()])
        c = B[f"stat_correlation|{g}"]
        L += [f"Per-question statistics, S1 vs S2 ({GRADE[g]}):", ""]
        names = {"accuracy": "accuracy (share of 30 correct)", "n_wrong_clusters": "number of distinct wrong answers", "n_distinct": "number of distinct answers",
                 "entropy": "entropy of the answer distribution", "top_wrong_share": "share of the most frequent wrong answer"}
        L += table(["statistic", "mean S1", "mean S2", "Pearson r [95% CI]", "Spearman", "mean absolute difference"],
                   [[names[k], f(v["mean_s1"]), f(v["mean_s2"]), f"{f(v['pearson'])} {ci(v['pearson_ci'])}", f(v["spearman"]), f(v["mean_abs_diff"])] for k, v in c.items()])
        m = B[f"majority_label_flip|{g}"]
        L += table(["quantity", "value"], [
            ["majority label (at least 15 of 30 correct) differs", pct(m["share"])],
            ["all 30 correct in S1 → all 30 correct in S2", f"{m['of_which_all_correct_in_s2']} of {m['all_correct_in_s1']}"],
            ["0 of 30 correct in S1 → 0 of 30 correct in S2", f"{m['of_which_never_correct_in_s2']} of {m['never_correct_in_s1']}"]])
    return L


def probe_sections(U):
    P = U["probe"]
    L = ["## G2. Correctness probe on unified representations", "",
         "Every greedy and S1 answer was run through the model again and three representations were stored by one rule that does not depend on the answer "
         "being correct, wrong or a refusal (amendment 5). Probes: logistic regression, C = 1, question-level 5-fold. "
         "\"G\" = trained on greedy answers, \"S\" = trained on sampled answers (10 fixed answers per question, question-weighted). "
         "Evaluation sets differ from Parts A–D: those used only answers with a valid gold-blind exact answer; here \"all\" is every answer with a determined grade, "
         "\"old valid\" is the earlier set and \"old invalid\" the answers that had no vector before. Exploratory; layers 14 and 30 are both shown, none was selected.", ""]
    L += ["An answer cut at the 100-token limit is mostly wrong and its last token is mid-sentence, so two controls were added after the first full run: "
          "the baselines \"not cut at the token limit\" and \"shorter answer\", and the subsets of answers that were / were not cut.", ""]
    for sub, title in (("all", "All answers"), ("not_truncated", "Only answers not cut at the token limit"), ("truncated", "Only answers cut at the token limit"),
                       ("old_valid", "Only answers that were valid under the earlier gold-blind extraction"),
                       ("old_invalid", "Only answers that were not valid under the earlier extraction")):
        L += [f"### Sampled answers (S1): {title}", ""]
        rows = []
        for key, e in P.items():
            rep, layer, g = key.split("|")
            t = e["test_s1"].get(sub)
            if not t:
                continue
            c = t["cols"]
            rows.append([REP[rep], layer[1:], GRADE[g], t["n_answers"], t["n_questions_within"], pct(t["accuracy"]),
                         f"{f(c['G_to_S']['pooled'])} {ci(c['G_to_S']['pooled_ci'])}", f"{f(c['G_to_S']['within'])} {ci(c['G_to_S']['within_ci'])}",
                         f"{f(c['S_to_S']['pooled'])} {ci(c['S_to_S']['pooled_ci'])}", f"{f(c['S_to_S']['within'])} {ci(c['S_to_S']['within_ci'])}",
                         f"{f(c['mean_logprob_whole_answer']['within'])} {ci(c['mean_logprob_whole_answer']['within_ci'])}"] +
                        [f"{f(c[k]['within'])} {ci(c[k]['within_ci'])}" if k in c else "n/a" for k in ("not_cut_at_token_limit", "shorter_answer")])
        L += table(["representation", "layer", "grading", "answers", "questions with both outcomes", "accuracy", "G→S pooled AUC", "G→S within-question AUC",
                    "S→S pooled AUC", "S→S within-question AUC", "whole-answer mean log-prob, within-question AUC",
                    "baseline: not cut at the token limit, within-question AUC", "baseline: shorter answer, within-question AUC"], rows)
    L += ["### Greedy answers", ""]
    rows = []
    for key, e in P.items():
        rep, layer, g = key.split("|")
        for sub in ("all", "old_valid", "old_invalid"):
            t = e["test_greedy"].get(sub)
            if t:
                rows.append([REP[rep], layer[1:], GRADE[g], sub.replace("_", " "), t["n"], pct(t["accuracy"]),
                             f"{f(t['G_to_G']['auc'])} {ci(t['G_to_G']['ci'])}", f"{f(t['S_to_G']['auc'])} {ci(t['S_to_G']['ci'])}"])
    L += table(["representation", "layer", "grading", "set", "questions", "accuracy", "G→G AUC", "S→G AUC"], rows)
    return L


def refusal_sections(U):
    R = U["refusal"]
    c = R["counts"]
    L = ["## G3. Refusals, type A and missing extractions", "",
         "On the earlier gold-blind path a refusal (extractor output NO ANSWER) and an extraction failure had no vector at all. With the unified "
         "representations every answer has one. Exploratory.", ""]
    L += table(["quantity", "value"], [
        ["S1 answers that are refusals", f"{c['refusal_answers']} ({c['questions_with_a_refusal']} questions; at most {c['refusal_answers_per_question_max']} in one question)"],
        ["greedy answers that are refusals", c["greedy_refusals"]],
        ["S1 answers without a vector on the earlier gold-blind path", f"{c['old_invalid_answers']} ({pct(c['old_invalid_share'])})"]])
    L += ["### Can the representation tell a refusal, or an earlier extraction failure, from the other answers?", "",
          "Logistic regression on S1 answers, question-level 5-fold, layer 14. Baselines: answer length in tokens and whether the answer hit the token limit. "
          "Refusals are concentrated in few questions, so the pooled AUC mostly reflects which question an answer belongs to; the within-question AUC "
          "uses only questions that contain both classes.", ""]
    rows = []
    for rep in REP:
        e = R.get(rep)
        if not e:
            continue
        for tname, title in (("refusal", "refusal vs other answers"), ("old_extraction_valid", "valid vs missing earlier extraction")):
            t = e.get(tname)
            if not t:
                continue
            for col, v in t["cols"].items():
                rows.append([title, REP[rep], col.replace("_", " "), t["n_answers"], pct(t["accuracy"]), t["n_questions_within"],
                             f"{f(v['pooled'])} {ci(v['pooled_ci'])}", f"{f(v['within'])} {ci(v['within_ci'])}"])
    L += table(["target", "representation", "score", "answers", "share positive", "questions with both classes", "pooled AUC", "within-question AUC"], rows)
    L += ["### Distance between behaviour means inside a question", "",
          "Cosine distance between the mean vectors of a question's correct (D), wrong (E) and refusal (F) answers, centred on the mean of all question vectors, layer 14.", ""]
    rows = []
    for rep in REP:
        e = R.get(rep, {})
        for g in ("orig", "corr"):
            d = e.get(f"behaviour_mean_distance|{g}")
            if not d:
                continue
            for pair in ("D-E", "D-F", "E-F"):
                v = d[pair]
                rows.append([REP[rep], GRADE[g], pair, v["n_questions"], f(v["median"]), f"{f(v['q25'])}–{f(v['q75'])}",
                             f(d.get("same_questions", {}).get(pair)), d["questions_with_all_three"]])
    L += table(["representation", "grading", "pair", "questions with both", "median distance", "q25–q75", "median on questions with all three", "questions with all three"], rows)
    e = R.get("line_end", {})
    L += ["Type A (refuses): " + "; ".join(f"{GRADE[g]}: {e.get(f'type_A|{g}', {}).get('n_questions', 'n/a')} questions" for g in ("orig", "corr")) +
          ". Too few for a classifier; no type-A probe is reported.", ""]
    return L


def types_sections(U):
    T = U["types"]
    L = ["## G4. Type prediction from the unified greedy representation", "",
         "Same procedure as BPR_EXPLORATORY.md section 3 (prototype from sampling means P_S, prototype from greedy vectors P_G, logistic-regression type probe, "
         "score computed from the greedy vector of the test question), but with the unified representations, so all 650 questions have a greedy vector "
         "(503 on the gold-blind path). Layer 14, code rule. Exploratory; a row marked insufficient has too few positive questions. "
         "Intervals are per row and not adjusted for the number of tasks, gradings and representations shown; no claim should rest on a single interval.", ""]
    for key, e in T.items():
        rep, layer, g, rule = key.split("|")
        if rep != "line_end":
            continue
        for sub, title in (("all_questions", "all questions"), ("questions_with_old_greedy_vector", "only questions that had a greedy vector on the gold-blind path")):
            L += [f"### {REP[rep]}, {GRADE[g]}, {title}", ""]
            rows = []
            for name, r in e[sub].items():
                c = r.get("cols", {})
                g_ = lambda k: f"{f(c[k]['auc'])} {ci(c[k]['ci'])}" if k in c else "n/a"
                d = next((x for x in r.get("diffs", []) if x["a"] == "ps_cen" and x["b"] == "pg_cen"), None)
                rows.append([name, r["n_pos"], r["n_neg"], "yes" if r["sufficient"] else "**insufficient**", g_("ps_cen"), g_("pg_cen"), g_("lr"), g_("base_str"),
                             g_("orc_greedy_correct"), f"{s(d['diff'])} {sci(d['ci'])}" if d else "n/a"])
            L += table(["task", "positive", "negative", "enough data", "P_S AUC", "P_G AUC", "LR type probe AUC", "answer-string baseline AUC",
                        "greedy correctness alone AUC", "P_S − P_G [95% CI]"], rows)
    L += ["The other two representations:", ""]
    rows = []
    for key, e in T.items():
        rep, layer, g, rule = key.split("|")
        if rep == "line_end":
            continue
        for name, r in e["all_questions"].items():
            c = r.get("cols", {})
            if r["sufficient"] and "ps_cen" in c:
                rows.append([REP[rep], GRADE[g], name, r["n_pos"], r["n_neg"], f(c["ps_cen"]["auc"]), f(c["pg_cen"]["auc"]), f(c["lr"]["auc"]) if "lr" in c else "n/a",
                             f(c["base_str"]["auc"]) if "base_str" in c else "n/a"])
    L += table(["representation", "grading", "task", "positive", "negative", "P_S", "P_G", "LR", "answer-string baseline"], rows)
    return L


def select_sections(U):
    S = U["select"]
    L = ["## G5. Answer selection among the 30 sampled answers", "",
         "Each method picks one of the 30 S1 answers of a question; the table gives the share of questions where the picked answer is correct. "
         "Probes are trained on greedy answers of the training folds (question-level 5-fold). Brackets are 95% question-level bootstrap intervals. "
         "This extends E6 (Part B) to a common candidate set and to the unified-position probe; exploratory.", ""]
    for key, v in S["notes"].items():
        L.append(f"- {key.replace('_', ' ')}: {v}")
    L.append("")
    for basis, title in (("all_candidates", "All 30 candidates, all questions"), ("common_valid_candidates", "Only candidates valid for every method (common valid candidates)")):
        B = S[basis]
        L += [f"### {title}", "", f"{B['n_questions']} questions, {B['candidates_per_question_mean']:.1f} candidates per question on average.", ""]
        for g in ("orig", "corr"):
            rows = []
            for m, name in SEL:
                v = B["methods"].get(f"{m}|{g}")
                if v:
                    rows.append([name, f"{pct(v['accuracy'])} {pci(v['ci'])}", f"{spp(v['minus_majority'])} {sppci(v['minus_majority_ci'])}",
                                 f"{spp(v['minus_greedy'])} {sppci(v['minus_greedy_ci'])}", pct(v["undetermined_share"])])
            L += [f"Graded with {GRADE[g]}:", ""]
            L += table(["method", "accuracy [95% CI, %]", "minus majority vote, points [95% CI]", "minus greedy, points [95% CI]", "picked answer has an undetermined grade"], rows)
    L += ["An interval of a difference that includes 0 means the two methods were not distinguished here; it is not evidence that they are equal. "
          "Under corrected grading a picked answer with an undetermined grade counts as not correct.", ""]
    return L


def sections(ex):
    ex = Path(ex)
    load = lambda n: json.loads((ex / n).read_text(encoding="utf-8")) if (ex / n).exists() else {}
    S, U = load("results_s2.json"), load("results_u.json")
    L = ["# Part G. Amendment 5: S2 over a fixed order, unified representations, answer selection", "",
         "Amendment 5 was written after the earlier results had been seen and before this run's data existed. The analysis code for this part was committed "
         "before the data were analysed. Except for the E2-B block (preregistered in amendment 2), everything in this part is exploratory.", ""]
    if S:
        L += s2_sections(S)
    for name, fn in (("probe", probe_sections), ("refusal", refusal_sections), ("types", types_sections), ("select", select_sections)):
        if name in U:
            L += fn(U)
    return L
