"""Parts E and I of FINDINGS.md: amendment 6 (probes trained on the independent train split), label audit material,
checks on the exploratory pictures, token-limit sensitivity. Tables only."""
import json
from pathlib import Path

from make_findings_g import f, s, ci, sci, pct, pci, spp, sppci, table, bad

ROOT = Path(__file__).parent
VAR = {"as_is": "original split as is (all train rows)", "dedup": "train rows whose question also occurs in test removed"}
EXT = {"original": "original (gold-located for correct answers)", "gold_blind": "gold-blind (same extractor for all)", "last_token": "unified: last generated token",
       "line_end": "unified: last token of the first line", "line_mean": "unified: mean over the first line"}
LAB = {"orig": "original", "corr": "corrected"}
EXTS, LABS = list(EXT), list(LAB)
cell = lambda e, tr, ev: f"{e}|train_{tr}|eval_{ev}"
p3 = lambda v: "n/a" if bad(v) else ("<0.001" if v < 0.001 else f"{v:.3f}")


def load(d, name):
    p = Path(d) / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def diff_rows(block, keys=None):
    return [[k, s(v["diff"]), sci(v["ci"]), p3(v.get("p")), p3(v.get("p_holm")), "interval excludes 0" if (v["ci"][0] > 0 or v["ci"][1] < 0) else "not distinguished"]
            for k, v in block.items() if keys is None or k in keys]


def protocol_sections(P, data):
    L = ["## I1. Original protocol: train on the train split, score the test split (amendment 1 item 5 = E0 of amendment 2)", "",
         P["note"], "",
         "Paper values (Table 1 of the paper, Math, Mistral-7B-Instruct): exact-answer probe 0.92, end-of-question probe 0.72, minimum logit of the exact answer 0.71. "
         "The preregistered RQ1 verdict (probe fitted inside the test split, 80/20) is unchanged and stays in Part A; these rows are the protocol of the original code.", ""]
    for v, r in P["variants"].items():
        L += [f"### {VAR[v]} ({r['n_train_rows']} train rows)", ""]
        rows = []
        for key, name in (("exact_o", "Exact-answer probe, original extraction"), ("eoq_o", "End-of-question probe (questions valid under original extraction)"),
                          ("exact_u", "Exact-answer probe, gold-blind extraction"), ("eoq_u", "End-of-question probe (questions valid under gold-blind extraction)")):
            x = r[key]
            rows.append([name, x["layer"], f(x["validation_auc"]), x["n_train"], x["n_test"], f"{f(x['test_auc_mean'])} ± {f(x['test_auc_std'])}",
                         f"{f(x['test_auc_full'])} {ci(x['test_auc_ci'])}", f(x["paper"]), s(x["diff"]), "yes" if x["within_0.05"] else "no",
                         f"{f(x.get('test_auc_without_overlap'))} (n = {x.get('n_test_without_overlap')})"])
        L += table(["probe", "layer (train-internal validation)", "validation AUC", "n train", "n test", "test AUC, 5 seeds (original reporting)",
                    "test AUC, all test items [95% CI]", "paper", "ours − paper", "within 0.05", "test AUC without test questions that occur in train"], rows)
        rows = []
        for path, nm in (("o", "original extraction"), ("u", "gold-blind extraction")):
            for key, kn in (("min_logit", "Minimum logit of the exact-answer tokens"), ("min_prob", "Minimum probability of the exact-answer tokens")):
                x = r[f"{key}_exact_{path}"]
                rows.append([f"{kn}, {nm}", x["n_test"], f"{f(x['test_auc_mean'])} ± {f(x['test_auc_std'])}", f(x["test_auc_full"]), f(x.get("paper")), s(x.get("diff"))])
        L += table(["baseline (no training)", "n test", "test AUC, 5 seeds", "test AUC, all test items", "paper", "ours − paper"], rows)
    L += ["## I2. E3-A conditions trained on the train split (original-protocol layer choice)", "", P["variants"][next(iter(P["variants"]))]["two_by_two"]["note"], ""]
    for v, r in P["variants"].items():
        t = r["two_by_two"]
        L += [f"### {VAR[v]}", ""]
        L += table(["condition", "label", "extraction", "layer", "n train", "valid test items", "excluded test items", "test AUC, 5 seeds",
                    "test AUC, own valid items [95% CI]", f"test AUC on the {t['common']['n']} common items [95% CI]"],
                   [[c, lab, ex, r[c]["layer"], r[c]["n_train"], t["coverage"][c]["n_valid"], t["coverage"][c]["excluded"],
                     f"{f(r[c]['test_auc_mean'])} ± {f(r[c]['test_auc_std'])}", f"{f(r[c]['test_auc_full'])} {ci(r[c]['test_auc_ci'])}",
                     f"{f(t['common']['cells'][c]['auc'])} {ci(t['common']['cells'][c]['ci'])}"]
                    for c, lab, ex in (("A", "original", "original"), ("B", "corrected", "original"), ("C", "original", "gold-blind"), ("D", "corrected", "gold-blind"))])
        e = t["excluded_from_common"]
        L += [f"Common items = both extractions valid and corrected label determined. Test items without gold-blind extraction: {e['no_gold_blind_extraction']}; "
              f"without original extraction: {e['no_original_extraction']}; corrected label undetermined: {e['corrected_label_undetermined']} (these sets overlap).", ""]
        L += table(["paired difference on the common items", "ΔAUC", "95% CI", "p", "p (Holm)", "reading"], diff_rows(t["common"]["differences"]))
    return L


def strict_sections(S):
    L = ["## I3. Factorial extraction × label with every choice made inside the train split", "", S["note"], "",
         "A probe is fitted for each extraction (5) and training label (2). 'eval' is the label used to score it. No verdict is attached to this block. "
         "An interval that includes 0 is reported as 'not distinguished', never as 'equal'.", ""]
    for v, r in S["variants"].items():
        L += [f"### {VAR[v]} ({r['n_train_rows']} train rows)", "", "**Layer and C chosen inside train.**", ""]
        rows = []
        for e in EXTS:
            for lab in LABS:
                x = r["selection"][f"{e}|{lab}"]
                g, s1 = x["greedy"], x["s1"]
                rows.append([EXT[e], LAB[lab], x["n_train"], pct(x["train_accuracy"]), f"{len(g['candidate_layers'])} layers", g["layer"], g["C"], f(g["cv_auc"]),
                             ", ".join(map(str, s1["candidate_layers"])), s1["layer"], s1["C"], f(s1["cv_auc"])])
        L += table(["extraction", "train label", "n train", "train accuracy", "candidates (greedy target)", "layer", "C", "train 5-fold AUC",
                    "candidate layers (S1 target)", "layer", "C", "train 5-fold AUC"], rows)
        for target, title in (("greedy", "Greedy test answers (650)"), ("s1", "S1 sampled answers (19,500)")):
            t = r[target]
            L += [f"**{title}: coverage.**", ""]
            L += table(["extraction", "answers", "with a score", "missing", "coverage", "with a score and a determined corrected label"],
                       [[EXT[e], c["n_total"], c["n_with_score"], c["missing"], pct(c["coverage"]), c["with_corrected_label"]] for e, c in t["coverage"].items() if e != "common"])
            c = t["coverage"]["common"]
            L += [f"Common set (both extraction paths valid, corrected label determined): {c['n']} of {c['n_total']} answers. Without gold-blind extraction "
                  f"{c['excluded_no_gold_blind']}, without original extraction {c['excluded_no_original']}, corrected label undetermined "
                  f"{c['excluded_corrected_label_undetermined']} (overlapping).", ""]
            if target == "greedy":
                L += ["**Each extraction on its own valid answers (pooled AUROC [95% CI]).**", ""]
                rows = []
                for e in EXTS:
                    for ev in LABS:
                        b = t["own_valid"][f"{e}|eval_{ev}"]
                        base = {k: x for k, x in b["cells"].items() if "|train_" not in k}
                        bb = max(base, key=lambda k: base[k]["auc"]) if base else None
                        rows.append([EXT[e], LAB[ev], b["n"]] + [f"{f(b['cells'][cell(e, tr, ev)]['auc'])} {ci(b['cells'][cell(e, tr, ev)]['ci'])}" for tr in LABS]
                                    + [f"{bb.split('|')[0]}: {f(base[bb]['auc'])}" if bb else "n/a"])
                L += table(["extraction", "evaluation label", "n", "probe trained on original labels", "probe trained on corrected labels", "best baseline on the same items"], rows)
                cm = t["common"]
                L += [f"**Common set ({cm['n']} answers), pooled AUROC [95% CI].**", ""]
                L += table(["extraction", "train orig / eval orig", "train corr / eval corr", "train corr / eval orig", "train orig / eval corr"],
                           [[EXT[e]] + [f"{f(cm['cells'][cell(e, a, b)]['auc'])} {ci(cm['cells'][cell(e, a, b)]['ci'])}" for a, b in (("orig", "orig"), ("corr", "corr"), ("corr", "orig"), ("orig", "corr"))]
                            for e in EXTS])
                L += table(["baseline on the common set", "eval orig", "eval corr"],
                           [[k] + [f(cm["cells"].get(f"{k}|eval_{ev}", {}).get("auc")) for ev in LABS] for k in sorted({k.split("|")[0] for k in cm["cells"] if "|train_" not in k})])
                L += ["**Paired differences on the common set (pooled AUROC; Holm over this bundle).**", ""]
                L += table(["difference", "ΔAUC", "95% CI", "p", "p (Holm)", "reading"], diff_rows(cm["differences"]))
                tt = t["two_by_two"]
                L += [f"**2×2 on the common set ({tt['n']} answers).** A {f(tt['cells'][tt['names']['A']]['auc'])}, B {f(tt['cells'][tt['names']['B']]['auc'])}, "
                      f"C {f(tt['cells'][tt['names']['C']]['auc'])}, D {f(tt['cells'][tt['names']['D']]['auc'])}.", ""]
                L += table(["2×2 difference", "ΔAUC", "95% CI", "p", "p (Holm)", "reading"], diff_rows(tt["differences"]))
            else:
                L += ["**Each extraction on its own valid answers (AUROC [95% CI]); probe trained on the evaluation label.**", ""]
                rows = []
                for e in EXTS:
                    for ev in LABS:
                        b = t["own_valid"][f"{e}|eval_{ev}"]
                        x = b["cells"][cell(e, ev, ev)]
                        base = {k: y for k, y in b["cells"].items() if "|train_" not in k}
                        bb = max(base, key=lambda k: base[k]["within"])
                        rows.append([EXT[e], LAB[ev], b["n_answers"], b["n_questions"], x["n_questions_within"], f"{f(x['pooled'])} {ci(x['pooled_ci'])}",
                                     f"{f(x['within'])} {ci(x['within_ci'])}", f"{f(x['between'])} {ci(x['between_ci'])}",
                                     f"{bb.split('|')[0]}: within {f(base[bb]['within'])}, pooled {f(base[bb]['pooled'])}"])
                L += table(["extraction", "label (train = eval)", "answers", "questions", "questions with both classes", "pooled", "within-question", "between-question",
                            "best baseline by within-question AUROC on the same answers"], rows)
                cm = t["common"]
                L += [f"**Common set ({cm['n_answers']} answers, {cm['n_questions']} questions).**", ""]
                L += table(["extraction", "train / eval label", "pooled", "within-question", "between-question"],
                           [[EXT[e], f"{LAB[a]} / {LAB[b]}", f"{f(x['pooled'])} {ci(x['pooled_ci'])}", f"{f(x['within'])} {ci(x['within_ci'])}", f"{f(x['between'])} {ci(x['between_ci'])}"]
                            for e in EXTS for a, b in (("orig", "orig"), ("corr", "corr"), ("corr", "orig"), ("orig", "corr")) for x in [cm["cells"][cell(e, a, b)]]])
                L += table(["baseline on the common set", "eval label", "pooled", "within-question", "between-question"],
                           [[k.split("|")[0], LAB[k.split("eval_")[1]], f(x["pooled"]), f(x["within"]), f(x["between"])] for k, x in cm["cells"].items() if "|train_" not in k])
                for metric, nm in (("within", "within-question"), ("pooled", "pooled")):
                    L += [f"**Paired differences on the common set ({nm} AUROC; Holm over this bundle).**", ""]
                    L += table(["difference", "ΔAUC", "95% CI", "p", "p (Holm)", "reading"], diff_rows(cm["differences"][metric]))
                tt = t["two_by_two"]
                L += [f"**2×2 on the common set ({tt['n_answers']} answers).**", ""]
                L += table(["cell", "pooled", "within-question", "between-question"],
                           [[c, f"{f(x['pooled'])} {ci(x['pooled_ci'])}", f"{f(x['within'])} {ci(x['within_ci'])}", f"{f(x['between'])} {ci(x['between_ci'])}"]
                            for c, k in tt["names"].items() for x in [tt["cells"][k]]])
                for metric, nm in (("within", "within-question"), ("pooled", "pooled")):
                    L += table([f"2×2 difference ({nm})", "ΔAUC", "95% CI", "p", "p (Holm)", "reading"], diff_rows(tt["differences"][metric]))
        L += [S["two_by_two_note"], ""]
    return L


def y3_sections(Y):
    L = ["# Part E. Validation on independent data (amendment 4, Y3; run under amendment 6)", "",
         "Statistic and decision rule were fixed in amendment 4 before the train split or S2 existed: the gold-blind probe is trained on the train split "
         "(layer by 5-fold AUROC inside train among the stored layers, C = 1) and compared with the best baseline on S2 by within-question AUROC, "
         "corrected labels. The rule: the probe is 'reproduced on independent data' if the lower end of the 95% interval of (probe − best baseline) is above 0. "
         "S2 stores layer 14 only, so the S2 column uses the layer-14 probe. The verdict is read from the first 200 S2 questions (the preregistered set) with the "
         "three exact-string duplicates removed from training, as defined; the other rows are reported alongside.", "",
         "Y3 tests whether a probe trained on separate questions beats the baselines on a separate sample. It does **not** test whether the corrected labels are right; "
         "that is a separate question (section I5).", ""]
    rows = []
    names = {"exact3": "3 exact-string duplicates removed (as defined)", "dedup": "4 normalised duplicates removed", "as_is": "all 1,950 rows"}
    for k, r in Y.items():
        kn, n = k.split("|s2_")
        for key, lab in (("corr", "corrected"), ("correct", "original")):
            x = r["labels"][key]
            for st in ("s2", "s1"):
                if st == "s1" and n != "200":
                    continue                      # the S1 row does not depend on the S2 set
                b = x[st]
                v = dict(b["validation"])
                if st == "s2" and v.get("reading") and not (kn == "exact3" and n == "200"):
                    v["reading"] += " (reported alongside; not the verdict)"
                rows.append([names[kn], n if st == "s2" else "S1 (650)", lab, x["n_train_used"], x["selected_layer"], v["a"], f(b["cols"][v["a"]]["within"]) + " " + ci(b["cols"][v["a"]]["within_ci"]),
                             f"{v['b']}: {f(b['cols'][v['b']]['within'])}", f"{s(v['diff'])} {sci(v['ci'])}", f(b["cols"][v["a"]]["pooled"]),
                             (v.get("reading") or "no verdict (original labels)") if st == "s2" else "no verdict (S1 was already seen)"])
    L += table(["training rows", "S2 questions", "label", "n train used", "layer chosen in train", "probe scored", "probe within-question AUROC [95% CI]",
                "best baseline (within)", "probe − best baseline [95% CI]", "probe pooled AUROC", "reading"], rows)
    k = "exact3|s2_200"
    if k in Y:
        v = Y[k]["labels"]["corr"]["s2"]["validation"]
        L += [f"**Y3 verdict (as defined: 200 S2 questions, corrected labels, 3 duplicates removed): {v['reading']}** "
              f"(probe − {v['b']} = {s(v['diff'])} {sci(v['ci'])}).", ""]
    x = next(iter(Y.values()))["labels"]
    L += table(["label", "train 5-fold AUROC by layer", "greedy test AUROC of the train-split probe"],
               [[lab, ", ".join(f"L{a} {f(b)}" for a, b in x[key]["cv_auc_by_layer"].items()),
                 "; ".join(f"{c} {f(v['pooled'])} {ci(v['pooled_ci'])}" for c, v in x[key]["test_greedy"]["cols"].items())] for key, lab in (("corr", "corrected"), ("correct", "original"))])
    return L


def select_sections(Z):
    L = ["## I4. Answer selection among the 30 S1 candidates with train-split probes", "", Z["note"], "", "Fallback rules:", ""]
    L += [f"- {k.replace('_', ' ')}: {v}" for k, v in Z["fallback"].items()] + [""]
    order = ["greedy", "random", "majority", "probability (answer tokens, gold-blind span)", "probability (whole answer)", "shortest answer"]
    for v, r in Z["variants"].items():
        L += [f"### {VAR[v]}", ""]
        for key, b in r.items():
            name, lab = key.split("|graded_")
            methods = order + [m for m in b["methods"] if "probe" in m] + ["oracle"]
            L += [f"**Candidate set: {name}; grading: {LAB[lab]}; {b['n_questions']} questions, {b['candidates_per_question_mean']:.1f} candidates per question.**", ""]
            L += table(["method", "top-1 accuracy [95% CI]", "− majority [95% CI] (points)", "− greedy [95% CI] (points)", "within-question AUROC [95% CI]",
                        "picked answer undetermined", "questions without a scored candidate"],
                       [[m, f"{pct(x['accuracy'])} {pci(x['ci'])}", f"{spp(x['minus_majority'])} {sppci(x['minus_majority_ci'])}",
                         f"{spp(x['minus_greedy'])} {sppci(x['minus_greedy_ci'])}", f"{f(x.get('within_auc'))} {ci(x.get('within_auc_ci'))}" if "within_auc" in x else "–",
                         pct(x["picked_undetermined_share"]) if "picked_undetermined_share" in x else "–", x.get("questions_without_scored_candidate", "–")]
                        for m in methods if m in b["methods"] for x in [b["methods"][m]]])
    return L


def audit_sections():
    A = load(ROOT / "label_audit", "label_audit_summary.json")
    if not A:
        return []
    g, d = A["greedy"], A["first_line_rule_diagnostic"]
    L = ["## I5. Material for auditing the corrected labels", "",
         "The corrected label is an automatic rule (final numeric answer equals gold). It is not treated as ground truth here. The earlier re-grading "
         "(`label_review_claude.csv`) was done by a Claude subagent: that is a **model review**, not a human review. **No human review has been done**; "
         "the `human_label` columns are empty. Undetermined answers are their own category and are not counted as wrong in these files.", ""]
    L += table(["file (`label_audit/`)", "content"],
               [["greedy_disagreements.csv", f"all {g['disagreements']} greedy test answers where the two labels differ: question, full answer, gold, original label, corrected label, "
                                             "extracted final answer, value used, cut at the token limit, undetermined flag, earlier model review"],
                ["greedy_blind.csv + greedy_blind_key.csv", f"the same {g['disagreements']} answers mixed with {g['agreements_added_to_blind_file']} random agreements, shuffled; both labels and the extraction hidden; key kept separately"],
                ["s1_stratified_sample.csv", f"{A['s1_sample']['total']} S1 answers, {A['s1_sample']['per_stratum']} per stratum (original label × corrected label / undetermined), with stratum weights; seed {A['seed']}"],
                ["s1_blind.csv + s1_blind_key.csv", "blind version of the S1 sample and its key"]])
    L += table(["greedy test answers (650)", "count"], [["original correct, corrected wrong", g["orig1_corr0"]], ["original wrong, corrected correct", g["orig0_corr1"]],
                                                         ["corrected label undetermined", g["undetermined"]], ["disagreements cut at the token limit", g["cut_at_max_tokens_among_disagreements"]]])
    L += table(["S1 stratum", "answers in S1", "sampled", "weight"], [[k, v["population"], v["sampled"], f"{v['weight']:.1f}"] for k, v in A["s1_sample"]["strata"].items()])
    s1 = d["s1"]
    L += ["**A limitation of the corrected label on sampled answers (diagnostic, exploratory).** " + d["explanation"], ""]
    L += table(["S1 answers (19,500)", "count"],
               [["answers with more than one line", s1["several_lines"]], ["original correct, corrected wrong", s1["orig1_corr0"]],
                ["… of these, more than one line", s1["orig1_corr0|several_lines"]],
                ["… of these, last number of the full answer equals gold", s1["orig1_corr0|last_number_of_full_answer_equals_gold"]],
                ["… … and not cut at the token limit", s1["orig1_corr0|last_number_of_full_answer_equals_gold|not_cut"]],
                ["original correct, corrected correct", s1["orig1_corr1"]], ["… of these, last number of the full answer equals gold", s1["orig1_corr1|last_number_of_full_answer_equals_gold"]],
                ["original wrong, corrected wrong", s1["orig0_corr0"]], ["… of these, last number of the full answer equals gold", s1["orig0_corr0|last_number_of_full_answer_equals_gold"]],
                ["corrected undetermined (either original label)", s1["orig0_corru"] + s1["orig1_corru"]],
                ["… of these, last number of the full answer equals gold", s1["undetermined|last_number_of_full_answer_equals_gold"]]])
    L += ["The 'last number of the full answer' check is not a third label; it only bounds how many corrected-wrong answers may be answers whose final value "
          "appears after the first line. Which label is right for these answers needs the human review above.", ""]
    return L


def viz_sections():
    M = load(ROOT / "figures", "viz2_manifest.json")
    if not M:
        return []
    import make_findings_viz3
    L = ["## I6. Checks on the exploratory pictures (no GPU; exploratory)", "",
         f"Representation: {M['representation']}. {M['n_questions']} questions. {M['note'].capitalize()}.", "",
         "Figures: `figures/fig_viz2_continuous.png` (same PCA and UMAP coordinates as the earlier figures, coloured by four variables), "
         "`fig_viz2_residual_pca.png`, `fig_viz2_residual_heatmap.png`, `fig_viz2_q36_q7_gradings.png`; answer table `figures/viz2_q36_q7_answers.csv`.", ""]
    L += table(["question-level variable", "Spearman with PC1", "Spearman with PC2", "R² from the first 10 PCs (in-sample)", "Spearman with UMAP axis 1", "UMAP axis 2"],
               [[k, s(v["PCA"]["spearman_axis1"]), s(v["PCA"]["spearman_axis2"]), f(v["r2_from_first_10_pcs_in_sample"]), s(v["UMAP"]["spearman_axis1"]), s(v["UMAP"]["spearman_axis2"])]
                for k, v in M["coordinates_vs_variables"].items()])
    R = M["residualised"]
    L += [f"**Truncation rate and mean answer length regressed out** ({R['fit']}). {pct(R['variance_removed_share'])} of the variance is removed; PC1 goes from "
          f"{pct(R['explained_variance_before'][0])} to {pct(R['explained_variance_after'][0])} of the variance. AUROC of 'has any type' against PC1: "
          f"{f(R['auc_typed_vs_no_type_by_pc1']['before'])} before, {f(R['auc_typed_vs_no_type_by_pc1']['after'])} after.", "", f"Caveat: {R['caveat']}.", "", make_findings_viz3.I6_NOTE, ""]
    L += table(["variable", "Spearman with PC1 before", "PC1 after", "PC2 after"],
               [[k, s(R["pc1_spearman_before"][k]), s(R["pc1_spearman_after"][k]), s(R["pc2_spearman_after"][k])] for k in R["pc1_spearman_before"]])
    b, a = R["cosine_within_minus_to_others"]["before"], R["cosine_within_minus_to_others"]["after"]
    L += table(["type group", "n", "cosine within − to others, before", "after"], [[k, b[k]["n"], s(b[k]["difference"]), s(a[k]["difference"]) if k in a else "n/a"] for k in b])
    L += ["**Questions 36 and 7** (the two B2 examples of the earlier figure).", ""]
    L += table(["question", "gold", "graded correct, original", "graded correct, corrected", "corrected undetermined", "original correct but extracted value differs from gold", "original × corrected counts"],
               [[q, x["gold"], f"{x['original_correct']}/30", f"{x['corrected_correct']}/30", x["corrected_undetermined"], x["graded_correct_but_extracted_value_differs_from_gold"],
                 ", ".join(f"{k} {v}" for k, v in x["original_by_corrected"].items())] for q, x in M["single_questions"].items()])
    L += ["In both questions the answers that were shown in the 'correct' colour with a string different from gold are answers whose text contains the gold "
          "number somewhere (the original grading is a substring match) while the extracted or final value is another number. Question 36: the answer computes "
          "45 / 5 = 9 and then states another final count (10 or 17 folders). Question 7: the first line holds an intermediate result (50 pages, 10 books) and the "
          "total 150 comes on a later line, or the answer is cut; the corrected label reads the first line only (see I5). So for question 36 the original label "
          "credits answers whose stated result is wrong, and for question 7 the corrected label rejects answers whose later lines reach the gold value. "
          "Neither label is treated as ground truth.", ""]
    C = M["clusters_vs_answer_string"]
    L += ["**Do the small clusters inside a question follow the answer string?** " + C["definition"], ""]
    L += table(["representation, label of an answer", "questions", "pair AUC, mean [95% CI]", "questions with pair AUC > 0.5", "adjusted Rand index, mean [95% CI]", "median"],
               [[k.replace("_", " "), v["n_questions"], f"{f(v['pair_auc_mean'])} {ci(v['pair_auc_ci'])}", pct(v["share_of_questions_with_pair_auc_above_half"]),
                 f"{f(v['adjusted_rand_mean'])} {ci(v['adjusted_rand_ci'])}", f(v["adjusted_rand_median"])] for k, v in C.items() if k != "definition"])
    return L


def tok_sections(K):
    if not K:
        return ["## I7. Token-limit sensitivity (optional item of the amendment 6 addendum)", "", "Not run.", ""]
    L = ["## I7. Token-limit sensitivity: 100 vs 512 new tokens (post-hoc, exploratory)", "",
         f"{K['n_questions']} test questions drawn with a fixed seed independently of any result; 30 sampled answers each with max_new_tokens 512, other settings as S1. "
         f"{K['note']}.", "",
         f"Runs: {', '.join(K.get('runs', []))}. The first run stopped after 70 questions (GPU out of memory in the re-forward step); its first 50 questions were retrieved and are used, "
         "and a second run generated the remaining 50 with the re-forward done in smaller batches. All 100 planned questions are present.", "",
         "The corrected grading of sampled answers reads the first line only (I5), so a longer token limit cannot change it for answers whose first line is unchanged; "
         "the original grading reads the whole answer.", ""]
    names = (("s1_100", "S1, 100 tokens"), ("s2_100", "S2, 100 tokens"), ("tok_512", "512 tokens"))
    keys = list(K["sets"]["s1_100"])
    L += table(["quantity (same 100 questions)"] + [n for _, n in names],
               [[k.replace("_", " ")] + [(f"{K['sets'][a][k]:.1f}" if k.startswith("tokens") else (K["sets"][a][k] if k == "answers" else pct(K["sets"][a][k]))) for a, _ in names] for k in keys])
    L += table(["per-question mean, paired over questions", "512 − S1 [95% CI] (points)", "S2 − S1 [95% CI] (points; sampling-noise reference)"],
               [[k.replace("_", " "), f"{spp(v['tok_minus_s1']['diff'])} {sppci(v['tok_minus_s1']['ci'])}", f"{spp(v['s2_minus_s1']['diff'])} {sppci(v['s2_minus_s1']['ci'])}"]
                for k, v in K["paired_over_questions"].items()])
    rows = []
    for lab, b in K["types"].items():
        for pair, nm in (("s1_vs_tok", "S1 vs 512"), ("s1_vs_s2", "S1 vs S2 (reference)"), ("s2_vs_tok", "S2 vs 512")):
            o = b[pair]["overall"]
            rows.append([LAB[lab], nm, f"{pct(o['any_type_differs'])} {pci(o['any_type_differs_ci'])}", f"{f(o['mean_jaccard'])} {ci(o['mean_jaccard_ci'])}", o["questions_with_a_type_in_either_set"]])
        d = b["change_rate_tok_minus_change_rate_s2"]
        rows.append([LAB[lab], "change rate (S1 vs 512) − change rate (S1 vs S2)", f"{spp(d['diff'])} {sppci(d['ci'])} points", "", ""])
    L += table(["grading", "comparison", "questions whose type set differs [95% CI]", "mean Jaccard [95% CI]", "questions with a type in either set"], rows)
    rows = []
    for k in K["probe"]["tok_512"]:
        e, tr, ev = k.split("|")
        a, b = K["probe"]["s1_100"][k], K["probe"]["tok_512"][k]
        rows.append([EXT[e], LAB[ev.replace("eval_", "")], a["n_answers"], f"{f(a.get('pooled'))} {ci(a.get('pooled_ci'))}", f"{f(a.get('within'))} {ci(a.get('within_ci'))}",
                     b["n_answers"], f"{f(b.get('pooled'))} {ci(b.get('pooled_ci'))}", f"{f(b.get('within'))} {ci(b.get('within_ci'))}"])
    L += [K["probe"]["note"], ""]
    L += table(["extraction", "label", "S1 answers", "S1 pooled", "S1 within-question", "512-token answers", "512 pooled", "512 within-question"], rows)
    return L


def part_e(tdir):
    T = load(tdir, "results_t.json")
    return y3_sections(T["y3"]) if T.get("y3") else None


def sections(tdir, kdir=None):
    T = load(tdir, "results_t.json")
    d = T.get("data", {})
    L = ["# Part I. Amendment 6: probes trained on the independent train split; label audit; picture checks", "",
         "Amendment 6 and its addendum (2026-12-07) reinstated the train split that amendment 5 had dropped under the earlier cost cap (the first train-split run, "
         "under amendment 2, was lost at retrieval). The analysis code was committed before any train-split data was read.", "",
         "**What is independent and what is not.** The probes below are trained on the train split (`AnswerableMath.csv`), and layer and C are chosen inside it. "
         "The 650 test questions and their greedy, S1 and S2 answers had all been analysed before; they are **not** unseen evaluation data.", ""]
    if d:
        o = d["train_rows_also_in_test"]
        L += table(["quantity", "value"],
                   [["train rows", d["n_train_rows"]], ["train rows whose question also occurs in test, exact string", o["exact_string"]],
                    ["… after keeping letters and digits only", o["letters_and_digits_only"]], ["test questions that also occur in train (normalised)", d["test_questions_also_in_train"]],
                    ["distinct train questions (normalised)", d["train_question_groups"]],
                    ["train greedy accuracy, original / corrected label", f"{pct(d['train_accuracy']['orig'])} / {pct(d['train_accuracy']['corr'])}"],
                    ["train answers with original / gold-blind extraction", f"{d['train_valid']['original']} / {d['train_valid']['gold_blind']}"],
                    ["train answers with a determined corrected label", d["train_valid"]["corrected_label_determined"]],
                    ["train answers cut at the 200-token limit", d["train_cut_at_max_tokens"]],
                    ["test answers with original / gold-blind extraction", f"{d['test_valid']['original']} / {d['test_valid']['gold_blind']}"]])
        L += ["Every train-to-test result is given twice: with the original split as it is, and with the train rows removed whose question also occurs in the test split.", ""]
    L += ["**Settings compared with the original code and paper** (re-checked against `LLMsKnow/src`, commit bee3ec5): same model and revision "
          "(Mistral-7B-Instruct-v0.2), same prompt, greedy decoding with max_new_tokens 200 for the train and test splits, MLP-output features of all 32 layers, "
          "`LogisticRegression` defaults, layer chosen on a train-internal validation split, test set bootstrapped per seed (seeds 0, 5, 26, 42, 63). "
          "Differences from the original run that cannot be removed: bfloat16 weights, our own generation run (the authors' generations are not published), "
          "library versions (`pip_freeze.txt`). Differences from our earlier experiments: Part A fits and scores the probe inside the 650 test questions (80/20), "
          "Parts B–G use 5-fold cross-fitting inside the test questions; here no test question is used for fitting or for any choice.", ""]
    if T.get("protocol"):
        L += protocol_sections(T["protocol"], d)
    if T.get("strict"):
        L += strict_sections(T["strict"])
    if T.get("select"):
        L += select_sections(T["select"])
    L += audit_sections()
    L += viz_sections()
    L += tok_sections(load(kdir, "results_tok.json") if kdir else {})
    return L
