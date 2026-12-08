"""FINDINGS sections for prereg amendment 3 (2x2 cross-decoding) and amendment 4 (exploratory follow-ups, validation)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
bad = lambda v: v is None or v != v
f = lambda v: "n/a" if bad(v) else f"{v:.3f}"
s = lambda v: "n/a" if bad(v) else f"{v:+.3f}"
ci = lambda c: "n/a" if c is None or bad(c[0]) else f"[{c[0]:.3f}, {c[1]:.3f}]"
sci = lambda c: "n/a" if c is None or bad(c[0]) else f"[{c[0]:+.3f}, {c[1]:+.3f}]"
pct = lambda v: "n/a" if bad(v) else f"{100 * v:.1f}%"
fp = lambda p: "n/a" if bad(p) else ("< 0.001" if p < 0.001 else f"{p:.3f}")
vc = lambda d: f"{f(d['value'])} {ci(d['ci'])}"
READ = {"distinguished": "difference distinguished", "practically equal": "practically equal (CI inside ±0.03)",
        "not distinguished": "not distinguished (insufficient)", None: "—"}
COND = {"G": "Greedy", "S": "Sampling (all valid answers, question weight 1)", "S1x#0": "Sampling, 1 answer per question (matched size)"}


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def cells_table(r, mode):
    rows = []
    for c in ("G", "S", "S1x#0"):
        v = r["cells"][f"{c}|{mode}"]
        rows.append([COND[c], vc(v["tg_pooled"]), vc(v["ts_pooled"]), vc(v["ts_within"]), vc(v["ts_between"]), vc(v["ts_loo"]), f(v["ts_spearman"]["value"])])
    for k, name in (("base|mean_logprob", "Mean token log-probability (no training)"), ("base|min_prob", "Minimum token probability"),
                    ("base|min_logit", "Minimum token logit"), ("G|string", "Answer-string model, trained as Greedy"),
                    ("S|string", "Answer-string model, trained as Sampling"), ("S1x#0|string", "Answer-string model, trained as matched size")):
        v = r["cells"][k]
        rows.append([name, vc(v["tg_pooled"]), vc(v["ts_pooled"]), vc(v["ts_within"]), vc(v["ts_between"]), vc(v["ts_loo"]), f(v["ts_spearman"]["value"])])
    return table(["trained on", "test Greedy: pooled AUROC", "test Sampling: pooled AUROC", "test Sampling: within-question AUROC",
                  "test Sampling: between-question AUROC", "test Sampling: pooled AUROC of the leave-one-out question-mean score",
                  "Spearman(question-mean score, d)"], rows)


def diff_table(dd, holm):
    head = ["comparison", "difference [95% CI]", "bootstrap p"] + (["Holm p (11)", "reading (rule fixed in amendment 3)"] if holm else [])
    rows = []
    for k, v in dd.items():
        row = [k + (f" ({v['baseline']})" if "baseline" in v else ""), f"{s(v['diff'])} {sci(v['ci'])}", fp(v["p"])]
        if holm:
            row += [fp(v.get("p_holm")), READ[v.get("reading")]]
        rows.append(row)
    return table(head, rows)


def fig_x(r, dest):
    items = [("G|nested", "tg_pooled", "Greedy → Greedy"), ("S|nested", "tg_pooled", "Sampling → Greedy"),
             ("G|nested", "ts_pooled", "Greedy → Sampling"), ("S|nested", "ts_pooled", "Sampling → Sampling"),
             ("G|nested", "ts_loo", "Greedy → Sampling,\nquestion-mean score only"), ("S|nested", "ts_loo", "Sampling → Sampling,\nquestion-mean score only"),
             ("G|nested", "ts_within", "Greedy → Sampling,\nwithin question"), ("S|nested", "ts_within", "Sampling → Sampling,\nwithin question"),
             ("G|string", "ts_within", "Answer-string model,\nwithin question"), ("base|mean_logprob", "ts_within", "Mean token log-prob,\nwithin question")]
    cols = [BLUE, BLUE, BLUE, BLUE, AQUA, AQUA, ORANGE, ORANGE, INK2, INK2]
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    ys = list(range(len(items)))[::-1]
    for y, (k, m, name), c in zip(ys, items, cols):
        v = r["cells"][k][m]
        ax.barh(y, v["value"] - 0.5, left=0.5, height=0.56, color=c, linewidth=0)
        ax.errorbar(v["value"], y, xerr=[[v["value"] - v["ci"][0]], [v["ci"][1] - v["value"]]], fmt="none", ecolor=INK, elinewidth=1.1, capsize=3)
        ax.annotate(f"{v['value']:.3f}", (v["ci"][1], y), textcoords="offset points", xytext=(6, 0), va="center", fontsize=9, color=INK)
    ax.set_yticks(ys, [i[2] for i in items])
    ax.axvline(0.5, color=INK2, linewidth=1, linestyle=(0, (2, 3)))
    ax.set_xlim(0.45, 0.9)
    ax.set_xlabel("AUROC (0.5 = chance)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Cross-decoding 2×2, gold-blind extraction, layer and C selected inside the training folds\n"
                 "Mistral-7B-Instruct, Math; whiskers: 95% question-level bootstrap intervals", loc="left", fontsize=10.5, color=INK, pad=10)
    for ext in ("png", "svg"):
        fig.savefig(dest / f"fig_x2x2.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def x_sections(XR, figs):
    r = XR["main"]
    fig_x(r, figs)
    w = r["within"]
    L = ["# Part C. Amendment 3: 2×2 cross-decoding evaluation", "",
         "Added by amendment 3, written and committed before any S1 result was opened (the Greedy → Greedy cell re-analyses greedy data "
         "that had already been seen). Not part of the original preregistration; RQ1 and RQ4 above are unchanged. "
         "Stored hidden states only. Same question-level 5-fold for all cells, gold-blind extraction, original grading, "
         "default logistic regression without preprocessing. Pooled AUROC is computed inside each test fold and averaged over folds. "
         "Intervals: question-level bootstrap (2000, resampled inside folds). Figure: `figures/fig_x2x2.png`.", "",
         "## C1. Sets", ""]
    L += table(["item", "value"], [
        ["test Greedy: answers with a valid gold-blind extraction", f"{r['greedy_valid']} / {r['n_questions']} (accuracy {f(r['greedy_accuracy_valid'])})"],
        ["test Sampling: answers with a valid gold-blind extraction", f"{r['s1_valid_answers']} / {r['s1_answers']} (accuracy {f(r['s1_accuracy_valid'])})"],
        ["within-question AUROC: questions used (both a correct and a wrong valid answer)", w["used"]],
        ["excluded: all valid answers correct / all wrong / no valid answer", f"{w['excluded_all_correct']} / {w['excluded_all_wrong']} / {w['excluded_no_valid_answer']}"],
        ["between-question target: share of questions with d ≥ 0.5", pct(r["between_positive_share"])]] +
        [[f"training set per fold, {COND[c]}: questions / answers", f"{v['questions']:.1f} / {v['answers']:.1f}"] for c, v in r["train_sizes"].items()])
    L += ["## C2. Nested selection (main result of amendment 3)", "",
          "Layer (12, 13, 14, 15, 16, 30) and C (1, 0.1, 0.01) are chosen inside each outer training fold (question-level 3-fold, "
          "validation answers of the training decoding).", ""]
    L += cells_table(r, "nested")
    L += table(["trained on", "selected (layer, C) in folds 1–5"],
               [[COND[c], ", ".join(f"({x['layer']}, {x['C']:g})" for x in r["selected"][c])] for c in ("G", "S", "S1x#0")])
    md = r["matched_draws"]["nested"]
    L += ["Matched-size control over 10 draws of the sampled answer (the table above uses draw 0):", ""]
    L += table(["metric", "mean", "min", "max"], [[k, f(v["mean"]), f(v["min"]), f(v["max"])] for k, v in md.items()])
    L += ["### Paired differences on the same test set (nested)", "",
          "Holm adjustment over these 11 comparisons. S→S etc.: trained on → tested on; S1x = matched-size control. "
          "\"Not distinguished\" is not a statement of equality.", ""]
    L += diff_table(r["differences"]["nested"], True)
    L += ["### Permutation test (labels shuffled inside questions, 1000)", ""]
    L += table(["probe", "observed within-question AUROC", "null mean", "null 97.5%", "p", "rule: CI lower bound > 0.5 and p < 0.05"],
               [[k, f(v["observed"]), f(v["null_mean"]), f(v["null_q975"]), fp(v["p_value"]), v["reading"]] for k, v in r["permutation"].items()])
    L += ["## C3. Fixed layers (C = 1)", "", "Layer 14 was selected earlier using all test questions (RQ1), so its row is not an independent evaluation.", ""]
    for m in [f"L{x}" for x in r["layers"]]:
        L += [f"### Layer {m[1:]}" + (" (selected on all test questions)" if m == "L14" else ""), ""]
        L += table(["trained on", "test Greedy pooled", "test Sampling pooled", "within-question", "between-question", "question-mean score only"],
                   [[COND[c]] + [vc(r["cells"][f"{c}|{m}"][k]) for k in ("tg_pooled", "ts_pooled", "ts_within", "ts_between", "ts_loo")] for c in ("G", "S", "S1x#0")])
        L += diff_table(r["differences"][m], False)
    L += ["Pooled AUROC with all folds merged (the convention of RQ4 and E5), fixed layers:", ""]
    L += table(["probe", "test Sampling", "test Greedy"], [[k, f(v["ts"]), f(v["tg"])] for k, v in r["pooled_across_folds"].items() if "string" not in k])
    if "e5_m6_standalone" in r:
        m = r["e5_m6_standalone"]
        L += ["## C4. E5 model M6 run on its own", "",
              "Probe trained on S1 answers (layer 14, unweighted, C = 1), question-level 5-fold, folds merged.", ""]
        L += table(["quantity", "value"], [["answers", m["n_answers"]], ["pooled AUROC [95% CI]", f"{f(m['pooled_auc'])} {ci(m['pooled_ci'])}"],
                                           ["within-question AUROC [95% CI]", f"{f(m['within_auc'])} {ci(m['within_ci'])}"],
                                           ["questions in the within-question mean", m["n_questions_within"]]])
    L += ["## C5. Secondary analyses of amendment 3 (fixed layer, C = 1, no Holm adjustment)", ""]
    for key, title in (("corr", "Corrected grading for training and testing, gold-blind extraction, layer 14"),
                       ("orig", "Original extraction path (gold position for correct answers), original grading, layer 30")):
        if key not in XR:
            continue
        q = XR[key]
        m = f"L{q['layers'][0]}"
        w = q["within"]
        L += [f"### {title}", "",
              f"Test Greedy {q['greedy_valid']} answers, test Sampling {q['s1_valid_answers']} answers; within-question: {w['used']} questions used, "
              f"excluded {w['excluded_all_correct']} all correct / {w['excluded_all_wrong']} all wrong / {w['excluded_no_valid_answer']} no valid answer.", ""]
        L += cells_table(q, m)
        L += diff_table(q["differences"][m], False)
        L += table(["probe", "observed within", "null 97.5%", "p"], [[k, f(v["observed"]), f(v["null_q975"]), fp(v["p_value"])] for k, v in q["permutation"].items()])
    return L


def summ_table(r, first="score"):
    head = [first, "pooled AUROC [95% CI]", "within-question AUROC [95% CI]"]
    rows = [[k, f"{f(v['pooled'])} {ci(v['pooled_ci'])}", f"{f(v['within'])} {ci(v['within_ci'])}"] for k, v in r["cols"].items()]
    return [f"Answers {r['n_answers']} (accuracy {f(r['accuracy'])}), questions {r['n_questions']}, questions in the within-question mean {r['n_questions_within']}.", ""] + table(head, rows)


def dlist(dd):
    return table(["a − b", "metric", "difference [95% CI]", "bootstrap p"],
                 [[f"{d['a']} − {d['b']}", d["metric"], f"{s(d['diff'])} {sci(d['ci'])}", fp(d["p"])] for d in dd])


GRADE = {"correct": "original grading", "corr": "corrected grading"}


def y_sections(Y, XR):
    L = ["# Part D. Exploratory analyses defined after results were seen", "",
         "Everything in this part was specified (amendment 4, Y1 and Y2) after the S1 results and the amendment 3 results had been seen. "
         "No verdicts; intervals are question-level bootstrap (1000), not adjusted for multiplicity. Folds as in Part C.", ""]
    if "y1" in Y:
        y = Y["y1"]
        L += ["## D1. Extraction failure differs between correct and wrong answers (Y1)", "", "### Validity rates", ""]
        rows = []
        for k, v in y["failure_table"].items():
            dec, key, cls = k.split("|")
            rows.append([dec, GRADE[key], "correct" if cls == "1" else "wrong", v["n"], pct(v["valid_u"]), pct(v["valid_o"]), pct(v["hit_max"]),
                         pct(v["valid_u_if_hit_max"]), pct(v["valid_u_if_not_hit_max"]), pct(v["fail_no_answer"]),
                         pct(v["fail_extraction_flagged_invalid"]), pct(v["fail_other"])])
        L += table(["decoding", "grading", "answers", "n", "gold-blind valid", "original path valid", "cut at max tokens", "gold-blind valid if cut",
                    "gold-blind valid if not cut", "of failures: NO ANSWER", "of failures: extraction flagged invalid", "of failures: other"], rows)
        L += ["### Validity flags as predictors of correctness (all S1 answers with a determined grade)", ""]
        for key, r in y["validity_as_predictor"].items():
            L += [f"{GRADE[key].capitalize()}:", ""] + summ_table(r, "flag")
        c = y["common"]
        L += ["### Common valid answers: extraction × grading at the same layer", "",
              f"S1 answers where both extraction positions are valid and the corrected grade is determined: {c['n_answers']}; "
              f"of these, both paths end on the same token: {c['n_same_last_token']}. Layer {c['layer']} for both paths, C = 1.", ""]
        for key, d in c["sets"].items():
            L += [f"#### {GRADE[key].capitalize()}, all common answers", ""] + summ_table(d["all"]) + dlist(d["all"]["differences"])
            L += [f"#### {GRADE[key].capitalize()}, same last token in both paths", ""] + summ_table(d["same_last_token"])
            L += [f"#### {GRADE[key].capitalize()}, different last token", ""] + summ_table(d["different_last_token"])
    if "y1det" in Y:
        y = Y["y1det"]
        L += ["### Deterministic-parser position (last number of the first line; no gold, no LLM), layer 14", "",
              f"Parser position found: greedy {pct(y['det_valid_greedy'])}, S1 {pct(y['det_valid_s1'])}.", ""]
        for key, d in y["sets"].items():
            L += [f"#### {GRADE[key].capitalize()}: all answers with a parser position", ""] + summ_table(d["all_det_valid"])
            L += [f"#### {GRADE[key].capitalize()}: answers where the gold-blind extraction is also valid "
                  f"(same token in {pct(d['same_token_share_among_both_valid'])})", ""] + summ_table(d["also_gold_blind_valid"]) + dlist(d["also_gold_blind_valid"]["differences"])
            L += [f"#### {GRADE[key].capitalize()}: answers where the gold-blind extraction failed", ""] + summ_table(d["gold_blind_failed"])
    if "y2" in Y:
        y = Y["y2"]
        a, nq = y["agreement"], y["n_questions_mixed"]
        L += ["## D2. Larger within-question gain under corrected grading (Y2)", "",
              "The observation being followed up (Part C5): under corrected grading the within-question AUROC and its gain over the best baseline "
              "were larger. Those results stay as reported. Gold-blind extraction, layer 14, C = 1.", ""]
        L += table(["item", "value"], [
            ["S1 answers with a valid gold-blind extraction and a determined corrected grade", y["n_answers"]],
            ["original correct & corrected correct", a["orig1_corr1"]], ["original correct & corrected wrong", a["orig1_corr0"]],
            ["original wrong & corrected correct", a["orig0_corr1"]], ["original wrong & corrected wrong", a["orig0_corr0"]],
            ["questions with both classes: original / corrected / under both gradings", f"{nq['orig']} / {nq['corr']} / {nq['both']}"]])
        for key in ("correct", "corr"):
            L += [f"### Evaluated with {GRADE[key]}, all answers", ""] + summ_table(y["by_eval_label"][key])
            L += [f"### Evaluated with {GRADE[key]}, only questions mixed under both gradings", ""] + summ_table(y["by_eval_label_same_questions"][key])
        L += ["### Probe minus best baseline (within-question)", ""]
        rows = []
        for k, dd in y["gain_over_best_baseline"].items():
            key, tag = k.split("|")
            for d in dd:
                rows.append([GRADE[key], tag.replace("_", " "), d["a"], d["b"], f"{s(d['diff'])} {sci(d['ci'])}", fp(d["p"])])
        L += table(["evaluation grading", "questions", "probe", "best baseline", "difference [95% CI]", "bootstrap p"], rows)
        L += ["### Grade-combination groups inside a question", "", "AUROC for telling the first group (positive) from the second, among answers of the same question.", ""]
        for k, r in y["cells"].items():
            L += [f"#### {k}", ""] + summ_table(r)
        L += table(["group", "answers", "cut at max tokens", "mean answer tokens"],
                   [[k, v["n"], pct(v["hit_max"]), f"{v['mean_tokens']:.1f}"] for k, v in y["cell_descriptives"].items()])
    if "corr_nested" in XR:
        q = XR["corr_nested"]
        L += ["### Corrected grading with nested layer and C selection (exploratory)", ""]
        L += cells_table(q, "nested")
        L += table(["trained on", "selected (layer, C) in folds 1–5"],
                   [[COND[c], ", ".join(f"({x['layer']}, {x['C']:g})" for x in q["selected"][c])] for c in ("G", "S", "S1x#0")])
        L += ["Paired differences (bootstrap p; Holm over these 11 shown for reference, exploratory):", ""] + diff_table(q["differences"]["nested"], True)
    return L


def y3_sections(Y):
    if "y3" not in Y:
        return ["# Part E. Validation on independent data (amendment 4, Y3)", "",
                "**Not done.** Y3 needed a probe trained on the train split. The run that computed the train split was lost at retrieval and the "
                "train split was not recomputed within the budget cap (amendment 5). No independent-probe validation is reported.", ""]
    y = Y["y3"]
    L = ["# Part E. Validation on independent data (amendment 4, Y3)", "",
         "Statistic fixed in amendment 4 before the train-split and S2 data existed. Probe trained on greedy answers of the train split "
         f"({y['n_train']} questions; {y['n_train_overlap_removed']} that also occur in the test split removed), gold-blind position, C = 1; "
         "layer chosen by 5-fold AUROC inside the train split among the six stored layers. No test question is used for training or selection. "
         f"S2: independent resample (seed 5) of {y['s2_questions']} random test questions, layer 14 only. S1: only the probe is independent.", ""]
    for key in ("corr", "correct"):
        o = y["labels"][key]
        L += [f"## {GRADE[key].capitalize()}", "",
              f"Training answers {o['n_train_used']} (accuracy {f(o['train_accuracy'])}); train-internal AUROC by layer: "
              + ", ".join(f"{k}: {v:.3f}" for k, v in o["cv_auc_by_layer"].items()) + f"; selected layer {o['selected_layer']}.", ""]
        L += ["### Test greedy answers", ""] + summ_table(o["test_greedy"])
        for name, title in (("s2", "S2 answers (main validation)"), ("s1", "S1 answers (partial validation: independent probe, same answers as Part C)")):
            L += [f"### {title}", ""] + summ_table(o[name])
            v = o[name]["validation"]
            L += table(["within-question: probe − best baseline", "difference [95% CI]", "bootstrap p", "rule (CI lower bound > 0)"],
                       [[f"{v['a']} − {v['b']}", f"{s(v['diff'])} {sci(v['ci'])}", fp(v["p"]), v["reading"] or "— (reported alongside)"]])
    return L
