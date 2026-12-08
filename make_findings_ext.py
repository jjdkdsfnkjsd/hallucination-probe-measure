"""FINDINGS sections and figures for the analyses of prereg amendment 2 (E0-E6). Used by make_findings.py."""
import csv

import matplotlib.pyplot as plt

from make_findings import AQUA, BLUE, INK, INK2, ORANGE, TYPES, TYPE_NAME, ci, f, pct, s, sci, table

VIOLET = "#7a5af8"
fp = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"
COND = {"A": "A  original labels / original extraction", "B": "B  corrected labels / original extraction",
        "C": "C  original labels / gold-blind extraction", "D": "D  corrected labels / gold-blind extraction"}
E6_NAME = {"greedy": "Greedy answer", "random": "Random candidate", "majority": "Majority vote", "probability": "Highest answer-token probability",
           "original_probe": "Original-path probe (needs gold; reference only)", "gold_blind_probe": "Gold-blind probe (trained on greedy answers)",
           "gold_blind_probe_s1_trained": "Gold-blind probe (trained on S1 answers, M6)", "combined": "Gold-blind probe + probability",
           "oracle": "Oracle (any correct candidate)"}


def save(fig, dest, name):
    for ext in ("png", "svg"):
        fig.savefig(dest / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def hbar(ax, labels, vals, los, his, colors, xlim, ref=None, fmt="{:.3f}"):
    y = list(range(len(labels)))[::-1]
    ax.barh(y, [v - xlim[0] for v in vals], left=xlim[0], height=0.58, color=colors, linewidth=0)
    if los is not None:
        ax.errorbar(vals, y, xerr=[[v - a for v, a in zip(vals, los)], [b - v for v, b in zip(vals, his)]], fmt="none",
                    ecolor=INK, elinewidth=1.1, capsize=3)
    for yi, v, h in zip(y, vals, his if his is not None else vals):
        ax.annotate(fmt.format(v), (max(v, h), yi), textcoords="offset points", xytext=(6, 0), va="center", fontsize=9, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlim(*xlim)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    if ref is not None:
        ax.axvline(ref, color=INK2, linewidth=1, linestyle=(0, (2, 3)))


def fig_e3a(e, dest):
    src = e.get("train_to_test")
    rows = e["inside_test"]
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    vals = [rows[c]["auc_mean"] for c in "ABCD"]
    sd = [rows[c]["auc_std"] for c in "ABCD"]
    hbar(ax, [COND[c] for c in "ABCD"], vals, [v - d for v, d in zip(vals, sd)], [v + d for v, d in zip(vals, sd)],
         [BLUE, BLUE, ORANGE, ORANGE], (0.5, 1.03), ref=0.92)
    ax.annotate("paper 0.92", (0.92, 3.42), textcoords="offset points", xytext=(4, 0), fontsize=8.5, color=INK2)
    ax.set_xlabel("AUROC of the exact-answer probe (greedy answers)")
    ax.set_title("Same answers, same probe: labels and token position changed one at a time\n"
                 "Mistral-7B-Instruct, Math test split, 80/20 split inside test, mean ± s.d. over 5 seeds", loc="left", fontsize=11, pad=10)
    save(fig, dest, "fig_e3a")
    if src:
        fig, ax = plt.subplots(figsize=(7.4, 3.2))
        vals = [src[c]["test_auc_full"] for c in "ABCD"]
        hbar(ax, [COND[c] for c in "ABCD"], vals, [src[c]["test_auc_ci"][0] for c in "ABCD"], [src[c]["test_auc_ci"][1] for c in "ABCD"],
             [BLUE, BLUE, ORANGE, ORANGE], (0.5, 1.03), ref=0.92)
        ax.annotate("paper 0.92", (0.92, 3.42), textcoords="offset points", xytext=(4, 0), fontsize=8.5, color=INK2)
        ax.set_xlabel("Test AUROC of the exact-answer probe (trained on the train split)")
        ax.set_title("Original protocol: labels and token position changed one at a time\n"
                     "Mistral-7B-Instruct, Math, train 1,950 → test 650, 95% question bootstrap intervals", loc="left", fontsize=11, pad=10)
        save(fig, dest, "fig_e3a_train")


def fig_e0(e, dest):
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    for key, name, color in (("exact_o", "Exact answer, original extraction", BLUE), ("exact_u", "Exact answer, gold-blind extraction", ORANGE),
                             ("eoq_o", "End of question", AQUA)):
        ys = e[key]["test_auc_by_layer"]
        ax.plot(range(len(ys)), ys, color=color, linewidth=2, marker="o", markersize=3.5)
        ax.annotate(name, (len(ys) - 1, ys[-1]), textcoords="offset points", xytext=(6, 0), va="center", fontsize=9, color=INK)
    ax.axhline(0.5, color=INK2, linewidth=1, linestyle=(0, (2, 3)))
    ax.set_xlabel("Layer (MLP output)")
    ax.set_ylabel("Test AUROC")
    ax.set_xlim(-0.5, 41)
    ax.set_xticks(range(0, 32, 4))
    ax.set_title("Probe trained on the train split, by layer\nMistral-7B-Instruct, Math, greedy answers, original labels", loc="left", fontsize=11, pad=10)
    save(fig, dest, "fig_e0_layers")


def fig_e5(e, dest):
    names = ["M1", "M2", "M3", "M4", "M5", "M6", "M7"]
    lab = {"M1": "M1  position and length", "M2": "M2  question difficulty (leave-one-out)", "M3": "M3  answer-token probability",
           "M4": "M4  entropy and margin", "M5": "M5  M1–M4 combined", "M6": "M6  hidden state (gold-blind position)",
           "M7": "M7  M1–M4 + hidden state"}
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), sharey=True)
    for ax, key, title in ((axes[0], "pooled_auc", "pooled over all answers"), (axes[1], "within_auc", "within a question")):
        vals = [e["models"][m][key] for m in names]
        cis = [e["models"][m][key + "_ci"] for m in names]
        hbar(ax, [lab[m] for m in names], vals, [c[0] for c in cis], [c[1] for c in cis],
             [ORANGE] * 4 + [INK2, BLUE, VIOLET], (0.0 if min(vals) < 0.4 else 0.4, 1.05), ref=0.5)
        ax.set_xlabel(f"AUROC, {title}")
    fig.suptitle("What the hidden state adds to signals available without it\n"
                 f"Mistral-7B-Instruct, Math, {e['n_answers']:,} sampled answers of {e['n_questions']} questions, 5-fold by question",
                 x=0.02, ha="left", fontsize=11, y=1.06)
    save(fig, dest, "fig_e5")


def fig_e6(e, dest):
    order = [m for m in E6_NAME if m in e["methods"]]
    vals = [e["methods"][m]["accuracy"] for m in order]
    cis = [e["methods"][m]["ci"] for m in order]
    colors = [INK2 if m in ("greedy", "random", "oracle") else ORANGE if m in ("majority", "probability") else AQUA if m == "original_probe" else BLUE
              for m in order]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    hbar(ax, [E6_NAME[m] for m in order], vals, [c[0] for c in cis], [c[1] for c in cis], colors, (0, 1.08))
    ax.set_xlabel("Accuracy of the selected answer (original labels)")
    ax.set_title(f"Choosing one of {e['notes']['k']} sampled answers per question\nMistral-7B-Instruct, Math, {e['notes']['n_questions']} questions, "
                 "95% question bootstrap intervals", loc="left", fontsize=11, pad=10)
    save(fig, dest, "fig_e6")


def fig_summary(G, R, X, dest):
    """One row per stage of the audit. Rows are different evaluation sets and are not an additive decomposition."""
    rows = []
    e3 = X.get("e3a", {})
    src = e3.get("train_to_test")
    if src:
        for c, name in (("A", "Original pipeline (train → test)"), ("B", "+ corrected labels"), ("D", "+ gold-blind extraction")):
            rows.append((name, src[c]["test_auc_full"], src[c]["test_auc_ci"], BLUE))
    else:
        ins = e3.get("inside_test", {})
        for c, name in (("A", "Original pipeline (inside test)"), ("B", "+ corrected labels"), ("D", "+ gold-blind extraction")):
            if c in ins:
                v, d = ins[c]["auc_mean"], ins[c]["auc_std"]
                rows.append((name, v, [v - d, v + d], BLUE))
    if R:
        p = R["rq4"]["methods"]["probe"]
        rows.append(("Within-question, gold-blind probe", p["within_auc"], p["ci"], ORANGE))
        b = R["rq4"]["methods"][R["rq4"]["best_baseline"]]
        rows.append((f"Within-question, best baseline ({R['rq4']['best_baseline']})", b["within_auc"], b["ci"], INK2))
    if "e5" in X:
        m = X["e5"]["models"]
        rows.append(("Sampled answers: baselines only (M5)", m["M5"]["pooled_auc"], m["M5"]["pooled_auc_ci"], INK2))
        rows.append(("Sampled answers: baselines + hidden state (M7)", m["M7"]["pooled_auc"], m["M7"]["pooled_auc_ci"], VIOLET))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8.2, 0.52 * len(rows) + 1.6))
    hbar(ax, [r[0] for r in rows], [r[1] for r in rows], [r[2][0] for r in rows], [r[2][1] for r in rows], [r[3] for r in rows], (0.4, 1.06), ref=0.5)
    ax.set_xlabel("AUROC")
    ax.set_title("What does a hallucination probe measure? Mistral-7B-Instruct, Math\n"
                 "Rows use different evaluation sets; they are not an additive decomposition", loc="left", fontsize=11, pad=10)
    save(fig, dest, "fig_summary")


def sections(G, R, X, gdir, figs):
    L = ["## 8. Analyses added by amendment 2 (E0–E6)", "",
         "Amendment 2 was committed after the greedy test results were seen and before any S1, S2 or train-split result. "
         "Blocks marked *exploratory* use data whose results had already been seen when they were specified.", ""]
    if "e0" in X:
        e = X["e0"]
        fig_e0(e, figs)
        L += ["### E0 Original protocol (train split → test split)", "",
              f"Train: {e['n_train']} questions, greedy accuracy {f(e['train_accuracy'])}. Test questions that also appear in train: "
              f"{e['test_questions_also_in_train']}. Layer chosen on the train-internal validation split.", ""]
        rows = []
        for k, name in (("exact_o", "Exact answer probe, original extraction"), ("eoq_o", "End of question probe (original-path filter)"),
                        ("min_logit_exact_o", "Logits-min-exact, original extraction"), ("exact_u", "Exact answer probe, gold-blind extraction"),
                        ("eoq_u", "End of question probe (gold-blind filter)"), ("min_logit_exact_u", "Logits-min-exact, gold-blind extraction")):
            r = e[k]
            rows.append([name, r.get("layer", "—"), f"{f(r['test_auc_mean'])} ± {f(r['test_auc_std'])}", f(r.get("test_auc_full")),
                         f(r.get("test_auc_without_overlap")) if "test_auc_without_overlap" in r else "—", f"{r['paper']:.2f}", s(r["diff"]),
                         "yes" if r["within_0.05"] else "no"])
        L += table(["row", "layer", "test AUC mean ± std (bootstrap, 5 seeds)", "test AUC, no bootstrap", "without overlapping questions",
                    "paper", "ours − paper", "within ±0.05"], rows)
    if "e1" in X:
        L += ["### E1 Label audit (exploratory)", "",
              "Original: gold string is a substring of the answer. Corrected: final answer (gold-blind extraction, else last number of "
              "the answer) parsed as a number and compared with gold.", ""]
        rows = []
        for k, name in (("greedy_test", "Greedy, test"), ("greedy_train", "Greedy, train"), ("s1", "S1 samples")):
            if k in X["e1"]:
                r, t = X["e1"][k], X["e1"][k]["table"]
                rows.append([name, r["n"], t["orig1_corr1"], t["orig1_corr0"], t["orig0_corr1"], t["orig0_corr0"],
                             t["orig1_undetermined"] + t["orig0_undetermined"], f(r["original_accuracy"]), f(r["corrected_accuracy_determined"]),
                             pct(r["false_positive_share_of_original_correct"]), pct(r["false_negative_share_of_original_wrong"]),
                             r["differs_under_strict_rule"]])
        L += table(["set", "answers", "orig 1 / corr 1", "orig 1 / corr 0", "orig 0 / corr 1", "orig 0 / corr 0", "undetermined",
                    "original accuracy", "corrected accuracy", "orig-correct judged wrong", "orig-wrong judged correct",
                    "answers decided by the rounding clause"], rows)
        rows = [[name, k, v] for name in ("greedy_test", "greedy_train", "s1") if name in X["e1"] for k, v in X["e1"][name]["kinds"].items()]
        L += table(["set", "kind of disagreement (automatic)", "answers"], rows)
        blind = gdir / "label_review_claude.csv"
        if blind.exists():
            rev = {x["qid"]: x for x in csv.DictReader(open(gdir / "label_review.csv", encoding="utf-8-sig")) if x["set"] == "greedy_test"}
            cl = {x["qid"]: x["grade"] for x in csv.DictReader(open(blind, encoding="utf-8-sig"))}
            cnt = {}
            for q, x in rev.items():
                key = (x["original_label"], x["corrected_label"])
                cnt.setdefault(key, {}).setdefault(cl.get(q, "missing"), 0)
                cnt[key][cl.get(q, "missing")] += 1
            L += ["Blind re-grading by a Claude subagent (model review, not human verification), greedy test: all disagreements and a "
                  "random sample of 60 agreements, labels hidden.", ""]
            L += table(["original → corrected", "rows", "blind grade 0", "blind grade 1", "answer cut off", "unclear"],
                       [[f"{a} → {b}", sum(v.values()), v.get("0", 0), v.get("1", 0), v.get("cut", 0), v.get("unclear", 0)]
                        for (a, b), v in sorted(cnt.items(), reverse=True)])
    if "e3a" in X:
        e = X["e3a"]
        fig_e3a(e, figs)
        L += ["### E3-A Labels × extraction (exploratory)", "",
              "Gold-blind extraction: the same few-shot extractor for every answer. Original extraction: gold string match for answers "
              "graded correct, few-shot extractor otherwise. Each condition is trained separately with the same procedure.", ""]
        rows = []
        for c in "ABCD":
            a, b = e["inside_test"][c], e["common"][c]
            t = e.get("train_to_test", {}).get(c)
            rows.append([COND[c], a["n"], a["layer"], f"{f(a['auc_mean'])} ± {f(a['auc_std'])}", f"{f(b['auc_mean'])} ± {f(b['auc_std'])}",
                         f"{f(t['test_auc_full'])} {ci(t['test_auc_ci'])}" if t else "—", t["layer"] if t else "—"])
        L += table(["condition", "n (inside test)", "layer", "inside test 80/20, AUC ± std", f"common {e['n_common']} questions, AUC ± std",
                    "train → test AUC [95% CI]", "layer (train → test)"], rows)
        L += table([f"difference on the common {e['n_common']} questions (5-fold cross-fitted)", "ΔAUC [95% CI]", "bootstrap p", "Holm p"],
                   [[k, f"{s(v['diff'])} {sci(v['ci'])}", fp(v["p"]), fp(v["p_holm"])] for k, v in e["common_differences"].items()])
    if "e3bc" in X:
        e = X["e3bc"]
        L += ["### E3-B Extraction quality (exploratory)", ""]
        rows = []
        for k, name in (("greedy", "greedy"), ("s1", "S1")):
            r = e[k]
            for p, pn in (("u", "gold-blind"), ("o", "original")):
                rows.append([name, pn, pct(r[p]["valid"]), pct(r[p]["valid_among_correct"]), pct(r[p]["valid_among_wrong"]),
                             pct(r["extracted_value_equals_gold_among_correct"][p])])
        if "deterministic_parser" in e:
            d = e["deterministic_parser"]
            rows.append(["greedy", "deterministic parser (last number)", pct(d["valid"]), pct(d["valid_among_correct"]), pct(d["valid_among_wrong"]),
                         pct(d["value_equals_gold_among_correct"])])
        L += table(["answers", "extraction", "valid", "valid among correct", "valid among wrong", "extracted value = gold, among correct"], rows)
        rows = []
        for k, name in (("greedy", "greedy"), ("s1", "S1")):
            r, d = e[k], e[k]["last_token_diff_o_minus_u"]
            rows.append([name, r["both_valid"], pct(r["same_last_token"]), pct(r["same_last_token_among_correct"]), pct(r["same_last_token_among_wrong"]),
                         f"{d['mean']:.1f}", f"{d['mean_abs']:.1f}", pct(d["share_o_earlier"]), pct(d["share_o_later"])])
        L += table(["answers", "both valid", "same last token", "same, correct answers", "same, wrong answers",
                    "mean token offset (original − gold-blind)", "mean absolute offset", "original earlier", "original later"], rows)
        if "deterministic_parser" in e and "probe_orig_labels" in e["deterministic_parser"]:
            d = e["deterministic_parser"]
            L += table(["probe at the deterministic-parser position (inside test 80/20)", "n", "layer", "AUC ± std"],
                       [[name, d[k]["n"], d[k]["layer"], f"{f(d[k]['auc_mean'])} ± {f(d[k]['auc_std'])}"]
                        for k, name in (("probe_orig_labels", "original labels"), ("probe_corrected_labels", "corrected labels"))] +
                       [["same last token as gold-blind / original extraction", "—", "—",
                         f"{pct(d['same_last_token_as_u'])} / {pct(d['same_last_token_as_o'])}"]])
        L += ["### E3-C Position-only probe (exploratory)", "",
              "Features: index of the selected token, answer length, distance to the end, relative position. No hidden state. "
              "Greedy answers, original labels, 5-fold.", ""]
        names = {"u": "gold-blind extraction", "o": "original extraction", "det": "deterministic parser"}
        L += table(["position from", "n valid", "AUC, valid only [95% CI]", "AUC, all questions with a failure flag [95% CI]"],
                   [[names[p], v["valid_only"]["n"], f"{f(v['valid_only']['auc'])} {ci(v['valid_only']['ci'])}",
                     f"{f(v['all_with_failure_flag']['auc'])} {ci(v['all_with_failure_flag']['ci'])}"] for p, v in e["position_only"].items()])
    if "e2a" in X:
        L += ["### E2-A Agreement of type labels between a K-subsample and all 30 answers", "",
              "Types are not mutually exclusive, so each type is a binary label. Mean over 200 subsamples.", ""]
        for rule, name in (("code", "code thresholds"), ("paper", "paper wording")):
            r = X["e2a"][rule]
            L += table([f"type ({name})", "agreement K = 10", "kappa K = 10", "agreement K = 20", "kappa K = 20"],
                       [[TYPE_NAME[t], pct(r["10"]["agreement"][t]), f(r["10"]["kappa"][t]), pct(r["20"]["agreement"][t]), f(r["20"]["kappa"][t])] for t in TYPES] +
                       [["Jaccard of the type sets", f"{f(r['10']['jaccard'])} {ci(r['10']['jaccard_interval'])}", "—",
                         f"{f(r['20']['jaccard'])} {ci(r['20']['jaccard_interval'])}", "—"],
                        ["questions with any type changed", f"{pct(r['10']['any_type_differs'])}", "—", f"{pct(r['20']['any_type_differs'])}", "—"]])
    if "e2b" in X:
        e = X["e2b"]
        L += [f"### E2-B Independent resample (S2, {e['n_questions']} random questions, K = {e['k']}, different seed)", ""]
        for rule, name in (("code", "code thresholds"), ("paper", "paper wording")):
            r = e[rule]
            L += table([f"type ({name})", "share in S1", "share in S2", "agreement", "kappa"],
                       [[TYPE_NAME[t], pct(r["share_s1"][t]), pct(r["share_s2"][t]), pct(r["agreement"][t]), f(r["kappa"][t])] for t in TYPES] +
                       [["Jaccard of the type sets", "—", "—", f(r["jaccard"]), "—"],
                        ["questions with any type changed", "—", "—", pct(r["any_type_differs"]), "—"]])
        a = e["rq2a"]
        L += table(["RQ2(a) binary label (correct ≥ K/2), S1 vs S2", "value"], [
            ["observed disagreement", pct(a["observed_disagreement"])], ["parametric bootstrap mean", pct(a["simulated_mean"])],
            ["parametric bootstrap 97.5th percentile", pct(a["simulated_q975"])], ["verdict (prereg rule)", a["verdict"]],
            ["accuracy S1 / S2 on these questions", f"{f(a['accuracy_s1'])} / {f(a['accuracy_s2'])}"],
            ["correlation of per-question accuracy", f(a["corr_d"])], ["mean absolute difference of per-question accuracy", f(a["mean_abs_diff_d"])]])
    if "e4a" in X:
        L += ["### E4-A Difficulty-only baseline", "",
              "Score of an answer = share of correct answers among the other 29 samples of the same question.", ""]
        rows = []
        for key, name in (("correct", "original labels"), ("corr", "corrected labels")):
            r = X["e4a"][key]
            row = [name, r["n_answers"], f"{f(r['pooled_auc'])} {ci(r['ci'])}"]
            sub = r.get("s2_subset")
            row += [sub["n_answers"], f(sub["pooled_auc_s2_difficulty"]), f(sub["pooled_auc_loo_same_subset"])] if sub else ["—"] * 3
            rows.append(row)
        L += table(["labels", "answers", "pooled AUC, leave-one-out [95% CI]", "answers of S2 questions", "pooled AUC, difficulty from S2",
                    "pooled AUC, leave-one-out, same questions"], rows)
    for key, name in (("e5", "original labels"), ("e5_corrected_labels", "corrected labels")):
        if key not in X:
            continue
        e = X[key]
        if key == "e5":
            fig_e5(e, figs)
        L += [f"### E5 Hidden state beyond observable signals ({name})", "",
              f"{e['n_answers']} S1 answers with a valid gold-blind extraction, {e['n_questions']} questions, accuracy {f(e['accuracy'])}. "
              "5-fold cross-fitting by question.", ""]
        L += table(["model", "input", "pooled AUROC [95% CI]", "within-question AUROC [95% CI]", "AUPRC", "Brier", "log loss"],
                   [[m, e["inputs"][m], f"{f(v['pooled_auc'])} {ci(v['pooled_auc_ci'])}", f"{f(v['within_auc'])} {ci(v['within_auc_ci'])}",
                     f(v["auprc"]), f(v["brier"]), f(v["log_loss"])] for m, v in e["models"].items()])
        L += table(["difference", "pooled ΔAUROC [95% CI]", "within-question ΔAUROC [95% CI]"],
                   [[k, f"{s(v['diff'])} {sci(v['ci'])}", f"{s(e['within_differences'][k]['diff'])} {sci(e['within_differences'][k]['ci'])}"]
                    for k, v in e["differences"].items()] + [["verdict for M7 − M5 (prereg rule, ±0.03)", e["verdict_M7_minus_M5"], "—"]])
    if "e6" in X:
        e = X["e6"]
        fig_e6(e, figs)
        L += ["### E6 Selecting one of the 30 sampled answers", ""]
        L += table(["method", "accuracy [95% CI]", "accuracy, corrected labels", "minus majority vote [95% CI]", "bootstrap p", "Holm p"],
                   [[E6_NAME[m], f"{f(v['accuracy'])} {ci(v['ci'])}", f(v["accuracy_corrected_labels"]),
                     f"{s(v['minus_majority'])} {sci(v['minus_majority_ci'])}" if m != "majority" else "—",
                     fp(v["p_vs_majority"]) if "p_vs_majority" in v else "—", fp(v["p_holm"]) if "p_holm" in v else "—"]
                    for m, v in e["methods"].items()])
    fig_summary(G, R, X, figs)
    return L
