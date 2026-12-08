#!/usr/bin/env python
"""FINDINGS.md (tables only) and the two figures from the analysis JSON files.

  python make_findings.py results/<greedy run>/out results/<s1 run>/out
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": GRID,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "svg.fonttype": "none",
    "figure.facecolor": "white", "axes.facecolor": "white"})

bad = lambda v: v is None or v != v
f = lambda v: "n/a" if bad(v) else f"{v:.3f}"
s = lambda v: "n/a" if bad(v) else f"{v:+.3f}"
ci = lambda c: "n/a" if c is None or bad(c[0]) else f"[{c[0]:.3f}, {c[1]:.3f}]"
sci = lambda c: "n/a" if c is None or bad(c[0]) else f"[{c[0]:+.3f}, {c[1]:+.3f}]"
pct = lambda v: "n/a" if bad(v) else f"{100 * v:.1f}%"
METHOD = {"probe": "Exact-answer MLP probe (cross-fitted on greedy answers)", "mean_logprob": "Mean log-probability of answer tokens",
          "min_prob": "Minimum probability of answer tokens", "min_logit": "Minimum raw logit of answer tokens",
          "answer_string": "Answer-string features", "probe_train_split": "Probe trained on the train split (exploratory)"}
TYPES = ["A", "B1", "B2", "C1", "C2", "D", "E1", "E2"]
TYPE_NAME = {"A": "A refuses", "B1": "B1 always correct", "B2": "B2 mostly correct", "C1": "C1 same wrong, never correct",
             "C2": "C2 same wrong, sometimes correct", "D": "D two competing", "E1": "E1 many answers, never correct",
             "E2": "E2 many answers, sometimes correct"}


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def fig_rq4(r, dest):
    order = [m for m in ("probe", "mean_logprob", "min_prob", "min_logit", "answer_string") if m in r["methods"]]
    labels = {"probe": "Exact-answer\nprobe", "mean_logprob": "Mean token\nlog-prob", "min_prob": "Min token\nprobability",
              "min_logit": "Min token\nlogit", "answer_string": "Answer-string\nfeatures"}
    vals = [r["methods"][m]["within_auc"] for m in order]
    lo = [r["methods"][m]["within_auc"] - r["methods"][m]["ci"][0] for m in order]
    hi = [r["methods"][m]["ci"][1] - r["methods"][m]["within_auc"] for m in order]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = range(len(order))
    ax.bar(x, [v - 0.5 for v in vals], bottom=0.5, width=0.56, color=[BLUE] + [ORANGE] * (len(order) - 1), linewidth=0)
    ax.errorbar(x, vals, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1.2, capsize=4)
    for xi, v, h in zip(x, vals, hi):
        ax.annotate(f"{v:.3f}", (xi, v + h), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=9.5, color=INK)
    ax.axhline(0.5, color=INK2, linewidth=1, linestyle=(0, (2, 3)))
    ax.annotate("chance", (len(order) - 0.55, 0.5), textcoords="offset points", xytext=(0, 4), ha="right", fontsize=9, color=INK2)
    ax.set_xticks(list(x), [labels[m] for m in order])
    ax.set_ylim(min(0.4, min(vals) - 0.08), max(1.0, max(v + h for v, h in zip(vals, hi)) + 0.05))
    ax.set_ylabel("Within-question AUC")
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    ax.set_title("Telling a correct answer from a wrong one for the same question\n"
                 f"Mistral-7B-Instruct, Math, {r['n_questions']} questions with both kinds among 30 samples",
                 loc="left", fontsize=11, color=INK, pad=12)
    fig.text(0.125, -0.02, "Bars: mean over questions. Whiskers: 95% question-level bootstrap intervals.", fontsize=8.5, color=INK2)
    for ext in ("png", "svg"):
        fig.savefig(dest / f"fig_rq4.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_rq2b(r, dest):
    ks = ["10", "20", "30"]
    colors = {"10": AQUA, "20": ORANGE, "30": BLUE}
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    w = 0.26
    for i, k in enumerate(ks):
        xs = [t + (i - 1) * (w + 0.02) for t in range(len(TYPES))]
        vals = [100 * r[k]["share"][t] for t in TYPES]
        ax.bar(xs, vals, width=w, color=colors[k], linewidth=0, label=f"K = {k}")
        for xv, v in zip(xs, vals):
            ax.annotate(f"{v:.0f}", (xv, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(TYPES)), TYPES)
    ax.set_ylabel("Share of questions (%)")
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    ax.set_title("Error-type labels by number of samples K (thresholds as in the original code)\n"
                 "Mistral-7B-Instruct, Math, 650 questions; K = 10 and 20 are subsamples of the same 30 answers",
                 loc="left", fontsize=11, color=INK, pad=12)
    ax.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=INK2, ncol=3)
    fig.text(0.125, -0.02, "A refuses, B consistently correct, C consistently incorrect, D two competing, E many answers. "
                           "Types are not mutually exclusive.", fontsize=8.5, color=INK2)
    for ext in ("png", "svg"):
        fig.savefig(dest / f"fig_rq2b.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def rq4_tables(r, title):
    L = [f"### {title}", ""]
    L += table(["item", "value"], [
        ["questions with both a correct and a wrong answer (valid extraction)", r["n_questions"]],
        ["answers with a valid extracted answer / all answers", f"{r['n_answers_valid']} / {r['n_answers']}"],
        ["d, all questions: mean / q25 / median / q75", " / ".join(f(r["d_all"][k]) for k in ("mean", "q25", "median", "q75"))],
        ["d, this subset: mean / q25 / median / q75", " / ".join(f(r["d_subset"][k]) for k in ("mean", "q25", "median", "q75"))],
        ["greedy accuracy, all / subset", f"{f(r['greedy_accuracy_all'])} / {f(r['greedy_accuracy_subset'])}"]])
    L += table(["method", "within-question AUC [95% CI]", "pooled AUC over all valid answers", "probe − method [95% CI]"],
               [[METHOD[m], f"{f(v['within_auc'])} {ci(v['ci'])}", f(v["pooled_auc"]),
                 f"{s(r['probe_minus'][m]['diff'])} {sci(r['probe_minus'][m]['ci'])}" if m in r["probe_minus"] else "—"]
                for m, v in r["methods"].items()] + [["Random", "0.500", "0.500", "—"]])
    rows = [["probe within-question AUC CI lower bound > 0.5", r["verdict_1"]],
            [f"probe − best baseline ({r['best_baseline']}) paired CI lower bound > 0", r["verdict_2"]]]
    if "permutation" in r:
        p = r["permutation"]
        rows.append(["permutation null (labels shuffled within question, 1000)",
                     f"observed {f(p['observed'])}, null mean {f(p['null_mean'])}, null 97.5% {f(p['null_q975'])}, p = {p['p_value']:.4f}"])
    L += table(["rule", "result"], rows)
    return L


def rq3_table(r):
    L = table(["quantity", "value [95% CI]"], [
        ["questions", r["n"]], ["AUC(d)", f"{f(r['d']['auc'])} {ci(r['d']['ci'])}"],
        ["AUC(EoQ probe)", f"{f(r['eoq']['auc'])} {ci(r['eoq']['ci'])}"],
        ["AUC(exact probe)", f"{f(r['exact']['auc'])} {ci(r['exact']['ci'])}"],
        ["AUC(d + exact probe)", f"{f(r['d_plus_exact']['auc'])} {ci(r['d_plus_exact']['ci'])}"],
        ["ΔAUC = AUC(d + exact) − AUC(d)", f"{s(r['delta'])} {sci(r['delta_ci'])}"],
        ["ΔAUC CI half-width", f(r["delta_ci_halfwidth"])], ["Spearman(d, exact probe score)", f(r["spearman_d_exact"])],
        ["verdict (prereg rule, ±0.03)", r["verdict"]]])
    L += table(["d quintile", "n", "d range", "greedy accuracy", "exact probe AUC"],
               [[q["stratum"] + 1, q["n"], f"{f(q['d_min'])}–{f(q['d_max'])}", f(q["accuracy"]), f(q["exact_auc"])]
                for q in r["exact_auc_by_d_quintile"]])
    return L


def main():
    gdir, sdir = Path(sys.argv[1]), Path(sys.argv[2])
    G = json.loads((gdir / "results_greedy.json").read_text(encoding="utf-8"))
    R = json.loads((sdir / "results_full.json").read_text(encoding="utf-8"))
    extra = json.loads((ROOT / "runs.json").read_text(encoding="utf-8"))
    figs = ROOT / "figures"
    figs.mkdir(exist_ok=True)
    fig_rq4(R["rq4"], figs)
    fig_rq2b(R["rq2b"]["code"], figs)

    L = ["# ORGAD-AUDIT findings", "",
         "Audit of the Math probe in Orgad et al., \"LLMs Know More Than They Show\" (ICLR 2025). Tables only; definitions and "
         "decision rules are in `prereg.md`. Figures are in `figures/`.", "",
         "The parts are kept apart by when the analysis was fixed:", "",
         "- **Part A**: preregistered analyses (prereg v1 and amendment 1, fixed before any data).",
         "- **Part B**: amendment 2 (E0–E6), written while S1 was running; each block says whether it was fixed before its data or is exploratory.",
         "- **Part C**: amendment 3 (2×2 cross-decoding), written before any S1 result was opened.",
         "- **Part D**: exploratory analyses defined after results had been seen (amendment 4, Y1 and Y2; RQ4 extras).",
         "- **Part E**: validation on independent data with the statistic fixed beforehand (amendment 4, Y3; run under amendment 6).",
         "- **Part G**: amendment 5 (S2 over a fixed order, unified representations, answer selection); exploratory except E2-B.",
         "- **Part J**: amendment 7 (post-hoc, exploratory): three grading rules side by side (G0 original, G1 the corrected grading used so far, G2 whole-answer "
         "final-answer extraction), blind model review, the 713 first-line cases, token limit under each grading. The G2 re-analysis of the core results was not run.",
         "- **Part K**: amendment 8 (post-hoc): audit of the number parsing and rounding rule shared by G1 and G2, coverage of every grader, and how results that rest on "
         "the corrected grading (G1) are to be read: as results reproduced under one measurement rule.",
         "- **Part L**: amendment 9 (post-hoc, descriptive): strict numeric comparison as a sensitivity analysis (per-question counts, behaviour types), and three rates "
         "for every grader (correct / all answers, accuracy among determined, coverage).",
         "- **Part M**: amendment 10 (follow-up study, post-hoc): why alternative grader version 2 missed the criterion, alternative grader version 3 "
         "(extraction / equivalence / undetermined), its frozen independent validation sample and criterion. Human review not done; version 3 is not validated.",
         "- **Part I**: amendment 6 (probes trained on the independent train split, selection inside train, 2×2, answer selection), label audit material, "
         "checks on the exploratory pictures, token-limit sensitivity.",
         "- **Part H**: pointer to the exploratory prototype / RSA / geometry report.",
         "- **Part F**: runs, failed runs, excluded data, what was not done, how to reproduce.", "",
         "# Part A. Preregistered analyses", ""]
    L += ["## 1. Setup", ""]
    L += table(["item", "value"], [[k, v] for k, v in extra["setup"]])

    L += ["## 2. Data", ""]
    s1 = R["s1"]
    L += table(["quantity", "greedy", "S1 (K = 30, T = 1)"], [
        ["answers", G["n"], s1["n_answers"]], ["accuracy (original substring rule)", f(G["accuracy"]), f(s1["accuracy"])],
        ["mean answer length (tokens)", f"{G['answer_tokens_mean']:.1f}", f"{s1['answer_tokens_mean']:.1f}"],
        ["answers cut at max_new_tokens", G["hit_max_tokens"], pct(s1["hit_max_tokens"])],
        ["valid exact answer, same extractor for all (main)", f"{G['valid_exact_u']} / {G['n']}", pct(s1["valid_u"])],
        ["valid exact answer, original path", f"{G['valid_exact_o']} / {G['n']}", pct(s1["valid_o"])],
        ["extractor output NO ANSWER (main)", G["no_answer_u"], pct(s1["no_answer_u"])],
        ["valid extraction among correct / wrong answers (main)", "—", f"{pct(s1['valid_u_among_correct'])} / {pct(s1['valid_u_among_wrong'])}"],
        ["token log-prob at generation vs re-forward: mean abs. diff / corr", "—",
         f"{s1['logprob_gen_vs_forward']['mean_abs_diff']:.4f} / {s1['logprob_gen_vs_forward']['corr']:.4f}"]])
    dq = s1["d"]
    L += table(["d = per-question S1 accuracy", "value"], [
        ["mean", f(dq["mean"])], ["q10 / q25 / median / q75 / q90", " / ".join(f(dq[k]) for k in ("q10", "q25", "median", "q75", "q90"))],
        ["share with d = 0", pct(dq["share_0"])], ["share with d = 1", pct(dq["share_1"])],
        ["questions with both correct and wrong answers", s1["questions_with_both"]],
        ["AUC of d for greedy correctness (all 650)", f(s1["auc_d_for_greedy"])]])

    L += ["## 3. RQ1 replication", "", "Preregistered protocol: 80/20 split inside the test split (520 training questions), seeds 0, 5, 26, 42, 63, "
          "layer with the highest mean validation AUC.", ""]
    rq1, v = G["rq1"], G["rq1_verdict"]
    rows = []
    for key, name in (("eoq_valid_u", "End of question probe (main extraction filter)"), ("exact_u", "Exact answer probe (main extraction)"),
                      ("eoq_valid_o", "End of question probe (original-path filter)"), ("exact_o", "Exact answer probe (original path)")):
        rows.append([name, rq1[key]["layer"], f"{f(rq1[key]['auc_mean'])} ± {f(rq1[key]['auc_std'])}", f"{v[key]['paper']:.2f}",
                     s(v[key]["diff"]), "yes" if v[key]["reproduced"] else "no"])
    for path, name in (("u", "main extraction"), ("o", "original path")):
        k = f"min_logit_exact_{path}"
        rows.append([f"Logits-min-exact ({name})", "—", f"{f(rq1[k]['mean'])} ± {f(rq1[k]['std'])}", f"{v[k]['paper']:.2f}", s(v[k]["diff"]),
                     "yes" if v[k]["reproduced"] else "no"])
        for kk, nm in ((f"min_prob_exact_{path}", "Probas-min-exact"), (f"mean_logprob_exact_{path}", "Mean log-prob, exact")):
            rows.append([f"{nm} ({name})", "—", f"{f(rq1[kk]['mean'])} ± {f(rq1[kk]['std'])}", "—", "—", "—"])
    L += table(["row", "layer", "AUC mean ± std (5 seeds)", "paper", "ours − paper", "within ±0.05"], rows)
    if "original_protocol" in R:
        o = R["original_protocol"]
        L += ["Original protocol (amendment 1, item 5): probe trained on the train split "
              f"({o['n_train']} questions, greedy accuracy {f(o['train_accuracy'])}), test split bootstrapped per seed.", ""]
        rows = [[k, o[k].get("layer", "—"), f(o[k].get("validation_auc")), f"{f(o[k]['test_auc_mean'])} ± {f(o[k]['test_auc_std'])}",
                 f(o[k].get("test_auc_full")), o[k].get("n_train", "—"), o[k].get("n_test", "—")]
                for k in ("eoq_u", "exact_u", "min_logit_exact_u", "eoq_o", "exact_o", "min_logit_exact_o")]
        L += table(["row", "layer", "train-internal validation AUC", "test AUC mean ± std (bootstrap, 5 seeds)", "test AUC, no bootstrap",
                    "n train", "n test"], rows)
    L += ["Mean validation AUC by layer (preregistered protocol):", ""]
    L += table(["layer"] + [str(i) for i in range(32)],
               [[name] + [f"{x:.2f}" for x in rq1[key]["by_layer_mean"]] for key, name in
                (("eoq_valid_u", "EoQ"), ("exact_u", "exact (main)"), ("exact_o", "exact (original)"))])

    L += ["## 4. RQ4 within-question discrimination (main analysis)", ""]
    L += rq4_tables(R["rq4"], "Main: same extractor for every answer")
    L += rq4_tables(R["rq4_original_path"], "Sensitivity: original extraction path (gold match for correct answers)")

    L += ["## 5. RQ3 difficulty", ""]
    L += ["### Main extraction", ""] + rq3_table(R["rq3"])
    L += ["### Original extraction path", ""] + rq3_table(R["rq3_original_path"])

    L += ["## 6. RQ2(b) type labels by K", "", "RQ2(a) was not run (amendment 1). K = 10 and 20: 200 subsamples without replacement "
          "of the 30 S1 answers per question; brackets are the 2.5–97.5 percentiles over subsamples.", ""]
    for rule, name in (("code", "Thresholds as in the original code (proportional to K)"), ("paper", "Thresholds as worded in the paper (5 and 10 absolute)")):
        r = R["rq2b"][rule]
        L += [f"### {name}", ""]
        L += table(["type", "K = 10 share", "K = 20 share", "K = 30 share", "membership differs from K = 30: K = 10", "K = 20"],
                   [[TYPE_NAME[t], f"{pct(r['10']['share'][t])} {ci(r['10']['share_interval'][t])}",
                     f"{pct(r['20']['share'][t])} {ci(r['20']['share_interval'][t])}", pct(r["30"]["share"][t]),
                     pct(r["10"]["differs_from_k30"][t]), pct(r["20"]["differs_from_k30"][t])] for t in TYPES] +
                   [["no type", pct(r["10"]["no_type"]), pct(r["20"]["no_type"]), pct(r["30"]["no_type"]), "—", "—"],
                    ["any type differs from K = 30", "—", "—", "—",
                     f"{pct(r['10']['any_type_differs_from_k30'])} {ci(r['10']['any_type_differs_interval'])}",
                     f"{pct(r['20']['any_type_differs_from_k30'])} {ci(r['20']['any_type_differs_interval'])}"]])

    L += ["## 7. RQ5 answer surface", ""]
    q = G["rq5"]
    L += table(["model (5-fold cross-fitted, greedy correctness)", "AUC [95% CI]"], [
        ["Answer-string features: " + ", ".join(q["features"]), f"{f(q['answer_string']['auc'])} {ci(q['answer_string']['ci'])}"],
        ["Answer-string features, questions with a valid extraction only", f(q["answer_string_valid_u"]["auc"])],
        ["Question TF-IDF (1–2 grams) only", f"{f(q['question_tfidf']['auc'])} {ci(q['question_tfidf']['ci'])}"]])

    X = {}
    for d in (gdir, sdir, *(Path(p) for p in sys.argv[3:])):
        if (d / "results_ext.json").exists():
            X.update(json.loads((d / "results_ext.json").read_text(encoding="utf-8")))
    if X:
        import make_findings_ext
        L += ["# Part B. Amendment 2 (E0–E6)", "",
              "Added by amendment 2 while S1 was running. E1 and E3 are exploratory (greedy results had been seen); E0, E2, E4, E5, E6 were "
              "fixed before their data. The only verdict added by amendment 2 is ΔAUC(M7 − M5) in E5.", ""]
        L += make_findings_ext.sections(G, R, X, gdir, figs)

    import make_findings_xy as XY
    load = lambda name: json.loads((sdir / name).read_text(encoding="utf-8")) if (sdir / name).exists() else {}
    XR, Y = load("results_x.json"), load("results_y.json")
    if XR:
        L += XY.x_sections(XR, figs)
    L += XY.y_sections(Y, XR)

    L += ["## D3. Exploratory additions to RQ4 (not preregistered as confirmatory)", ""]
    L += ["### RQ4 by d tercile of the subset", ""]
    L += table(["tercile", "n", "d range"] + [m for m in R["rq4"]["methods"]],
               [[t["tercile"] + 1, t["n"], f"{f(t['d_min'])}–{f(t['d_max'])}"] + [f(t[m]) for m in R["rq4"]["methods"]]
                for t in R["rq4_by_d_exploratory"]])
    L += ["### RQ4 probe at the other saved layers", ""]
    L += table(["layer", "within-question AUC [95% CI]", "pooled AUC"],
               [[f"{R['layers']['exact_u']} (selected)", f"{f(R['rq4']['methods']['probe']['within_auc'])} {ci(R['rq4']['methods']['probe']['ci'])}",
                 f(R["rq4"]["methods"]["probe"]["pooled_auc"])]] +
               [[k, f"{f(v['within_auc'])} {ci(v['ci'])}", f(v["pooled_auc"])] for k, v in R["rq4_other_layers_exploratory"].items()])
    if "probe_train_split" in R["rq4"]["methods"]:
        L += ["### RQ4 with the probe trained on the train split", ""]
        m = R["rq4"]["methods"]["probe_train_split"]
        L += table(["quantity", "value"], [["within-question AUC [95% CI]", f"{f(m['within_auc'])} {ci(m['ci'])}"], ["pooled AUC", f(m["pooled_auc"])]] +
                   [[f"train-split probe − {k}", f"{s(v['diff'])} {sci(v['ci'])}"] for k, v in R["rq4"]["probe_train_split_minus"].items()])

    part_e = None
    if len(sys.argv) > 4:
        import make_findings_t
        part_e = make_findings_t.part_e(sys.argv[4])
    L += part_e or XY.y3_sections(Y)

    if len(sys.argv) > 3:
        import make_findings_g
        L += make_findings_g.sections(sys.argv[3])
    if len(sys.argv) > 4:
        L += make_findings_t.sections(sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else None)
    L += ["# Part H. Behavioural prototypes, RSA and geometry (exploratory)", "",
          "Reported in full in `BPR_EXPLORATORY.md` (plan: `BPR_PLAN.md`); generated by `make_bpr.py` from `results_bpr.json`, `results_rsa.json` and "
          "`results_bpr_geo.json`. Nothing there is preregistered.", ""]

    import make_findings_g2
    L += make_findings_g2.sections()
    import make_findings_num
    L += make_findings_num.sections()
    import make_findings_strict
    L += make_findings_strict.sections()
    import make_findings_g3
    L += make_findings_g3.sections()
    import make_findings_viz3
    L += make_findings_viz3.sections()
    L += ["# Part F. Runs, failures, exclusions, reproduction", "", "## F1. Runs and cost (including failed launches)", ""]
    L += table(["run", "instance", "GPU", "$/h", "purpose", "outcome", "cost ($)"], extra["runs"])
    L += table(["item", "value"], [[k, v] for k, v in extra["cost"]])
    L += ["## F2. Excluded data", ""]
    L += table(["what", "count", "why / where it matters"], extra["excluded"])
    L += ["## F3. Not done", ""]
    L += table(["item", "reason"], extra["not_done"])
    if extra.get("resolved"):
        L += ["## F3b. Items that were held or dropped earlier and have since been done", "",
              "Earlier amendments and progress notes list these as held or not done. That was their state at the time; this table is the current state.", ""]
        L += table(["item", "history and where the result is"], extra["resolved"])
    L += ["## F4. Reproduction", "", "Every number above is read from a JSON file written by the command in the same row. "
          "Raw generations (`*.jsonl`) and features (`*.npz`) are under `results/<run>/out/` with `sha256.txt`.", ""]
    L += table(["part", "command", "output"], extra["reproduce"])
    (ROOT / "FINDINGS.md").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("wrote FINDINGS.md and figures/")


if __name__ == "__main__":
    main()
