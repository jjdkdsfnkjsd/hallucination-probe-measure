"""FINDINGS Part N (amendment 12, post-hoc exploratory): geometry of each of the 8 behaviour types before and after removing
length, truncation and accuracy components. Reads figures/viz3_manifest.json (written by analyze_viz3.py); computes nothing."""
import json
from pathlib import Path

FIG = Path(__file__).parent / "figures"
TYPES = ["A", "B1", "B2", "C1", "C2", "D", "E1", "E2"]
CONDS = ("raw", "res_len", "res_len_acc")
GRADING = {"orig|code": "original grader", "corr|code": "alternative grader version 1"}
REP = {"R1": "sampling mean vector", "R2": "greedy answer vector"}

I6_NOTE = ("**Limit of this number (added with amendment 12; the number itself is unchanged).** 'Has any type' against PC1 is one binary label on one unsupervised axis. "
           "It does not ask whether each of the 8 behaviour types has a geometry of its own, which was the question the type analysis started from, and the 7 groups of the "
           "table below merge C1/C2 and E1/E2 and put a question with several types into one group. No reason for choosing this summary was recorded in the preregistration, "
           "the commit or the script. The per-type, multi-label analysis is in Part N; neither this number nor Part N shows that type-specific structure is absent.")


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows] + [""]


def a(d):
    return f"{d['auc']:.3f} [{d['ci95'][0]:.2f}, {d['ci95'][1]:.2f}]" if d and "auc" in d else "–"


def sections():
    f = FIG / "viz3_manifest.json"
    if not f.exists():
        return []
    M = json.loads(f.read_text(encoding="utf-8"))
    L = ["# Part N. Amendment 12 (post-hoc, exploratory): geometry of each behaviour type before and after removing length, truncation and accuracy components", "",
         "Written after the results of Part I6 were known; not preregistered; no GPU, stored vectors only. Nothing in Parts A–M was changed. "
         "**This part does not conclude that type-specific structure is absent.** No correction for multiple comparisons "
         "(7 types × 3 conditions × 2 comparison sets × 2 vectors × 2 gradings). Type A has 5 (original grader) or 7 (version 1) questions and is not analysed "
         f"(minimum {M['min_questions_per_type']}).", "",
         "## N1. Why, and what was done", "",
         "Part I6 summarised the residualised vectors by the AUROC of 'has any type' against PC1 (0.872 → 0.518) and by a cosine table over 7 exclusive groups. "
         "That does not answer whether each behaviour type has its own geometry. Here the 8 types are kept separate and multi-label (a question counts for every type it has).", "",
         f"- Vectors: R1 = {M['representations']['R1']} (the vectors of Part I6); R2 = {M['representations']['R2']} (does not contain the sampled answers that define the type).",
         "- Conditions: before; truncation rate and mean answer length regressed out (R2 additionally the greedy answer's own length and truncation flag); the same plus the share of "
         "correct answers under the grading in use. Ordinary least squares per dimension.",
         "- Probe: one logistic regression per type (C = 1), 5 folds (the folds of Part I6). **For each fold the regression coefficients are estimated on the four training folds only** "
         "and applied to the training and the held-out vectors; centring, the rotation into the span of the training rows and the classifier are fitted on the training folds only. "
         "Out-of-fold scores are pooled over folds; 95% CI by question bootstrap (1,000). 'Typed only' = the same with questions without any type left out.",
         "- Cohesion and type-by-type similarity (descriptive): each question's residual is taken with the coefficients of the folds it is not in (as in Part I6); in every condition the "
         "650 vectors are then centred on their overall mean and scaled to unit length, and cosine is the dot product of these vectors. Cohesion = mean cosine between two questions of the "
         "type minus mean cosine between a question of the type and a question without it; p from 500 permutations of the type label.",
         "- Leak test on synthetic data: changing the vectors, covariates and labels of the other held-out questions leaves the score of a held-out question unchanged (difference 0.0), and the residual of a held-out fold moves exactly by a perturbation of that fold (coefficients unchanged, 5e-07).",
         "- Check against Part I6: with these vectors the script gives the same variance removed (19.7%), PC1 AUROC of 'no type' (0.872 → 0.518) and group cohesion (no type +0.205 → +0.001).", "",
         "Figures: `figures/fig_viz3_types_small_multiples.png` (PCA and UMAP, 8 types × 3 conditions), `fig_viz3_type_auroc.png` (title cut at the right edge; "
         "`fig_viz3_type_auroc_v2.png` is the same data re-rendered from the manifest by `render_viz3.py`), `fig_viz3_type_cosine.png`. The UMAP of each condition is fitted on the 650 "
         "question vectors of that condition; it is not the embedding of the earlier UMAP figure.", "",
         "## N2. Types are multi-label, and nearly determined by the removed covariates", ""]
    rows = []
    for ls, R in M["results"].items():
        rows.append([GRADING[ls]] + [R["types"][t] for t in TYPES] + [R["no_type"], ", ".join(f"{k} types: {v}" for k, v in R["questions_by_number_of_types"].items()),
                                                                     ", ".join(f"{k} {v}" for k, v in R["co_occurrence"].items())])
    L += table(["grading"] + TYPES + ["no type", "questions by number of types", "co-occurring types"], rows)
    for ls, R in M["results"].items():
        c = R["covariate_means_by_type"]
        L += [f"Means by type, {GRADING[ls]} (truncation rate / mean answer tokens / share correct): " +
              "; ".join(f"{t} {c[t]['truncation_rate']:.2f} / {c[t]['mean_tokens']:.0f} / {c[t]['accuracy']:.2f}" for t in TYPES + ["no type"] if t in c) + ".", ""]
    L += ["A type is a function of the 30 answers of the question (number correct, size of the largest wrong cluster, number of wrong clusters). "
          "The covariates alone therefore predict it (table N3, last columns). A probe AUROC above 0.5 does not by itself separate 'geometry of the type' from 'accuracy is readable from the vector'.", "",
          "## N3. One-vs-rest probe AUROC per type", ""]
    for ls, R in M["results"].items():
        for rep in ("R1", "R2"):
            O = R["reps"][rep]
            L += [f"**{GRADING[ls]}, {REP[rep]}.** Variance removed: length + truncation {O['res_len']['variance_removed_share']:.1%}, plus accuracy {O['res_len_acc']['variance_removed_share']:.1%}. "
                  "Each cell: type vs all other questions; second line of numbers = type vs other typed questions only.", ""]
            rows = []
            for t in TYPES:
                p = {c: O[c]["per_type"][t] for c in CONDS}
                if p["raw"].get("insufficient"):
                    rows.append([t, p["raw"]["n"]] + ["insufficient"] * 5)
                    continue
                rows.append([t, p["raw"]["n"]] + [a(p[c]["probe_all_questions"]) + " / " + a(p[c]["probe_typed_questions_only"]) for c in CONDS] +
                            [a(p["res_len"].get("covariates_alone_all_questions")), a(p["res_len_acc"].get("covariates_alone_all_questions"))])
            rows.append(["macro mean (7 types), all questions", ""] + [f"{O[c]['multi_label']['macro_auc']:.3f}" for c in CONDS] + ["", ""])
            rows.append(["no type vs typed", O["raw"]["per_type"]["no type"]["n"]] + [a(O[c]["per_type"]["no type"]["probe_all_questions"]) for c in CONDS] + ["", ""])
            L += table(["type", "questions", "before: all / typed only", "length + truncation removed", "length + truncation + accuracy removed",
                        "covariates alone: length + truncation", "covariates alone: + accuracy"], rows)
    L += ["## N4. Cohesion inside a type (mean cosine inside − to questions without the type) and pair AUC", "",
          "Pair AUC = probability that two questions of the type are more similar than a question of the type and one without it. p = permutation of the type label, uncorrected. "
          "With 118–130 questions a difference of +0.005 has p 0.006 (B2, sampling mean, original grader): the test detects very small differences; read the size, not the p.", ""]
    for ls, R in M["results"].items():
        for rep in ("R1", "R2"):
            O = R["reps"][rep]
            rows = []
            for t in TYPES + ["no type"]:
                cs = [O[c]["per_type"][t]["cohesion"] for c in CONDS]
                if cs[0].get("insufficient"):
                    continue
                rows.append([t, cs[0]["n"]] + [f"{c['difference']:+.3f} (pair AUC {c['pair_auc']:.3f}; p {c['perm_p']:.3f})" for c in cs])
            L += [f"**{GRADING[ls]}, {REP[rep]}.**", ""]
            L += table(["type", "questions", "before", "length + truncation removed", "length + truncation + accuracy removed"], rows)
    L += ["## N5. Similarity between types (mean cosine between the questions of two types; diagonal = inside the type)", "",
          "Sampling mean vector. Rows and columns: " + ", ".join(M["type_order"]) + ". Pairs of a question with itself are left out.", ""]
    for ls, R in M["results"].items():
        for c in CONDS:
            Mx = R["reps"]["R1"][c]["type_by_type_mean_cosine"]
            L += [f"**{GRADING[ls]}, {M['conditions'][c]}.**", ""]
            L += table([""] + M["type_order"], [[t] + ["–" if v is None else f"{v:+.3f}" for v in row] for t, row in zip(M["type_order"], Mx)])
    o, k = M["results"]["orig|code"]["reps"], M["results"]["corr|code"]["reps"]
    e1 = lambda r, c: a(k[r][c]["per_type"]["E1"]["probe_all_questions"])
    L += ["## N6. What the numbers say, and what they do not", "",
          f"- **Before removal the structure is mostly one contrast, typed vs no type.** Original grader, sampling mean: C1, C2 and D are as similar to each other as to themselves "
          f"(N5, before), and 'no type' questions are cut at the token limit far more often (N2).",
          f"- **After removing length and truncation**, the macro AUROC goes from {o['R1']['raw']['multi_label']['macro_auc']:.3f} to {o['R1']['res_len']['multi_label']['macro_auc']:.3f} "
          f"(sampling mean) and from {o['R2']['raw']['multi_label']['macro_auc']:.3f} to {o['R2']['res_len']['multi_label']['macro_auc']:.3f} (greedy); **after also removing accuracy**, "
          f"to {o['R1']['res_len_acc']['multi_label']['macro_auc']:.3f} and {o['R2']['res_len_acc']['multi_label']['macro_auc']:.3f}. Cohesion falls from +0.05…+0.19 to −0.003…+0.045.",
          "- **Sampling mean vs greedy vector.** The sampling mean vector is the mean of the same 30 answers that define the type, so it can carry the content of those answers. "
          "The greedy vector does not. Residual AUROCs are lower on the greedy vector in most cells. The two vectors were residualised on different covariate sets "
          "(the greedy vector also on its own length and truncation flag), so the two columns are not a like-for-like comparison.",
          f"- **Original grader vs alternative grader version 1.** Type membership changes with the grading (N2: B1 118 → 39, C1 45 → 74, no type 268 → 356). "
          f"Macro AUROC, sampling mean: {o['R1']['raw']['multi_label']['macro_auc']:.3f} / {o['R1']['res_len']['multi_label']['macro_auc']:.3f} / {o['R1']['res_len_acc']['multi_label']['macro_auc']:.3f} "
          f"(original) and {k['R1']['raw']['multi_label']['macro_auc']:.3f} / {k['R1']['res_len']['multi_label']['macro_auc']:.3f} / {k['R1']['res_len_acc']['multi_label']['macro_auc']:.3f} (version 1). "
          "Version 1 is not validated by human review; neither grading is treated as ground truth.",
          f"- **E1 (many different wrong answers, never correct) under version 1.** Sampling mean vector: {e1('R1', 'raw')} before, {e1('R1', 'res_len')} after length + truncation, "
          f"{e1('R1', 'res_len_acc')} after accuracy as well ({k['R1']['raw']['per_type']['E1']['n']} questions). Greedy vector: {e1('R2', 'raw')}, {e1('R2', 'res_len')}, {e1('R2', 'res_len_acc')}. "
          "The residual 0.707 is the largest residual value in this part, it rests on 16 questions, it is one of about 170 uncorrected comparisons, and it is not seen on the greedy vector. "
          "It is a candidate to test on new data, not a finding.",
          "- **Small samples.** D, E1 and E2 have 12–22 questions (2–5 per held-out fold). Their intervals are wide; an interval that includes 0.5 is not evidence of no difference. "
          "Pooled out-of-fold AUROCs below 0.5 (for example E2 on the greedy vector, 0.365) can arise from pooling the scores of five classifiers with few positives.",
          "- **Non-linear dependence is left in.** The regression is linear. B1 is 'all 30 answers correct', a threshold of the accuracy; what remains for B1 after removing accuracy "
          "(0.56–0.61 original grader) may be that threshold and not a separate structure.",
          "- **Over-control.** Length, truncation and accuracy are behaviour of the model on the question and are part of how the types are defined. Removing them can remove "
          "type-related information. A structure that disappears is not shown to be an artefact.",
          "- **Not concluded:** that the behaviour types have no geometry of their own. What can be said: in these vectors, at this layer and position, with linear removal of three covariates, "
          "the per-type probe AUROCs lie between 0.37 and 0.73 with wide intervals, and no type-specific structure is established.", ""]
    return L
