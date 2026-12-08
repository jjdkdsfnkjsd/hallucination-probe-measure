# What Does a Hallucination Probe Really Measure?

*A Measurement Audit of "LLMs Know More Than They Show"*

Anonymized reproducibility materials for a submission to the ICLR 2027 Blogpost Track: code, stored results, figures, the preregistration with every amendment, and the record of failed runs and negative results.

## 1. Purpose

Orgad et al., "LLMs Know More Than They Show: On the Intrinsic Representation of LLM Hallucinations" (ICLR 2025), train linear probes on internal representations to predict whether a generated answer is correct. This audit asks what that probe measures on the paper's **Math** setting, and looks at four measurement choices:

1. **the grader**: the original grader marks an answer correct when the gold number occurs anywhere in the answer text;
2. **the token position** of the probed representation: the original extraction locates the "exact answer" token with the help of the gold answer, an alternative extraction does not use the gold;
3. **question difficulty** as a baseline for anything that looks like "the model knows";
4. **repeated generation** (30 samples per question) and the behaviour types derived from it.

## 2. Model, data, upstream code

| | |
|---|---|
| Model | `mistralai/Mistral-7B-Instruct-v0.2`, revision `f34bdf28eac2f42ef39caa783a0790ca99ba9bc8`, bfloat16 (Apache-2.0) |
| Data | `AnswerableMath_test.csv` (650 questions) and `AnswerableMath.csv` (1,950-question train split), as shipped in the upstream repository |
| Paper | Orgad et al., ICLR 2025, arXiv:2410.02707 |
| Upstream code | https://github.com/technion-cs-nlp/LLMsKnow, commit `bee3ec5787e72f09ec1603e50e9b64c41fbc6f23` (MIT license) |
| Prompt | question + " Answer shortly." in the `[INST]` template |
| Generation | greedy, max 200 new tokens; sampling K = 30, temperature 1.0, top-k 50, max 100 new tokens (seeds 0 and 5); 512-token runs for 100 questions |

The upstream repository is **not** copied here. To regenerate data, clone it at the commit above into `LLMsKnow/`; `run.py` reads the two CSV files from `LLMsKnow/data/`. The questions and gold answers of that dataset appear inside the stored answer files of this repository (`results/*/out/*.jsonl`, review CSVs); they come from the upstream repository under its MIT license.

## 3. Repository structure

| Path | Content |
|---|---|
| `prereg.md` | Preregistration and all amendments (1–14), with an execution record after each amendment. Amendments 13 and 14 were written after the last commit of the working repository and are in `prereg.md` only. **Written in Korean** (the working language of the study); not translated |
| `prereg_history/` | Every committed version of `prereg.md`, in order (file name: order, time, short hash) |
| `COMMIT_HISTORY.md` | All 38 commits of the working repository in order (hash, time, subject). The git history itself is not distributed |
| `FINDINGS.md` | Every reported number, by part (A preregistered … M follow-up), with failed runs, excluded data and what was not done (Part F). English |
| `BLOG_EVIDENCE_MAP.md` | Which statement of the post rests on which result, and which statements are not supported (Korean) |
| `BPR_EXPLORATORY.md`, `BPR_PLAN.md`, `bpr_notes.md` | Exploratory analysis of behaviour-type prototypes, RSA and geometry (Korean) |
| `runs.json` | Setup, every GPU run including failed launches, cost, exclusions, not-done list, reproduction commands |
| `run.py`, `extra.py`, `remote.sh` | GPU job: generation, grading by the original rule, exact-answer extraction, representation extraction |
| `launch.py`, `watchdog.py`, `wait_run.py`, `vast_util.py` | Launching and guarding the rented GPU instance (no credentials inside) |
| `analyze*.py` | Probe training / evaluation and all statistics (see section 6) |
| `numparse.py`, `analyze_ext.py::annotate`, `grade_g2.py`, `grade_g3.py` | Graders: alternative versions 1, 2, 3. The original grader is `run.py::correct_math` |
| `make_findings*.py`, `make_bpr.py`, `make_viz*.py`, `render_viz3.py` | Generate `FINDINGS.md`, `BPR_EXPLORATORY.md` and the figures |
| `analyze_oneline.py`, `oneline_check/` | Amendment 13 (post-hoc robustness check): the main comparisons restricted to single-line answers. Result JSON only; **not yet written up in `FINDINGS.md`** |
| `analyze_g2re.py`, `g2_reanalysis/` | Amendment 14 (post-hoc, exploratory): the main probe comparisons with labels of alternative grader version 2, answers it leaves undetermined excluded. Result JSON and probe scores only; **not yet written up in `FINDINGS.md`** |
| `make_blog_figs.py`, `make_blog_gallery.py`, `blog_figures/` | Figures redrawn for the post from the stored results (English and Korean versions) and their manifest |
| `figures/` | All figures (PNG, SVG) and their manifests |
| `summaries/` | The result JSON files of every analysis (copies of `results/<run>/out/results_*.json`) |
| `results/<run>/` | Per run: job log, `meta.json`, `timing.json`, `pip_freeze.txt`, checksum record, answers (`*.jsonl`: text, token ids, log-probabilities, extraction spans), result JSON. **Representation arrays are not included** (section 7) |
| `label_audit/`, `g2_audit/` | Grading audits: samples, model-review files, three graders side by side, numeric-comparison audit, rules for human review |
| `g3_validation/` | Follow-up study: failure analysis of grader version 2, design of version 3, validation protocol (Korean). Sample, reference labels and frozen grader outputs are withheld until the review is finished (section 9) |
| `check_headline_numbers.py` | Prints the headline numbers from the stored result files |
| `verify_outputs.py`, `OUTPUT_MANIFEST.json` | Checksums of results, figures and documents in the working repository |
| `requirements.txt`, `requirements-gpu.txt` | CPU analysis environment; full `pip freeze` of the GPU job |

Run directories: `20261206_180337_greedy` (greedy, test), `20261206_184537_s1` (first repeated-generation set), `20261207_005833_extra` (second, independent repeated-generation set and re-forward features), `20261207_035918_extra` (greedy, train split), `20261207_102953_tok` and `20261207_110439_tok` (512-token runs), `20261206_17*_bench` (benchmark; first launch failed), `20261206_221254_extra` (run lost at retrieval; see `FINDINGS.md` Part F).

## 4. Installation

```
python -m venv .venv && . .venv/bin/activate      # Python 3.12
pip install -r requirements.txt                    # CPU analyses
pip install -r requirements-gpu.txt                # only to regenerate answers and representations (CUDA GPU, 24 GB+)
git clone https://github.com/technion-cs-nlp/LLMsKnow && git -C LLMsKnow checkout bee3ec5787e72f09ec1603e50e9b64c41fbc6f23
```

## 5. Headline numbers: where each comes from

`python check_headline_numbers.py` prints every value below from the stored files (CPU, seconds). "Recompute" needs the representation arrays (section 7) unless marked CPU-only. `<greedy>`, `<s1>`, `<extra>`, `<train>`, `<tok1>`, `<tok2>` stand for `results/<run>/out` of the runs listed above.

| Finding | Reported result | Script | Result file (path inside) | Reproduction command |
|---|---|---|---|---|
| Original protocol reproduced, answer-dependent extraction, probe trained on the train split | AUROC 0.969 | `analyze_t.py` | `summaries/20261207_035918_extra__results_t.json` (`protocol/variants/as_is/exact_o/test_auc_mean`) | `python analyze_t.py <greedy> <s1> <extra> <train>` |
| Same protocol, answer-agnostic extraction | AUROC 0.783 | `analyze_t.py` | same file (`protocol/variants/as_is/exact_u/test_auc_mean`) | same |
| Grader × extraction interaction (A−B)−(C−D), within-question AUROC | 0.193 | `analyze_t.py` | same file (`strict/variants/as_is/s1/two_by_two/differences/within/interaction (A-B)-(C-D)/diff`) | same |
| Questions whose behaviour-type set changes between two independent 30-sample sets | 21.4% | `analyze_s2.py` | `summaries/20261207_005833_extra__results_s2.json` (`n650/orig\|code/fine/_overall/any_type_differs`) | `python analyze_s2.py <greedy> <s1> <extra>` |
| Question-difficulty baseline | AUROC 0.953 | `analyze_ext.py` | `summaries/20261206_184537_s1__results_ext.json` (`e4a/correct/pooled_auc`) | `python analyze_ext.py <greedy> <s1> --extra <extra>` |
| Answer-agnostic probe vs answer-string baseline, within question, independent resamples, 200 preregistered questions | 0.744 vs 0.643 (difference +0.102) | `analyze_t.py` | `…results_t.json` (`y3/exact3\|s2_200/labels/corr/s2/cols/probe L14/within`, `…/answer_string (train split)/within`) | `python analyze_t.py <greedy> <s1> <extra> <train>` |
| Type classification from vector dispersion (exploratory) | AUROC 0.900 | `analyze_bpr_geo.py` | `summaries/20261206_184537_s1__results_bpr_geo.json` (`orig\|code/tests/pair_E\|raw/auc`) | `python analyze_bpr.py …; python analyze_bpr_geo.py …` (arguments in `runs.json`) |
| PC1 vs share of answers cut at the token limit | Spearman 0.89 | `make_viz.py` | `figures/viz_manifest.json` (`pc1_spearman/share_hit_token_limit`) | `python make_viz.py <greedy> <s1> <extra>` |
| "Typed vs no type" by PC1, before → after removing length/truncation components | AUROC 0.872 → 0.518 | `make_viz2.py` | `figures/viz2_manifest.json` (`residualised/auc_typed_vs_no_type_by_pc1`) | `python make_viz2.py <greedy> <s1> <extra>` |
| Answer selection accuracy by method | table printed by `check_headline_numbers.py`; e.g. corrected grading: majority 0.345, greedy 0.395, answer-agnostic probe 0.391–0.393, answer-dependent probe 0.388–0.457, oracle 0.559 | `analyze_t.py` | `…results_t.json` (`select/variants/as_is/common\|graded_corr/methods`, `…/common\|graded_orig/methods`) | `python analyze_t.py <greedy> <s1> <extra> <train>` |

All values were checked against the stored files when this snapshot was made (0.9693, 0.7827, 0.1934, 0.2138, 0.9529, 0.7443, 0.6425, 0.9000, 0.8931, 0.8720, 0.5177).

"Corrected grading" in file names and keys (`corr`) is alternative grader version 1. It is one measurement rule and has not been validated by human review; results that use it are results under that rule (`FINDINGS.md` Part K6).

## 6. Commands per experiment and per figure/table

| Part of `FINDINGS.md` | Command | Output | Needs representations |
|---|---|---|---|
| A (preregistered RQ1–RQ5) | `python analyze.py greedy <greedy>; python analyze.py full <greedy> <s1>` | `results_greedy.json`, `results_full.json`; `figures/fig_rq*.{png,svg}`, `fig_summary` via `make_findings.py` | yes |
| B (E0–E6) | `python analyze_ext.py <greedy> <s1> --extra <extra>` | `results_ext.json`; `fig_e3a`, `fig_e5`, `fig_e6` | yes |
| B (E2-B), G1 | `python analyze_s2.py <greedy> <s1> <extra>` | `results_s2.json` | see section 8 |
| C (2×2 cross-decoding) | `python analyze_x.py <greedy> <s1>` | `results_x.json`; `fig_x2x2` | yes |
| D | `python analyze_y.py <greedy> <s1>` | `results_y.json` | yes |
| G2–G4 | `python analyze_u.py <greedy> <s1> <extra>` | `results_u.json` | yes |
| E, I1–I4 | `python analyze_t.py <greedy> <s1> <extra> <train>` | `results_t.json` | yes |
| I5 | `python make_label_audit.py <greedy> <s1>` | `label_audit/` | no |
| I6 | `python make_viz2.py <greedy> <s1> <extra>` | `figures/fig_viz2_*.png`, `viz2_manifest.json` | yes |
| I7 | `python analyze_tok.py <greedy> <s1> <extra> <train> <tok1> <tok2>` | `results_tok.json` | yes |
| H | `python analyze_bpr.py …; python analyze_rsa.py …; python analyze_bpr_geo.py …; python make_bpr.py <s1>` | `BPR_EXPLORATORY.md`, `figures/fig_bpr_pca.png` | yes |
| exploratory figures | `python make_viz.py <greedy> <s1> <extra>` | `figures/fig_viz_*.png`, `viz_manifest.json` | yes |
| J (three graders, model review) | `python analyze_g2.py audit <greedy> <s1> <extra> <train> <tok1> <tok2>`; `python analyze_g2.py review model g2_audit/model_review/part_0_out.csv g2_audit/model_review/part_1_out.csv g2_audit/model_review/part_2_out.csv` | `g2_audit/` | no for `review`; `audit` not re-run here |
| K (numeric comparison audit) | `python audit_numcmp.py <greedy> <s1> <extra> <train> <tok1> <tok2>` | `g2_audit/numcmp_audit.json`, `NUMCMP_AUDIT.md` | no |
| L (strict comparison) | `python analyze_strict.py <greedy> <s1> <extra> <train> <tok1> <tok2>` | `g2_audit/strict_sensitivity.json`, `strict_questions.csv` | no |
| N (amendment 12, behaviour types one by one) | `python analyze_viz3.py <greedy> <s1> <extra>; python render_viz3.py` | `figures/viz3_manifest.json`, `fig_viz3_*.png` | yes |
| amendment 13 (single-line answers; not in `FINDINGS.md`) | `python analyze_oneline.py <greedy> <s1> <extra> <train>` | `oneline_check/results_oneline.json` | yes |
| amendment 14 (grader version 2 labels; not in `FINDINGS.md`) | `python analyze_g2re.py <greedy> <s1> <extra> <train>` | `g2_reanalysis/results_g2re.json`, `scores_g2_dedup.npz` | yes |
| figures of the post | `python make_blog_figs.py <greedy> <s1> <extra>` | `blog_figures/{en,ko}/*.png`, `blog_figs_manifest.json` | yes |
| M (grader version 3, development check) | `python make_g2_failure.py`; `python dev_g3.py` | `g3_validation/G2_FAILURE_ANALYSIS.md`; printed table | no |
| all tables of `FINDINGS.md` and the `fig_rq*`, `fig_e*`, `fig_x2x2`, `fig_summary` figures | `python make_findings.py <greedy> <s1> <extra> <train> <tok2>` | `FINDINGS.md`, `figures/` | no (reads the result JSON files) |
| GPU data generation | `python launch.py …` / `bash remote.sh` running `run.py` and `extra.py` (modes in `runs.json`) | `results/<run>/out/*.jsonl`, `*.npz` | GPU |

## 7. CPU vs GPU, cost, and what is not in this repository

- **Not included: the internal-representation arrays** (`results/<run>/out/*_NNN.npz` and probe-score caches, about 5.6 GB, float16). They exceed what a code repository should carry. Everything marked "needs representations" above **cannot be recomputed from this repository alone**; for those analyses this repository provides the code, the answers the representations were extracted from, the result JSON files and the figures.
- To regenerate them: run the GPU job (`run.py`, `extra.py`) with the model revision and upstream commit above. All runs together cost **$5.74** of rented GPU time (single RTX 5090 class card; per-run cost and duration in `runs.json` and `FINDINGS.md` Part F1). Sampling is seeded, but bit-identical regeneration across hardware and library versions is not guaranteed and was not tested.
- **CPU only, from this repository**: everything marked "no" above, `check_headline_numbers.py`, and `make_findings.py`. The probe analyses themselves ran on a laptop CPU once the arrays were present.
- No paid API is needed for anything.

## 8. What was re-run on this snapshot (CPU smoke test)

Run on a copy of this snapshot without the representation arrays:

| Command | Result |
|---|---|
| `python check_headline_numbers.py` | all 12 values and both selection tables read; values as in section 5 |
| `python analyze_strict.py …` | completes; `strict_sensitivity.json` and `strict_questions.csv` content identical to the stored files (on Windows the regenerated files differ only in CRLF line endings) |
| `python audit_numcmp.py …` | completes; `numcmp_audit.json` and `NUMCMP_AUDIT.md` content identical (line endings aside) |
| `python analyze_g2.py review model …` | completes; `results_review_model.json` content identical (line endings aside) |
| `python make_g2_failure.py` | completes; `G2_FAILURE_ANALYSIS.md` content identical (line endings aside) |
| `python dev_g3.py` | prints the development table of section 9 |
| `python analyze_s2.py …` | started without error but stopped at a 5-minute limit; **not verified** on this snapshot |

## 9. Status of alternative grader version 3 (not validated)

- Alternative grader **version 2** was checked against a preregistered criterion (amendment 7): extraction agreement ≥ 90% on both review sets. It reached 88.95% on single-generation answers and 91.4% (weighted) on repeated-generation answers. **The criterion was not met; that record stands.** The reference there was a single model reviewer, not a human.
- **Version 3** (`grade_g3.py`; extraction without access to the gold answer / equivalence check / undetermined answers) was written afterwards. Its figures below are from the **development data** — the same answers its rules were written on. **They are not an independent validation.**

| Development set (agreement of the extracted final answer with the model reviewer) | version 2 | version 3 |
|---|---|---|
| single-generation answers (181) | 89.0% | 93.4% |
| repeated-generation answers (240), weighted as in amendment 7 | 91.4% | 91.1% |
| repeated-generation answers (240), unweighted mean | 90.4% | 92.1% |

- No overall improvement of version 3 over version 2 is claimed.
- An independent validation with a blind human review is designed and frozen (`g3_validation/PROTOCOL.md`), **but the human review has not been done.**
- **No probe experiment was recomputed with version 3.** Nothing in this repository shows that the findings hold under a validated grader.
- The validation sample, the reference labels and the frozen grader outputs are **withheld from this repository until the review is complete**, to protect the independence of the review. `make_g3_validation*.py` and `score_g3_validation.py` are the code that draws and scores the sample; the files they read and write under `g3_validation/` are therefore absent here.

## 10. Completed and not completed

Completed: Parts A–L of `FINDINGS.md` (preregistered analyses, amendments 2–9), including the negative outcomes recorded there (e.g. the grader-version-2 criterion not met; analyses dropped or held, Part F3).

Not completed (`runs.json`, `not_done`): human review of any grading (amendment 7 sets and the version-3 validation sample); re-analysis of the core results with the strict numeric comparison or with grader version 3 (the re-analysis with grader version 2 was not run as preregistered because its criterion was not met; it was later run as a separate post-hoc exploratory analysis, amendment 14, and the record of the unmet criterion is unchanged); an analysis restricted to complete answers; separating "more precise token position" from "position chosen with knowledge of the answer".

## 11. Limitations

- One model, one dataset (Math), one seed per sample set.
- Every grader used for the reported probe results is a rule; none has been validated against human judgement. The original grader and alternative grader version 1 disagree on 15.6% of the repeated-generation answers.
- 41.5% of the repeated-generation answers were cut at the 100-token limit; graders treat cut answers differently (`FINDINGS.md` Parts J–L).
- Exploratory analyses (Parts D, G, H, I6 and `BPR_EXPLORATORY.md`) were defined after results had been seen and are labelled as such.
- Model review of labels was done by an LLM (stated where used); it is not ground truth.
- The representation arrays are not distributed (section 7).
- Preregistration, evidence map and protocol documents are in Korean.

## 12. Anonymization note

This snapshot was produced from the working repository by copying files; no result file was edited. The author's given name, where it appeared in Korean documents, was replaced by the word "저자" ("the author"); a session URL and the git author metadata were not copied. Nothing else was changed.
