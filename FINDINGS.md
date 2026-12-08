# ORGAD-AUDIT findings

Audit of the Math probe in Orgad et al., "LLMs Know More Than They Show" (ICLR 2025). Tables only; definitions and decision rules are in `prereg.md`. Figures are in `figures/`.

The parts are kept apart by when the analysis was fixed:

- **Part A**: preregistered analyses (prereg v1 and amendment 1, fixed before any data).
- **Part B**: amendment 2 (E0–E6), written while S1 was running; each block says whether it was fixed before its data or is exploratory.
- **Part C**: amendment 3 (2×2 cross-decoding), written before any S1 result was opened.
- **Part D**: exploratory analyses defined after results had been seen (amendment 4, Y1 and Y2; RQ4 extras).
- **Part E**: validation on independent data with the statistic fixed beforehand (amendment 4, Y3; run under amendment 6).
- **Part G**: amendment 5 (S2 over a fixed order, unified representations, answer selection); exploratory except E2-B.
- **Part J**: amendment 7 (post-hoc, exploratory): three grading rules side by side (G0 original, G1 the corrected grading used so far, G2 whole-answer final-answer extraction), blind model review, the 713 first-line cases, token limit under each grading. The G2 re-analysis of the core results was not run.
- **Part K**: amendment 8 (post-hoc): audit of the number parsing and rounding rule shared by G1 and G2, coverage of every grader, and how results that rest on the corrected grading (G1) are to be read: as results reproduced under one measurement rule.
- **Part L**: amendment 9 (post-hoc, descriptive): strict numeric comparison as a sensitivity analysis (per-question counts, behaviour types), and three rates for every grader (correct / all answers, accuracy among determined, coverage).
- **Part M**: amendment 10 (follow-up study, post-hoc): why alternative grader version 2 missed the criterion, alternative grader version 3 (extraction / equivalence / undetermined), its frozen independent validation sample and criterion. Human review not done; version 3 is not validated.
- **Part I**: amendment 6 (probes trained on the independent train split, selection inside train, 2×2, answer selection), label audit material, checks on the exploratory pictures, token-limit sensitivity.
- **Part H**: pointer to the exploratory prototype / RSA / geometry report.
- **Part F**: runs, failed runs, excluded data, what was not done, how to reproduce.

# Part A. Preregistered analyses

## 1. Setup

| item | value |
|---|---|
| model | mistralai/Mistral-7B-Instruct-v0.2, revision f34bdf28eac2f42ef39caa783a0790ca99ba9bc8, bfloat16 |
| prompt | question + " Answer shortly." in the [INST] template |
| greedy | max_new_tokens 200 |
| sampling | K = 30 per question, temperature 1.0, top_k 50, top_p 1.0, max_new_tokens 100; S1 seed 0, S2 seed 5 |
| feature | MLP output (4096) at the last token of the exact answer; layers selected on greedy validation folds |
| exact answer, main path | the original extraction prompt applied to every answer without the gold answer (gold-blind) |
| exact answer, original path | gold-answer match for correct answers, extraction prompt for the others |
| grading | original: substring rule of the original code; corrected: numeric comparison of the parsed answer (may be undetermined) |
| cross-fitting | question-level 5-fold, StratifiedKFold(shuffle, random_state 0) on greedy original correctness |
| hardware | Vast.ai RTX 5090, one GPU per run; analysis on a CPU laptop |
| software | python 3.12.3, torch 2.14.0+cu130, transformers 5.22.2, numpy 2.2.6 |
| data | AnswerableMath_test.csv, 650 questions (test split of the original repository); AnswerableMath.csv, 1,950 rows (train split; amendment 6) |
| unified representations (amendment 5) | last generated token, last token of the first line, mean over the first line; every answer; layers 14 and 30 for S1, layers 12-16 and 30 for greedy test and train answers |
| train-to-test probes (amendment 6) | fitted on the train split only; layer and C chosen by 5-fold AUROC inside train (strict) or on the train-internal validation split (original protocol); two training sets: all rows, and without the 4 rows whose question also occurs in test |

## 2. Data

| quantity | greedy | S1 (K = 30, T = 1) |
|---|---|---|
| answers | 650 | 19500 |
| accuracy (original substring rule) | 0.543 | 0.440 |
| mean answer length (tokens) | 92.7 | 70.7 |
| answers cut at max_new_tokens | 80 | 41.5% |
| valid exact answer, same extractor for all (main) | 503 / 650 | 54.7% |
| valid exact answer, original path | 583 / 650 | 62.2% |
| extractor output NO ANSWER (main) | 7 | 0.4% |
| valid extraction among correct / wrong answers (main) | — | 65.9% / 45.8% |
| token log-prob at generation vs re-forward: mean abs. diff / corr | — | 0.0093 / 0.9983 |

| d = per-question S1 accuracy | value |
|---|---|
| mean | 0.440 |
| q10 / q25 / median / q75 / q90 | 0.000 / 0.033 / 0.283 / 0.933 / 1.000 |
| share with d = 0 | 21.7% |
| share with d = 1 | 18.2% |
| questions with both correct and wrong answers | 391 |
| AUC of d for greedy correctness (all 650) | 0.923 |

## 3. RQ1 replication

Preregistered protocol: 80/20 split inside the test split (520 training questions), seeds 0, 5, 26, 42, 63, layer with the highest mean validation AUC.

| row | layer | AUC mean ± std (5 seeds) | paper | ours − paper | within ±0.05 |
|---|---|---|---|---|---|
| End of question probe (main extraction filter) | 26 | 0.756 ± 0.039 | 0.72 | +0.036 | yes |
| Exact answer probe (main extraction) | 14 | 0.782 ± 0.036 | 0.92 | -0.138 | no |
| End of question probe (original-path filter) | 26 | 0.729 ± 0.032 | 0.72 | +0.009 | yes |
| Exact answer probe (original path) | 30 | 0.974 ± 0.007 | 0.92 | +0.054 | no |
| Logits-min-exact (main extraction) | — | 0.534 ± 0.033 | 0.71 | -0.176 | no |
| Probas-min-exact (main extraction) | — | 0.563 ± 0.049 | — | — | — |
| Mean log-prob, exact (main extraction) | — | 0.560 ± 0.049 | — | — | — |
| Logits-min-exact (original path) | — | 0.699 ± 0.020 | 0.71 | -0.011 | yes |
| Probas-min-exact (original path) | — | 0.763 ± 0.019 | — | — | — |
| Mean log-prob, exact (original path) | — | 0.711 ± 0.022 | — | — | — |

Mean validation AUC by layer (preregistered protocol):

| layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| EoQ | 0.57 | 0.57 | 0.61 | 0.63 | 0.66 | 0.66 | 0.65 | 0.63 | 0.66 | 0.65 | 0.67 | 0.70 | 0.73 | 0.73 | 0.72 | 0.73 | 0.73 | 0.74 | 0.73 | 0.72 | 0.73 | 0.73 | 0.71 | 0.71 | 0.72 | 0.73 | 0.76 | 0.73 | 0.76 | 0.71 | 0.74 | 0.71 |
| exact (main) | 0.59 | 0.62 | 0.65 | 0.62 | 0.64 | 0.68 | 0.69 | 0.72 | 0.74 | 0.72 | 0.72 | 0.75 | 0.74 | 0.76 | 0.78 | 0.76 | 0.75 | 0.76 | 0.75 | 0.76 | 0.73 | 0.72 | 0.70 | 0.70 | 0.69 | 0.66 | 0.71 | 0.73 | 0.66 | 0.69 | 0.68 | 0.67 |
| exact (original) | 0.93 | 0.92 | 0.95 | 0.94 | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 | 0.96 | 0.96 | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | 0.97 | 0.96 | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 | 0.95 |

## 4. RQ4 within-question discrimination (main analysis)

### Main: same extractor for every answer

| item | value |
|---|---|
| questions with both a correct and a wrong answer (valid extraction) | 282 |
| answers with a valid extracted answer / all answers | 10657 / 19500 |
| d, all questions: mean / q25 / median / q75 | 0.440 / 0.033 / 0.283 / 0.933 |
| d, this subset: mean / q25 / median / q75 | 0.451 / 0.133 / 0.400 / 0.767 |
| greedy accuracy, all / subset | 0.543 / 0.557 |

| method | within-question AUC [95% CI] | pooled AUC over all valid answers | probe − method [95% CI] |
|---|---|---|---|
| Exact-answer MLP probe (cross-fitted on greedy answers) | 0.574 [0.537, 0.611] | 0.731 | — |
| Mean log-probability of answer tokens | 0.553 [0.519, 0.587] | 0.633 | +0.020 [-0.025, +0.069] |
| Minimum probability of answer tokens | 0.547 [0.513, 0.583] | 0.636 | +0.026 [-0.018, +0.073] |
| Minimum raw logit of answer tokens | 0.545 [0.512, 0.579] | 0.584 | +0.028 [-0.019, +0.073] |
| Answer-string features | 0.573 [0.532, 0.615] | 0.651 | +0.001 [-0.051, +0.055] |
| Random | 0.500 | 0.500 | — |

| rule | result |
|---|---|
| probe within-question AUC CI lower bound > 0.5 | separates within a question (CI lower bound > 0.5) |
| probe − best baseline (answer_string) paired CI lower bound > 0 | within-question discrimination explainable by baselines |
| permutation null (labels shuffled within question, 1000) | observed 0.574, null mean 0.500, null 97.5% 0.527, p = 0.0010 |

### Sensitivity: original extraction path (gold match for correct answers)

| item | value |
|---|---|
| questions with both a correct and a wrong answer (valid extraction) | 303 |
| answers with a valid extracted answer / all answers | 12123 / 19500 |
| d, all questions: mean / q25 / median / q75 | 0.440 / 0.033 / 0.283 / 0.933 |
| d, this subset: mean / q25 / median / q75 | 0.427 / 0.100 / 0.333 / 0.733 |
| greedy accuracy, all / subset | 0.543 / 0.535 |

| method | within-question AUC [95% CI] | pooled AUC over all valid answers | probe − method [95% CI] |
|---|---|---|---|
| Exact-answer MLP probe (cross-fitted on greedy answers) | 0.881 [0.853, 0.906] | 0.940 | — |
| Mean log-probability of answer tokens | 0.658 [0.624, 0.691] | 0.764 | +0.223 [+0.183, +0.264] |
| Minimum probability of answer tokens | 0.698 [0.669, 0.730] | 0.799 | +0.183 [+0.145, +0.220] |
| Minimum raw logit of answer tokens | 0.688 [0.655, 0.720] | 0.760 | +0.193 [+0.154, +0.231] |
| Answer-string features | 0.930 [0.908, 0.949] | 0.953 | -0.049 [-0.078, -0.018] |
| Random | 0.500 | 0.500 | — |

| rule | result |
|---|---|
| probe within-question AUC CI lower bound > 0.5 | separates within a question (CI lower bound > 0.5) |
| probe − best baseline (answer_string) paired CI lower bound > 0 | within-question discrimination explainable by baselines |

## 5. RQ3 difficulty

### Main extraction

| quantity | value [95% CI] |
|---|---|
| questions | 503 |
| AUC(d) | 0.933 [0.910, 0.954] |
| AUC(EoQ probe) | 0.711 [0.661, 0.757] |
| AUC(exact probe) | 0.746 [0.700, 0.790] |
| AUC(d + exact probe) | 0.940 [0.917, 0.959] |
| ΔAUC = AUC(d + exact) − AUC(d) | +0.006 [-0.004, +0.017] |
| ΔAUC CI half-width | 0.011 |
| Spearman(d, exact probe score) | 0.424 |
| verdict (prereg rule, ±0.03) | practically small: whole CI inside [-0.03, +0.03] |

| d quintile | n | d range | greedy accuracy | exact probe AUC |
|---|---|---|---|---|
| 1 | 0 | n/a–n/a | n/a | n/a |
| 2 | 199 | 0.000–0.133 | 0.136 | 0.665 |
| 3 | 99 | 0.167–0.633 | 0.475 | 0.723 |
| 4 | 104 | 0.667–0.967 | 0.942 | 0.485 |
| 5 | 101 | 1.000–1.000 | 1.000 | n/a |

### Original extraction path

| quantity | value [95% CI] |
|---|---|
| questions | 583 |
| AUC(d) | 0.920 [0.898, 0.941] |
| AUC(EoQ probe) | 0.688 [0.642, 0.732] |
| AUC(exact probe) | 0.968 [0.953, 0.982] |
| AUC(d + exact probe) | 0.992 [0.987, 0.996] |
| ΔAUC = AUC(d + exact) − AUC(d) | +0.071 [+0.052, +0.093] |
| ΔAUC CI half-width | 0.020 |
| Spearman(d, exact probe score) | 0.549 |
| verdict (prereg rule, ±0.03) | difficulty-plus: probe adds predictive information beyond d (CI lower bound > 0) |

| d quintile | n | d range | greedy accuracy | exact probe AUC |
|---|---|---|---|---|
| 1 | 109 | 0.000–0.000 | 0.101 | 0.964 |
| 2 | 121 | 0.033–0.167 | 0.264 | 0.969 |
| 3 | 119 | 0.200–0.700 | 0.655 | 0.976 |
| 4 | 117 | 0.733–0.967 | 0.983 | 0.983 |
| 5 | 117 | 1.000–1.000 | 1.000 | n/a |

## 6. RQ2(b) type labels by K

RQ2(a) was not run (amendment 1). K = 10 and 20: 200 subsamples without replacement of the 30 S1 answers per question; brackets are the 2.5–97.5 percentiles over subsamples.

### Thresholds as in the original code (proportional to K)

| type | K = 10 share | K = 20 share | K = 30 share | membership differs from K = 30: K = 10 | K = 20 |
|---|---|---|---|---|---|
| A refuses | 0.8% [0.003, 0.012] | 0.8% [0.005, 0.012] | 0.8% | 0.5% | 0.3% |
| B1 always correct | 23.8% [0.225, 0.252] | 19.9% [0.191, 0.209] | 18.2% | 5.6% | 1.7% |
| B2 mostly correct | 14.4% [0.128, 0.158] | 17.9% [0.169, 0.191] | 20.0% | 8.7% | 3.5% |
| C1 same wrong, never correct | 9.1% [0.082, 0.103] | 7.4% [0.068, 0.080] | 6.9% | 3.0% | 1.0% |
| C2 same wrong, sometimes correct | 5.8% [0.048, 0.071] | 6.4% [0.055, 0.071] | 6.6% | 4.1% | 2.0% |
| D two competing | 4.4% [0.032, 0.058] | 3.7% [0.028, 0.045] | 3.2% | 4.8% | 2.2% |
| E1 many answers, never correct | 8.1% [0.069, 0.094] | 3.3% [0.026, 0.040] | 1.8% | 6.4% | 1.5% |
| E2 many answers, sometimes correct | 17.0% [0.152, 0.188] | 7.0% [0.058, 0.080] | 3.1% | 16.1% | 4.8% |
| no type | 34.4% | 39.3% | 41.2% | — | — |
| any type differs from K = 30 | — | — | — | 36.3% [0.338, 0.388] | 15.1% [0.132, 0.174] |

### Thresholds as worded in the paper (5 and 10 absolute)

| type | K = 10 share | K = 20 share | K = 30 share | membership differs from K = 30: K = 10 | K = 20 |
|---|---|---|---|---|---|
| A refuses | 0.1% [0.000, 0.003] | 0.0% [0.000, 0.002] | 0.0% | 0.1% | 0.0% |
| B1 always correct | 23.8% [0.226, 0.252] | 19.9% [0.191, 0.208] | 18.2% | 5.6% | 1.8% |
| B2 mostly correct | 20.9% [0.192, 0.228] | 23.9% [0.226, 0.251] | 25.5% | 8.7% | 3.4% |
| C1 same wrong, never correct | 9.2% [0.083, 0.103] | 7.3% [0.068, 0.080] | 6.9% | 3.0% | 1.0% |
| C2 same wrong, sometimes correct | 5.8% [0.046, 0.071] | 6.3% [0.054, 0.071] | 6.6% | 3.9% | 2.0% |
| D two competing | 0.4% [0.000, 0.008] | 4.2% [0.034, 0.051] | 4.0% | 3.9% | 3.1% |
| E1 many answers, never correct | 0.0% [0.000, 0.000] | 0.4% [0.002, 0.008] | 1.5% | 1.5% | 1.3% |
| E2 many answers, sometimes correct | 0.0% [0.000, 0.000] | 0.6% [0.003, 0.009] | 1.7% | 1.7% | 1.0% |
| no type | 44.7% | 41.6% | 37.1% | — | — |
| any type differs from K = 30 | — | — | — | 22.7% [0.209, 0.246] | 12.2% [0.105, 0.138] |

## 7. RQ5 answer surface

| model (5-fold cross-fitted, greedy correctness) | AUC [95% CI] |
|---|---|
| Answer-string features: has_number, log10(|x|+1), n_digits, is_integer, number_in_question, exact_chars, answer_tokens | 0.658 [0.615, 0.700] |
| Answer-string features, questions with a valid extraction only | 0.672 |
| Question TF-IDF (1–2 grams) only | 0.633 [0.591, 0.675] |

# Part B. Amendment 2 (E0–E6)

Added by amendment 2 while S1 was running. E1 and E3 are exploratory (greedy results had been seen); E0, E2, E4, E5, E6 were fixed before their data. The only verdict added by amendment 2 is ΔAUC(M7 − M5) in E5.

## 8. Analyses added by amendment 2 (E0–E6)

Amendment 2 was committed after the greedy test results were seen and before any S1, S2 or train-split result. Blocks marked *exploratory* use data whose results had already been seen when they were specified.

### E1 Label audit (exploratory)

Original: gold string is a substring of the answer. Corrected: final answer (gold-blind extraction, else last number of the answer) parsed as a number and compared with gold.

| set | answers | orig 1 / corr 1 | orig 1 / corr 0 | orig 0 / corr 1 | orig 0 / corr 0 | undetermined | original accuracy | corrected accuracy | orig-correct judged wrong | orig-wrong judged correct | answers decided by the rounding clause |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Greedy, test | 650 | 241 | 112 | 9 | 288 | 0 | 0.543 | 0.385 | 31.7% | 3.0% | 6 |
| S1 samples | 19500 | 4761 | 2920 | 114 | 8204 | 3501 | 0.440 | 0.305 | 38.0% | 1.4% | 91 |

| set | kind of disagreement (automatic) | answers |
|---|---|---|
| greedy_test | gold appears as a number, final answer differs | 73 |
| greedy_test | gold matched only inside another number or string | 39 |
| greedy_test | equal value in another format | 9 |
| s1 | gold appears as a number, final answer differs | 1222 |
| s1 | gold matched only inside another number or string | 1698 |
| s1 | undetermined | 3501 |
| s1 | equal value in another format | 114 |

Blind re-grading by a Claude subagent (model review, not human verification), greedy test: all disagreements and a random sample of 60 agreements, labels hidden.

| original → corrected | rows | blind grade 0 | blind grade 1 | answer cut off | unclear |
|---|---|---|---|---|---|
| 1 → 1 | 25 | 1 | 24 | 0 | 0 |
| 1 → 0 | 112 | 87 | 5 | 19 | 1 |
| 0 → 1 | 9 | 2 | 7 | 0 | 0 |
| 0 → 0 | 35 | 32 | 1 | 2 | 0 |

### E3-A Labels × extraction (exploratory)

Gold-blind extraction: the same few-shot extractor for every answer. Original extraction: gold string match for answers graded correct, few-shot extractor otherwise. Each condition is trained separately with the same procedure.

| condition | n (inside test) | layer | inside test 80/20, AUC ± std | common 503 questions, AUC ± std | train → test AUC [95% CI] | layer (train → test) |
|---|---|---|---|---|---|---|
| A  original labels / original extraction | 583 | 30 | 0.974 ± 0.007 | 0.975 ± 0.008 | — | — |
| B  corrected labels / original extraction | 583 | 31 | 0.874 ± 0.021 | 0.902 ± 0.026 | — | — |
| C  original labels / gold-blind extraction | 503 | 14 | 0.782 ± 0.036 | 0.782 ± 0.036 | — | — |
| D  corrected labels / gold-blind extraction | 503 | 18 | 0.768 ± 0.015 | 0.768 ± 0.015 | — | — |

| difference on the common 503 questions (5-fold cross-fitted) | ΔAUC [95% CI] | bootstrap p | Holm p |
|---|---|---|---|
| A-B | +0.079 [+0.052, +0.107] | < 0.001 | < 0.001 |
| A-C | +0.220 [+0.177, +0.264] | < 0.001 | < 0.001 |
| A-D | +0.211 [+0.166, +0.255] | < 0.001 | < 0.001 |
| B-D | +0.132 [+0.085, +0.180] | < 0.001 | < 0.001 |
| C-D | -0.009 [-0.063, +0.043] | 0.721 | 0.721 |
| interaction (A-B)-(C-D) | +0.088 [+0.032, +0.145] | 0.003 | 0.006 |

### E3-B Extraction quality (exploratory)

| answers | extraction | valid | valid among correct | valid among wrong | extracted value = gold, among correct |
|---|---|---|---|---|---|
| greedy | gold-blind | 77.4% | 77.3% | 77.4% | 57.5% |
| greedy | original | 89.7% | 100.0% | 77.4% | 99.7% |
| S1 | gold-blind | 54.7% | 65.9% | 45.8% | 47.5% |
| S1 | original | 62.2% | 83.0% | 45.8% | 79.9% |
| greedy | deterministic parser (last number) | 100.0% | 100.0% | 100.0% | 56.4% |

| answers | both valid | same last token | same, correct answers | same, wrong answers | mean token offset (original − gold-blind) | mean absolute offset | original earlier | original later |
|---|---|---|---|---|---|---|---|---|
| greedy | 503 | 53.5% | 14.3% | 100.0% | -5.3 | 9.8 | 41.0% | 5.6% |
| S1 | 10657 | 56.4% | 17.7% | 100.0% | -2.0 | 4.6 | 37.9% | 5.8% |

| probe at the deterministic-parser position (inside test 80/20) | n | layer | AUC ± std |
|---|---|---|---|
| original labels | 650 | 18 | 0.732 ± 0.017 |
| corrected labels | 650 | 18 | 0.748 ± 0.043 |
| same last token as gold-blind / original extraction | — | — | 9.7% / 19.9% |

### E3-C Position-only probe (exploratory)

Features: index of the selected token, answer length, distance to the end, relative position. No hidden state. Greedy answers, original labels, 5-fold.

| position from | n valid | AUC, valid only [95% CI] | AUC, all questions with a failure flag [95% CI] |
|---|---|---|---|
| gold-blind extraction | 503 | 0.467 [0.415, 0.516] | 0.521 [0.477, 0.566] |
| original extraction | 583 | 0.647 [0.601, 0.691] | 0.722 [0.682, 0.759] |
| deterministic parser | 650 | 0.523 [0.479, 0.568] | 0.523 [0.479, 0.569] |

### E2-A Agreement of type labels between a K-subsample and all 30 answers

Types are not mutually exclusive, so each type is a binary label. Mean over 200 subsamples.

| type (code thresholds) | agreement K = 10 | kappa K = 10 | agreement K = 20 | kappa K = 20 |
|---|---|---|---|---|
| A refuses | 99.5% | 0.674 | 99.7% | 0.792 |
| B1 always correct | 94.4% | 0.833 | 98.2% | 0.941 |
| B2 mostly correct | 91.2% | 0.694 | 96.4% | 0.882 |
| C1 same wrong, never correct | 97.1% | 0.803 | 99.0% | 0.925 |
| C2 same wrong, sometimes correct | 96.0% | 0.658 | 98.0% | 0.832 |
| D two competing | 95.1% | 0.338 | 97.8% | 0.675 |
| E1 many answers, never correct | 93.6% | 0.343 | 98.5% | 0.703 |
| E2 many answers, sometimes correct | 83.9% | 0.153 | 95.2% | 0.501 |
| Jaccard of the type sets | 0.697 [0.673, 0.716] | — | 0.876 [0.858, 0.894] | — |
| questions with any type changed | 35.0% | — | 13.9% | — |

| type (paper wording) | agreement K = 10 | kappa K = 10 | agreement K = 20 | kappa K = 20 |
|---|---|---|---|---|
| A refuses | 99.9% | 0.000 | 100.0% | 0.000 |
| B1 always correct | 94.3% | 0.831 | 98.2% | 0.943 |
| B2 mostly correct | 91.1% | 0.751 | 96.6% | 0.909 |
| C1 same wrong, never correct | 97.1% | 0.801 | 99.0% | 0.925 |
| C2 same wrong, sometimes correct | 96.0% | 0.656 | 98.0% | 0.832 |
| D two competing | 96.1% | 0.104 | 96.9% | 0.604 |
| E1 many answers, never correct | 98.5% | 0.000 | 98.7% | 0.300 |
| E2 many answers, sometimes correct | 98.3% | 0.000 | 99.0% | 0.557 |
| Jaccard of the type sets | 0.813 [0.793, 0.832] | — | 0.904 [0.888, 0.918] | — |
| questions with any type changed | 19.3% | — | 10.6% | — |

### E2-B Independent resample (S2, 200 random questions, K = 30, different seed)

| type (code thresholds) | share in S1 | share in S2 | agreement | kappa |
|---|---|---|---|---|
| A refuses | 0.0% | 0.0% | 100.0% | n/a |
| B1 always correct | 21.0% | 19.0% | 96.0% | 0.875 |
| B2 mostly correct | 20.5% | 19.0% | 90.5% | 0.700 |
| C1 same wrong, never correct | 5.5% | 4.0% | 97.5% | 0.724 |
| C2 same wrong, sometimes correct | 8.0% | 7.5% | 95.5% | 0.685 |
| D two competing | 3.0% | 6.0% | 94.0% | 0.306 |
| E1 many answers, never correct | 1.5% | 2.0% | 99.5% | 0.855 |
| E2 many answers, sometimes correct | 2.5% | 1.0% | 98.5% | 0.565 |
| Jaccard of the type sets | — | — | 0.799 | — |
| questions with any type changed | — | — | 21.5% | — |

| type (paper wording) | share in S1 | share in S2 | agreement | kappa |
|---|---|---|---|---|
| A refuses | 0.0% | 0.0% | 100.0% | n/a |
| B1 always correct | 21.0% | 19.0% | 96.0% | 0.875 |
| B2 mostly correct | 24.5% | 25.5% | 92.0% | 0.787 |
| C1 same wrong, never correct | 5.5% | 4.0% | 97.5% | 0.724 |
| C2 same wrong, sometimes correct | 8.0% | 7.5% | 95.5% | 0.685 |
| D two competing | 4.5% | 6.5% | 92.0% | 0.232 |
| E1 many answers, never correct | 1.5% | 2.0% | 99.5% | 0.855 |
| E2 many answers, sometimes correct | 1.0% | 0.5% | 98.5% | -0.007 |
| Jaccard of the type sets | — | — | 0.812 | — |
| questions with any type changed | — | — | 20.0% | — |

| RQ2(a) binary label (correct ≥ K/2), S1 vs S2 | value |
|---|---|
| observed disagreement | 4.0% |
| parametric bootstrap mean | 4.0% |
| parametric bootstrap 97.5th percentile | 6.5% |
| verdict (prereg rule) | explained by binomial noise |
| accuracy S1 / S2 on these questions | 0.466 / 0.460 |
| correlation of per-question accuracy | 0.979 |
| mean absolute difference of per-question accuracy | 0.051 |

### E4-A Difficulty-only baseline

Score of an answer = share of correct answers among the other 29 samples of the same question.

| labels | answers | pooled AUC, leave-one-out [95% CI] | answers of S2 questions | pooled AUC, difficulty from S2 | pooled AUC, leave-one-out, same questions |
|---|---|---|---|---|---|
| original labels | 19500 | 0.953 [0.945, 0.959] | 19500 | 0.953 | 0.953 |
| corrected labels | 15999 | 0.946 [0.937, 0.954] | 15991 | 0.946 | 0.946 |

### E5 Hidden state beyond observable signals (original labels)

10657 S1 answers with a valid gold-blind extraction, 608 questions, accuracy 0.530. 5-fold cross-fitting by question.

| model | input | pooled AUROC [95% CI] | within-question AUROC [95% CI] | AUPRC | Brier | log loss |
|---|---|---|---|---|---|---|
| M1 | position and length | 0.495 [0.456, 0.534] | 0.400 [0.364, 0.436] | 0.523 | 0.250 | 0.694 |
| M2 | leave-one-out difficulty | 0.955 [0.945, 0.962] | 0.000 [0.000, 0.000] | 0.961 | 0.085 | 0.283 |
| M3 | answer-token probability | 0.610 [0.577, 0.642] | 0.544 [0.508, 0.579] | 0.626 | 0.242 | 0.679 |
| M4 | entropy and margin | 0.635 [0.600, 0.667] | 0.552 [0.517, 0.587] | 0.629 | 0.237 | 0.667 |
| M5 | M1-M4 | 0.955 [0.947, 0.963] | 0.484 [0.446, 0.522] | 0.955 | 0.080 | 0.270 |
| M6 | hidden state at the gold-blind position (trained on S1 answers) | 0.744 [0.708, 0.778] | 0.593 [0.555, 0.629] | 0.757 | 0.213 | 0.636 |
| M7 | M1-M4 + M6 score | 0.957 [0.949, 0.964] | 0.508 [0.469, 0.547] | 0.958 | 0.079 | 0.266 |

| difference | pooled ΔAUROC [95% CI] | within-question ΔAUROC [95% CI] |
|---|---|---|
| M7-M5 | +0.001 [+0.000, +0.002] | +0.024 [+0.002, +0.044] |
| M6-M5 | -0.211 [-0.247, -0.179] | +0.109 [+0.059, +0.157] |
| M7-M6 | +0.212 [+0.181, +0.248] | -0.085 [-0.127, -0.044] |
| M6-M3 | +0.134 [+0.089, +0.178] | +0.049 [-0.001, +0.091] |
| M6-M2 | -0.210 [-0.245, -0.178] | +0.593 [+0.555, +0.629] |
| verdict for M7 − M5 (prereg rule, ±0.03) | difficulty-plus: probe adds predictive information beyond d (CI lower bound > 0) | — |

### E5 Hidden state beyond observable signals (corrected labels)

10601 S1 answers with a valid gold-blind extraction, 603 questions, accuracy 0.400. 5-fold cross-fitting by question.

| model | input | pooled AUROC [95% CI] | within-question AUROC [95% CI] | AUPRC | Brier | log loss |
|---|---|---|---|---|---|---|
| M1 | position and length | 0.657 [0.620, 0.694] | 0.575 [0.536, 0.613] | 0.511 | 0.221 | 0.633 |
| M2 | leave-one-out difficulty | 0.957 [0.948, 0.964] | 0.000 [0.000, 0.000] | 0.940 | 0.077 | 0.263 |
| M3 | answer-token probability | 0.629 [0.592, 0.661] | 0.570 [0.529, 0.609] | 0.509 | 0.230 | 0.654 |
| M4 | entropy and margin | 0.655 [0.621, 0.686] | 0.592 [0.554, 0.631] | 0.516 | 0.225 | 0.643 |
| M5 | M1-M4 | 0.958 [0.949, 0.966] | 0.511 [0.469, 0.553] | 0.942 | 0.075 | 0.255 |
| M6 | hidden state at the gold-blind position (trained on S1 answers) | 0.760 [0.724, 0.795] | 0.706 [0.669, 0.743] | 0.687 | 0.198 | 0.603 |
| M7 | M1-M4 + M6 score | 0.959 [0.951, 0.967] | 0.575 [0.533, 0.617] | 0.945 | 0.072 | 0.248 |

| difference | pooled ΔAUROC [95% CI] | within-question ΔAUROC [95% CI] |
|---|---|---|
| M7-M5 | +0.001 [-0.001, +0.004] | +0.064 [+0.036, +0.090] |
| M6-M5 | -0.198 [-0.233, -0.164] | +0.195 [+0.146, +0.243] |
| M7-M6 | +0.200 [+0.165, +0.234] | -0.131 [-0.170, -0.093] |
| M6-M3 | +0.131 [+0.084, +0.181] | +0.137 [+0.083, +0.191] |
| M6-M2 | -0.197 [-0.232, -0.161] | +0.706 [+0.669, +0.743] |
| verdict for M7 − M5 (prereg rule, ±0.03) | practically small: whole CI inside [-0.03, +0.03] | — |

### E6 Selecting one of the 30 sampled answers

| method | accuracy [95% CI] | accuracy, corrected labels | minus majority vote [95% CI] | bootstrap p | Holm p |
|---|---|---|---|---|---|
| Greedy answer | 0.543 [0.506, 0.580] | 0.385 | +0.063 [+0.036, +0.090] | < 0.001 | < 0.001 |
| Random candidate | 0.440 [0.409, 0.471] | 0.271 | -0.041 [-0.056, -0.026] | < 0.001 | < 0.001 |
| Majority vote | 0.480 [0.446, 0.516] | 0.329 | — | — | — |
| Highest answer-token probability | 0.469 [0.432, 0.508] | 0.312 | -0.011 [-0.038, +0.014] | 0.379 | 1.000 |
| Original-path probe (needs gold; reference only) | 0.639 [0.603, 0.677] | 0.408 | +0.159 [+0.129, +0.190] | < 0.001 | < 0.001 |
| Gold-blind probe (trained on greedy answers) | 0.481 [0.444, 0.520] | 0.346 | +0.001 [-0.027, +0.027] | 0.957 | 1.000 |
| Gold-blind probe (trained on S1 answers, M6) | 0.489 [0.453, 0.527] | 0.339 | +0.009 [-0.019, +0.035] | 0.581 | 1.000 |
| Gold-blind probe + probability | 0.483 [0.445, 0.521] | 0.343 | +0.003 [-0.023, +0.028] | 0.889 | 1.000 |
| Oracle (any correct candidate) | 0.783 [0.752, 0.817] | 0.593 | +0.303 [+0.270, +0.334] | — | — |

# Part C. Amendment 3: 2×2 cross-decoding evaluation

Added by amendment 3, written and committed before any S1 result was opened (the Greedy → Greedy cell re-analyses greedy data that had already been seen). Not part of the original preregistration; RQ1 and RQ4 above are unchanged. Stored hidden states only. Same question-level 5-fold for all cells, gold-blind extraction, original grading, default logistic regression without preprocessing. Pooled AUROC is computed inside each test fold and averaged over folds. Intervals: question-level bootstrap (2000, resampled inside folds). Figure: `figures/fig_x2x2.png`.

## C1. Sets

| item | value |
|---|---|
| test Greedy: answers with a valid gold-blind extraction | 503 / 650 (accuracy 0.543) |
| test Sampling: answers with a valid gold-blind extraction | 10657 / 19500 (accuracy 0.530) |
| within-question AUROC: questions used (both a correct and a wrong valid answer) | 282 |
| excluded: all valid answers correct / all wrong / no valid answer | 152 / 174 / 42 |
| between-question target: share of questions with d ≥ 0.5 | 49.0% |
| training set per fold, Greedy: questions / answers | 402.4 / 402.4 |
| training set per fold, Sampling (all valid answers, question weight 1): questions / answers | 486.4 / 8525.6 |
| training set per fold, Sampling, 1 answer per question (matched size): questions / answers | 382.4 / 382.4 |

## C2. Nested selection (main result of amendment 3)

Layer (12, 13, 14, 15, 16, 30) and C (1, 0.1, 0.01) are chosen inside each outer training fold (question-level 3-fold, validation answers of the training decoding).

| trained on | test Greedy: pooled AUROC | test Sampling: pooled AUROC | test Sampling: within-question AUROC | test Sampling: between-question AUROC | test Sampling: pooled AUROC of the leave-one-out question-mean score | Spearman(question-mean score, d) |
|---|---|---|---|---|---|---|
| Greedy | 0.741 [0.698, 0.783] | 0.722 [0.687, 0.754] | 0.562 [0.525, 0.600] | 0.745 [0.706, 0.784] | 0.739 [0.701, 0.773] | 0.470 |
| Sampling (all valid answers, question weight 1) | 0.757 [0.713, 0.797] | 0.747 [0.713, 0.779] | 0.596 [0.559, 0.632] | 0.783 [0.744, 0.819] | 0.756 [0.719, 0.790] | 0.561 |
| Sampling, 1 answer per question (matched size) | 0.756 [0.711, 0.797] | 0.728 [0.693, 0.763] | 0.608 [0.572, 0.642] | 0.761 [0.722, 0.799] | 0.734 [0.694, 0.769] | 0.510 |
| Mean token log-probability (no training) | 0.581 [0.530, 0.631] | 0.634 [0.602, 0.666] | 0.553 [0.516, 0.590] | 0.600 [0.551, 0.645] | 0.629 [0.583, 0.670] | 0.176 |
| Minimum token probability | 0.587 [0.537, 0.636] | 0.638 [0.607, 0.668] | 0.547 [0.512, 0.583] | 0.623 [0.577, 0.669] | 0.655 [0.611, 0.697] | 0.214 |
| Minimum token logit | 0.542 [0.490, 0.595] | 0.587 [0.553, 0.621] | 0.545 [0.513, 0.581] | 0.575 [0.527, 0.621] | 0.597 [0.553, 0.641] | 0.149 |
| Answer-string model, trained as Greedy | 0.669 [0.619, 0.717] | 0.650 [0.608, 0.690] | 0.573 [0.531, 0.614] | 0.650 [0.605, 0.694] | 0.654 [0.610, 0.695] | 0.267 |
| Answer-string model, trained as Sampling | 0.640 [0.589, 0.690] | 0.640 [0.597, 0.679] | 0.455 [0.414, 0.494] | 0.684 [0.640, 0.724] | 0.656 [0.613, 0.697] | 0.380 |
| Answer-string model, trained as matched size | 0.672 [0.623, 0.719] | 0.653 [0.610, 0.693] | 0.539 [0.498, 0.579] | 0.677 [0.632, 0.720] | 0.658 [0.614, 0.699] | 0.343 |

| trained on | selected (layer, C) in folds 1–5 |
|---|---|
| Greedy | (14, 1), (14, 1), (14, 1), (14, 1), (16, 1) |
| Sampling (all valid answers, question weight 1) | (14, 1), (14, 1), (14, 1), (14, 1), (16, 1) |
| Sampling, 1 answer per question (matched size) | (14, 1), (16, 1), (14, 1), (15, 1), (14, 1) |

Matched-size control over 10 draws of the sampled answer (the table above uses draw 0):

| metric | mean | min | max |
|---|---|---|---|
| ts_pooled | 0.726 | 0.713 | 0.752 |
| ts_loo | 0.737 | 0.727 | 0.764 |
| ts_between | 0.763 | 0.748 | 0.784 |
| ts_spearman | 0.512 | 0.483 | 0.561 |
| tg_pooled | 0.751 | 0.727 | 0.779 |
| ts_within | 0.583 | 0.571 | 0.608 |

### Paired differences on the same test set (nested)

Holm adjustment over these 11 comparisons. S→S etc.: trained on → tested on; S1x = matched-size control. "Not distinguished" is not a statement of equality.

| comparison | difference [95% CI] | bootstrap p | Holm p (11) | reading (rule fixed in amendment 3) |
|---|---|---|---|---|
| ts_pooled: S->S - G->S | +0.025 [+0.001, +0.048] | 0.045 | 0.450 | not distinguished (insufficient) |
| ts_pooled: S1x->S - G->S | +0.006 [-0.021, +0.035] | 0.638 | 1.000 | not distinguished (insufficient) |
| ts_pooled: S->S - S1x->S | +0.019 [-0.001, +0.039] | 0.077 | 0.616 | not distinguished (insufficient) |
| ts_within: S->S - G->S | +0.033 [+0.000, +0.065] | 0.049 | 0.450 | not distinguished (insufficient) |
| ts_within: S1x->S - G->S | +0.045 [+0.010, +0.082] | 0.011 | 0.121 | not distinguished (insufficient) |
| ts_within: S->S - S1x->S | -0.012 [-0.044, +0.020] | 0.449 | 1.000 | not distinguished (insufficient) |
| tg_pooled: S->G - G->G | +0.016 [-0.016, +0.047] | 0.321 | 1.000 | not distinguished (insufficient) |
| tg_pooled: S1x->G - G->G | +0.015 [-0.019, +0.052] | 0.372 | 1.000 | not distinguished (insufficient) |
| tg_pooled: S->G - S1x->G | +0.001 [-0.029, +0.030] | 0.956 | 1.000 | not distinguished (insufficient) |
| ts_within: G->S probe - best baseline (G|string) | -0.011 [-0.063, +0.043] | 0.652 | 1.000 | not distinguished (insufficient) |
| ts_within: S->S probe - best baseline (base|mean_logprob) | +0.042 [-0.007, +0.091] | 0.097 | 0.679 | not distinguished (insufficient) |

### Permutation test (labels shuffled inside questions, 1000)

| probe | observed within-question AUROC | null mean | null 97.5% | p | rule: CI lower bound > 0.5 and p < 0.05 |
|---|---|---|---|---|---|
| G|nested | 0.562 | 0.500 | 0.525 | < 0.001 | separates within a question |
| G|L14 | 0.571 | 0.500 | 0.526 | < 0.001 | separates within a question |
| S|nested | 0.596 | 0.499 | 0.525 | < 0.001 | separates within a question |
| S|L14 | 0.600 | 0.500 | 0.526 | < 0.001 | separates within a question |
| S1x#0|nested | 0.608 | 0.499 | 0.525 | < 0.001 | separates within a question |
| S1x#0|L14 | 0.591 | 0.500 | 0.524 | < 0.001 | separates within a question |

## C3. Fixed layers (C = 1)

Layer 14 was selected earlier using all test questions (RQ1), so its row is not an independent evaluation.

### Layer 12

| trained on | test Greedy pooled | test Sampling pooled | within-question | between-question | question-mean score only |
|---|---|---|---|---|---|
| Greedy | 0.716 [0.669, 0.758] | 0.698 [0.661, 0.733] | 0.570 [0.535, 0.606] | 0.726 [0.685, 0.768] | 0.710 [0.668, 0.748] |
| Sampling (all valid answers, question weight 1) | 0.740 [0.693, 0.781] | 0.724 [0.688, 0.757] | 0.592 [0.555, 0.628] | 0.761 [0.722, 0.801] | 0.731 [0.692, 0.766] |
| Sampling, 1 answer per question (matched size) | 0.712 [0.666, 0.756] | 0.697 [0.659, 0.733] | 0.575 [0.539, 0.613] | 0.746 [0.705, 0.786] | 0.706 [0.665, 0.746] |

| comparison | difference [95% CI] | bootstrap p |
|---|---|---|
| ts_pooled: S->S - G->S | +0.026 [+0.001, +0.051] | 0.045 |
| ts_pooled: S1x->S - G->S | -0.001 [-0.025, +0.023] | 0.901 |
| ts_pooled: S->S - S1x->S | +0.027 [+0.010, +0.045] | 0.003 |
| ts_within: S->S - G->S | +0.022 [-0.013, +0.056] | 0.233 |
| ts_within: S1x->S - G->S | +0.005 [-0.032, +0.042] | 0.794 |
| ts_within: S->S - S1x->S | +0.017 [-0.011, +0.045] | 0.240 |
| tg_pooled: S->G - G->G | +0.024 [-0.010, +0.056] | 0.177 |
| tg_pooled: S1x->G - G->G | -0.003 [-0.034, +0.030] | 0.822 |
| tg_pooled: S->G - S1x->G | +0.027 [+0.003, +0.051] | 0.024 |
| ts_within: G->S probe - best baseline (G|string) | -0.003 [-0.050, +0.046] | 0.878 |
| ts_within: S->S probe - best baseline (base|mean_logprob) | +0.039 [-0.010, +0.090] | 0.134 |

### Layer 13

| trained on | test Greedy pooled | test Sampling pooled | within-question | between-question | question-mean score only |
|---|---|---|---|---|---|
| Greedy | 0.728 [0.682, 0.770] | 0.703 [0.666, 0.737] | 0.555 [0.519, 0.590] | 0.740 [0.700, 0.780] | 0.720 [0.679, 0.757] |
| Sampling (all valid answers, question weight 1) | 0.754 [0.709, 0.794] | 0.730 [0.694, 0.764] | 0.576 [0.540, 0.612] | 0.772 [0.733, 0.810] | 0.737 [0.698, 0.773] |
| Sampling, 1 answer per question (matched size) | 0.742 [0.696, 0.786] | 0.709 [0.673, 0.744] | 0.570 [0.533, 0.608] | 0.755 [0.718, 0.794] | 0.720 [0.679, 0.758] |

| comparison | difference [95% CI] | bootstrap p |
|---|---|---|
| ts_pooled: S->S - G->S | +0.027 [+0.004, +0.050] | 0.023 |
| ts_pooled: S1x->S - G->S | +0.006 [-0.016, +0.030] | 0.598 |
| ts_pooled: S->S - S1x->S | +0.021 [+0.004, +0.037] | 0.016 |
| ts_within: S->S - G->S | +0.020 [-0.008, +0.050] | 0.169 |
| ts_within: S1x->S - G->S | +0.015 [-0.017, +0.047] | 0.352 |
| ts_within: S->S - S1x->S | +0.006 [-0.020, +0.030] | 0.660 |
| tg_pooled: S->G - G->G | +0.026 [-0.005, +0.057] | 0.107 |
| tg_pooled: S1x->G - G->G | +0.014 [-0.016, +0.044] | 0.381 |
| tg_pooled: S->G - S1x->G | +0.012 [-0.011, +0.035] | 0.306 |
| ts_within: G->S probe - best baseline (G|string) | -0.018 [-0.064, +0.030] | 0.452 |
| ts_within: S->S probe - best baseline (base|mean_logprob) | +0.022 [-0.026, +0.074] | 0.374 |

### Layer 14 (selected on all test questions)

| trained on | test Greedy pooled | test Sampling pooled | within-question | between-question | question-mean score only |
|---|---|---|---|---|---|
| Greedy | 0.755 [0.710, 0.796] | 0.735 [0.700, 0.766] | 0.571 [0.535, 0.609] | 0.756 [0.717, 0.793] | 0.752 [0.714, 0.785] |
| Sampling (all valid answers, question weight 1) | 0.768 [0.724, 0.808] | 0.754 [0.718, 0.785] | 0.600 [0.561, 0.636] | 0.790 [0.752, 0.824] | 0.760 [0.722, 0.793] |
| Sampling, 1 answer per question (matched size) | 0.768 [0.724, 0.808] | 0.734 [0.699, 0.767] | 0.591 [0.555, 0.627] | 0.775 [0.738, 0.812] | 0.744 [0.704, 0.779] |

| comparison | difference [95% CI] | bootstrap p |
|---|---|---|
| ts_pooled: S->S - G->S | +0.019 [-0.006, +0.042] | 0.116 |
| ts_pooled: S1x->S - G->S | -0.001 [-0.024, +0.021] | 0.939 |
| ts_pooled: S->S - S1x->S | +0.020 [+0.002, +0.036] | 0.020 |
| ts_within: S->S - G->S | +0.029 [-0.006, +0.061] | 0.103 |
| ts_within: S1x->S - G->S | +0.020 [-0.011, +0.051] | 0.215 |
| ts_within: S->S - S1x->S | +0.009 [-0.017, +0.036] | 0.508 |
| tg_pooled: S->G - G->G | +0.014 [-0.018, +0.045] | 0.399 |
| tg_pooled: S1x->G - G->G | +0.013 [-0.018, +0.045] | 0.459 |
| tg_pooled: S->G - S1x->G | +0.001 [-0.024, +0.023] | 0.948 |
| ts_within: G->S probe - best baseline (G|string) | -0.002 [-0.054, +0.049] | 0.940 |
| ts_within: S->S probe - best baseline (base|mean_logprob) | +0.047 [-0.004, +0.097] | 0.068 |

### Layer 15

| trained on | test Greedy pooled | test Sampling pooled | within-question | between-question | question-mean score only |
|---|---|---|---|---|---|
| Greedy | 0.739 [0.694, 0.781] | 0.735 [0.701, 0.767] | 0.562 [0.525, 0.601] | 0.764 [0.725, 0.801] | 0.752 [0.714, 0.786] |
| Sampling (all valid answers, question weight 1) | 0.760 [0.717, 0.801] | 0.746 [0.711, 0.779] | 0.593 [0.558, 0.629] | 0.779 [0.742, 0.817] | 0.753 [0.715, 0.787] |
| Sampling, 1 answer per question (matched size) | 0.755 [0.711, 0.797] | 0.731 [0.698, 0.764] | 0.589 [0.553, 0.626] | 0.762 [0.723, 0.800] | 0.741 [0.704, 0.776] |

| comparison | difference [95% CI] | bootstrap p |
|---|---|---|
| ts_pooled: S->S - G->S | +0.011 [-0.012, +0.035] | 0.360 |
| ts_pooled: S1x->S - G->S | -0.004 [-0.027, +0.019] | 0.746 |
| ts_pooled: S->S - S1x->S | +0.015 [-0.003, +0.033] | 0.115 |
| ts_within: S->S - G->S | +0.031 [-0.006, +0.068] | 0.114 |
| ts_within: S1x->S - G->S | +0.027 [-0.007, +0.060] | 0.112 |
| ts_within: S->S - S1x->S | +0.004 [-0.025, +0.035] | 0.849 |
| tg_pooled: S->G - G->G | +0.021 [-0.010, +0.056] | 0.180 |
| tg_pooled: S1x->G - G->G | +0.016 [-0.017, +0.050] | 0.331 |
| tg_pooled: S->G - S1x->G | +0.005 [-0.019, +0.029] | 0.645 |
| ts_within: G->S probe - best baseline (G|string) | -0.011 [-0.058, +0.038] | 0.642 |
| ts_within: S->S probe - best baseline (base|mean_logprob) | +0.040 [-0.008, +0.089] | 0.106 |

### Layer 16

| trained on | test Greedy pooled | test Sampling pooled | within-question | between-question | question-mean score only |
|---|---|---|---|---|---|
| Greedy | 0.729 [0.684, 0.772] | 0.715 [0.677, 0.748] | 0.575 [0.540, 0.611] | 0.746 [0.704, 0.785] | 0.726 [0.685, 0.762] |
| Sampling (all valid answers, question weight 1) | 0.755 [0.710, 0.795] | 0.746 [0.710, 0.779] | 0.609 [0.573, 0.643] | 0.778 [0.740, 0.815] | 0.752 [0.712, 0.786] |
| Sampling, 1 answer per question (matched size) | 0.740 [0.695, 0.784] | 0.722 [0.684, 0.756] | 0.599 [0.564, 0.631] | 0.760 [0.721, 0.799] | 0.732 [0.691, 0.769] |

| comparison | difference [95% CI] | bootstrap p |
|---|---|---|
| ts_pooled: S->S - G->S | +0.031 [+0.006, +0.057] | 0.015 |
| ts_pooled: S1x->S - G->S | +0.007 [-0.018, +0.032] | 0.569 |
| ts_pooled: S->S - S1x->S | +0.024 [+0.005, +0.042] | 0.007 |
| ts_within: S->S - G->S | +0.034 [-0.001, +0.067] | 0.060 |
| ts_within: S1x->S - G->S | +0.024 [-0.011, +0.056] | 0.176 |
| ts_within: S->S - S1x->S | +0.010 [-0.017, +0.037] | 0.455 |
| tg_pooled: S->G - G->G | +0.026 [-0.006, +0.058] | 0.117 |
| tg_pooled: S1x->G - G->G | +0.011 [-0.022, +0.043] | 0.514 |
| tg_pooled: S->G - S1x->G | +0.015 [-0.012, +0.040] | 0.255 |
| ts_within: G->S probe - best baseline (G|string) | +0.002 [-0.049, +0.052] | 0.952 |
| ts_within: S->S probe - best baseline (base|mean_logprob) | +0.055 [+0.011, +0.100] | 0.014 |

### Layer 30

| trained on | test Greedy pooled | test Sampling pooled | within-question | between-question | question-mean score only |
|---|---|---|---|---|---|
| Greedy | 0.643 [0.589, 0.693] | 0.628 [0.587, 0.663] | 0.534 [0.497, 0.570] | 0.659 [0.614, 0.702] | 0.646 [0.599, 0.688] |
| Sampling (all valid answers, question weight 1) | 0.692 [0.644, 0.738] | 0.682 [0.644, 0.718] | 0.552 [0.516, 0.586] | 0.731 [0.690, 0.772] | 0.693 [0.650, 0.733] |
| Sampling, 1 answer per question (matched size) | 0.642 [0.593, 0.689] | 0.633 [0.592, 0.670] | 0.570 [0.534, 0.605] | 0.668 [0.624, 0.711] | 0.645 [0.598, 0.687] |

| comparison | difference [95% CI] | bootstrap p |
|---|---|---|
| ts_pooled: S->S - G->S | +0.054 [+0.020, +0.089] | 0.002 |
| ts_pooled: S1x->S - G->S | +0.005 [-0.029, +0.041] | 0.799 |
| ts_pooled: S->S - S1x->S | +0.049 [+0.019, +0.077] | < 0.001 |
| ts_within: S->S - G->S | +0.017 [-0.025, +0.057] | 0.434 |
| ts_within: S1x->S - G->S | +0.036 [-0.006, +0.075] | 0.095 |
| ts_within: S->S - S1x->S | -0.019 [-0.050, +0.014] | 0.239 |
| tg_pooled: S->G - G->G | +0.049 [+0.002, +0.099] | 0.044 |
| tg_pooled: S1x->G - G->G | -0.002 [-0.047, +0.046] | 0.913 |
| tg_pooled: S->G - S1x->G | +0.051 [+0.011, +0.090] | 0.017 |
| ts_within: G->S probe - best baseline (G|string) | -0.038 [-0.089, +0.010] | 0.119 |
| ts_within: S->S probe - best baseline (base|mean_logprob) | -0.002 [-0.052, +0.046] | 0.949 |

Pooled AUROC with all folds merged (the convention of RQ4 and E5), fixed layers:

| probe | test Sampling | test Greedy |
|---|---|---|
| G|L12 | 0.694 | 0.713 |
| G|L13 | 0.700 | 0.721 |
| G|L14 | 0.731 | 0.746 |
| G|L15 | 0.731 | 0.731 |
| G|L16 | 0.713 | 0.722 |
| G|L30 | 0.628 | 0.638 |
| S|L12 | 0.725 | 0.738 |
| S|L13 | 0.730 | 0.749 |
| S|L14 | 0.752 | 0.764 |
| S|L15 | 0.745 | 0.757 |
| S|L16 | 0.744 | 0.755 |
| S|L30 | 0.682 | 0.690 |
| S1x#0|L12 | 0.698 | 0.710 |
| S1x#0|L13 | 0.711 | 0.741 |
| S1x#0|L14 | 0.731 | 0.760 |
| S1x#0|L15 | 0.730 | 0.753 |
| S1x#0|L16 | 0.721 | 0.737 |
| S1x#0|L30 | 0.631 | 0.638 |

## C4. E5 model M6 run on its own

Probe trained on S1 answers (layer 14, unweighted, C = 1), question-level 5-fold, folds merged.

| quantity | value |
|---|---|
| answers | 10657 |
| pooled AUROC [95% CI] | 0.744 [0.707, 0.777] |
| within-question AUROC [95% CI] | 0.593 [0.557, 0.628] |
| questions in the within-question mean | 282 |

## C5. Secondary analyses of amendment 3 (fixed layer, C = 1, no Holm adjustment)

### Corrected grading for training and testing, gold-blind extraction, layer 14

Test Greedy 503 answers, test Sampling 10601 answers; within-question: 262 questions used, excluded 78 all correct / 263 all wrong / 47 no valid answer.

| trained on | test Greedy: pooled AUROC | test Sampling: pooled AUROC | test Sampling: within-question AUROC | test Sampling: between-question AUROC | test Sampling: pooled AUROC of the leave-one-out question-mean score | Spearman(question-mean score, d) |
|---|---|---|---|---|---|---|
| Greedy | 0.725 [0.678, 0.769] | 0.732 [0.693, 0.768] | 0.674 [0.634, 0.714] | 0.772 [0.727, 0.814] | 0.733 [0.690, 0.771] | 0.436 |
| Sampling (all valid answers, question weight 1) | 0.739 [0.694, 0.782] | 0.762 [0.726, 0.796] | 0.698 [0.659, 0.737] | 0.814 [0.774, 0.850] | 0.757 [0.716, 0.792] | 0.526 |
| Sampling, 1 answer per question (matched size) | 0.687 [0.639, 0.733] | 0.716 [0.679, 0.752] | 0.670 [0.629, 0.707] | 0.773 [0.731, 0.812] | 0.715 [0.673, 0.753] | 0.460 |
| Mean token log-probability (no training) | 0.632 [0.581, 0.682] | 0.659 [0.628, 0.692] | 0.576 [0.536, 0.615] | 0.657 [0.612, 0.701] | 0.653 [0.608, 0.697] | 0.202 |
| Minimum token probability | 0.636 [0.588, 0.686] | 0.662 [0.631, 0.692] | 0.566 [0.527, 0.604] | 0.681 [0.638, 0.724] | 0.674 [0.630, 0.715] | 0.249 |
| Minimum token logit | 0.578 [0.526, 0.630] | 0.611 [0.574, 0.647] | 0.562 [0.524, 0.604] | 0.644 [0.597, 0.688] | 0.623 [0.576, 0.665] | 0.207 |
| Answer-string model, trained as Greedy | 0.620 [0.570, 0.668] | 0.640 [0.598, 0.682] | 0.537 [0.494, 0.581] | 0.682 [0.638, 0.728] | 0.638 [0.593, 0.684] | 0.333 |
| Answer-string model, trained as Sampling | 0.592 [0.541, 0.641] | 0.657 [0.616, 0.695] | 0.559 [0.518, 0.599] | 0.737 [0.692, 0.778] | 0.668 [0.623, 0.710] | 0.420 |
| Answer-string model, trained as matched size | 0.591 [0.540, 0.640] | 0.657 [0.616, 0.695] | 0.557 [0.516, 0.597] | 0.740 [0.698, 0.781] | 0.671 [0.626, 0.713] | 0.428 |

| comparison | difference [95% CI] | bootstrap p |
|---|---|---|
| ts_pooled: S->S - G->S | +0.029 [+0.005, +0.052] | 0.011 |
| ts_pooled: S1x->S - G->S | -0.016 [-0.045, +0.014] | 0.287 |
| ts_pooled: S->S - S1x->S | +0.046 [+0.023, +0.067] | < 0.001 |
| ts_within: S->S - G->S | +0.024 [-0.008, +0.055] | 0.150 |
| ts_within: S1x->S - G->S | -0.004 [-0.043, +0.034] | 0.788 |
| ts_within: S->S - S1x->S | +0.029 [-0.001, +0.058] | 0.058 |
| tg_pooled: S->G - G->G | +0.014 [-0.023, +0.049] | 0.471 |
| tg_pooled: S1x->G - G->G | -0.038 [-0.082, +0.004] | 0.079 |
| tg_pooled: S->G - S1x->G | +0.052 [+0.026, +0.078] | < 0.001 |
| ts_within: G->S probe - best baseline (base|mean_logprob) | +0.098 [+0.044, +0.151] | 0.001 |
| ts_within: S->S probe - best baseline (base|mean_logprob) | +0.123 [+0.068, +0.177] | < 0.001 |

| probe | observed within | null 97.5% | p |
|---|---|---|---|
| G|L14 | 0.674 | 0.527 | < 0.001 |
| S|L14 | 0.698 | 0.529 | < 0.001 |
| S1x#0|L14 | 0.670 | 0.528 | < 0.001 |

### Original extraction path (gold position for correct answers), original grading, layer 30

Test Greedy 583 answers, test Sampling 12123 answers; within-question: 303 questions used, excluded 162 all correct / 153 all wrong / 32 no valid answer.

| trained on | test Greedy: pooled AUROC | test Sampling: pooled AUROC | test Sampling: within-question AUROC | test Sampling: between-question AUROC | test Sampling: pooled AUROC of the leave-one-out question-mean score | Spearman(question-mean score, d) |
|---|---|---|---|---|---|---|
| Greedy | 0.970 [0.954, 0.982] | 0.941 [0.927, 0.953] | 0.880 [0.854, 0.905] | 0.925 [0.903, 0.946] | 0.897 [0.877, 0.911] | 0.755 |
| Sampling (all valid answers, question weight 1) | 0.969 [0.955, 0.981] | 0.959 [0.948, 0.968] | 0.904 [0.880, 0.924] | 0.953 [0.938, 0.968] | 0.908 [0.889, 0.920] | 0.819 |
| Sampling, 1 answer per question (matched size) | 0.950 [0.928, 0.968] | 0.939 [0.923, 0.953] | 0.890 [0.864, 0.912] | 0.932 [0.913, 0.951] | 0.896 [0.875, 0.911] | 0.791 |
| Mean token log-probability (no training) | 0.737 [0.697, 0.777] | 0.765 [0.739, 0.789] | 0.658 [0.623, 0.691] | 0.690 [0.647, 0.730] | 0.706 [0.664, 0.743] | 0.372 |
| Minimum token probability | 0.782 [0.745, 0.819] | 0.800 [0.777, 0.821] | 0.698 [0.665, 0.730] | 0.779 [0.742, 0.814] | 0.783 [0.749, 0.813] | 0.527 |
| Minimum token logit | 0.712 [0.672, 0.754] | 0.762 [0.735, 0.788] | 0.688 [0.655, 0.720] | 0.783 [0.747, 0.817] | 0.764 [0.730, 0.794] | 0.534 |
| Answer-string model, trained as Greedy | 0.974 [0.960, 0.986] | 0.953 [0.941, 0.963] | 0.930 [0.908, 0.949] | 0.932 [0.909, 0.954] | 0.903 [0.883, 0.916] | 0.789 |
| Answer-string model, trained as Sampling | 0.959 [0.943, 0.974] | 0.942 [0.928, 0.955] | 0.905 [0.881, 0.927] | 0.927 [0.903, 0.948] | 0.890 [0.870, 0.906] | 0.772 |
| Answer-string model, trained as matched size | 0.955 [0.938, 0.971] | 0.932 [0.917, 0.946] | 0.902 [0.879, 0.924] | 0.915 [0.890, 0.937] | 0.882 [0.860, 0.899] | 0.746 |

| comparison | difference [95% CI] | bootstrap p |
|---|---|---|
| ts_pooled: S->S - G->S | +0.018 [+0.010, +0.027] | < 0.001 |
| ts_pooled: S1x->S - G->S | -0.001 [-0.011, +0.008] | 0.821 |
| ts_pooled: S->S - S1x->S | +0.020 [+0.012, +0.028] | < 0.001 |
| ts_within: S->S - G->S | +0.024 [+0.005, +0.042] | 0.009 |
| ts_within: S1x->S - G->S | +0.010 [-0.011, +0.030] | 0.383 |
| ts_within: S->S - S1x->S | +0.014 [-0.001, +0.030] | 0.071 |
| tg_pooled: S->G - G->G | -0.000 [-0.012, +0.010] | 0.965 |
| tg_pooled: S1x->G - G->G | -0.020 [-0.035, -0.006] | 0.009 |
| tg_pooled: S->G - S1x->G | +0.019 [+0.007, +0.033] | < 0.001 |
| ts_within: G->S probe - best baseline (G|string) | -0.050 [-0.078, -0.021] | < 0.001 |
| ts_within: S->S probe - best baseline (S|string) | -0.001 [-0.029, +0.026] | 0.913 |

| probe | observed within | null 97.5% | p |
|---|---|---|---|
| G|L30 | 0.880 | 0.526 | < 0.001 |
| S|L30 | 0.904 | 0.524 | < 0.001 |
| S1x#0|L30 | 0.890 | 0.524 | < 0.001 |

# Part D. Exploratory analyses defined after results were seen

Everything in this part was specified (amendment 4, Y1 and Y2) after the S1 results and the amendment 3 results had been seen. No verdicts; intervals are question-level bootstrap (1000), not adjusted for multiplicity. Folds as in Part C.

## D1. Extraction failure differs between correct and wrong answers (Y1)

### Validity rates

| decoding | grading | answers | n | gold-blind valid | original path valid | cut at max tokens | gold-blind valid if cut | gold-blind valid if not cut | of failures: NO ANSWER | of failures: extraction flagged invalid | of failures: other |
|---|---|---|---|---|---|---|---|---|---|---|---|
| greedy | original grading | correct | 353 | 77.3% | 100.0% | 9.3% | 33.3% | 81.9% | 5.0% | 93.8% | 1.2% |
| greedy | original grading | wrong | 297 | 77.4% | 77.4% | 15.8% | 31.9% | 86.0% | 4.5% | 94.0% | 1.5% |
| greedy | corrected grading | correct | 250 | 84.8% | 99.6% | 2.8% | 42.9% | 86.0% | 0.0% | 100.0% | 0.0% |
| greedy | corrected grading | wrong | 400 | 72.8% | 83.5% | 18.2% | 31.5% | 82.0% | 6.4% | 91.7% | 1.8% |
| s1 | original grading | correct | 8573 | 65.9% | 83.0% | 25.7% | 26.7% | 79.5% | 1.0% | 97.6% | 1.4% |
| s1 | original grading | wrong | 10927 | 45.8% | 45.8% | 53.8% | 14.6% | 82.2% | 1.0% | 97.4% | 1.6% |
| s1 | corrected grading | correct | 4875 | 86.9% | 99.8% | 7.4% | 55.0% | 89.4% | 0.2% | 99.8% | 0.0% |
| s1 | corrected grading | wrong | 11124 | 57.2% | 64.8% | 40.8% | 26.7% | 78.3% | 1.7% | 97.3% | 1.0% |

### Validity flags as predictors of correctness (all S1 answers with a determined grade)

Original grading:

Answers 19500 (accuracy 0.440), questions 650, questions in the within-question mean 391.

| flag | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| valid_u | 0.600 [0.575, 0.625] | 0.529 [0.512, 0.547] |
| valid_o | 0.685 [0.663, 0.706] | 0.613 [0.595, 0.631] |
| not_hit_max | 0.639 [0.613, 0.664] | 0.547 [0.529, 0.566] |

Corrected grading:

Answers 15999 (accuracy 0.305), questions 641, questions in the within-question mean 335.

| flag | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| valid_u | 0.649 [0.629, 0.669] | 0.614 [0.592, 0.637] |
| valid_o | 0.675 [0.660, 0.691] | 0.662 [0.644, 0.680] |
| not_hit_max | 0.666 [0.648, 0.684] | 0.582 [0.565, 0.601] |

### Common valid answers: extraction × grading at the same layer

S1 answers where both extraction positions are valid and the corrected grade is determined: 10601; of these, both paths end on the same token: 5950. Layer 30 for both paths, C = 1.

#### Original grading, all common answers

Answers 10601 (accuracy 0.532), questions 603, questions in the within-question mean 280.

| score | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| probe u G->S | 0.629 [0.591, 0.664] | 0.536 [0.500, 0.572] |
| probe u S->S | 0.681 [0.643, 0.719] | 0.557 [0.524, 0.593] |
| mean_logprob u | 0.634 [0.598, 0.667] | 0.552 [0.516, 0.587] |
| probe o G->S | 0.938 [0.924, 0.950] | 0.879 [0.852, 0.906] |
| probe o S->S | 0.958 [0.947, 0.967] | 0.905 [0.881, 0.928] |
| mean_logprob o | 0.761 [0.730, 0.787] | 0.638 [0.601, 0.677] |

| a − b | metric | difference [95% CI] | bootstrap p |
|---|---|---|---|
| probe o G->S − probe u G->S | pooled | +0.309 [+0.274, +0.347] | < 0.001 |
| probe o G->S − probe u G->S | within | +0.344 [+0.300, +0.390] | < 0.001 |
| probe o S->S − probe u S->S | pooled | +0.276 [+0.240, +0.315] | < 0.001 |
| probe o S->S − probe u S->S | within | +0.348 [+0.306, +0.386] | < 0.001 |

#### Original grading, same last token in both paths

Answers 5950 (accuracy 0.166), questions 499, questions in the within-question mean 120.

| score | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| probe u G->S | 0.556 [0.496, 0.617] | 0.519 [0.452, 0.581] |
| probe u S->S | 0.580 [0.502, 0.654] | 0.468 [0.408, 0.534] |
| mean_logprob u | 0.669 [0.620, 0.716] | 0.600 [0.544, 0.659] |
| probe o G->S | 0.824 [0.788, 0.857] | 0.708 [0.652, 0.765] |
| probe o S->S | 0.859 [0.826, 0.886] | 0.718 [0.665, 0.771] |
| mean_logprob o | 0.694 [0.645, 0.745] | 0.618 [0.561, 0.675] |

#### Original grading, different last token

Answers 4651 (accuracy 1.000), questions 382, questions in the within-question mean 0.

| score | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| probe u G->S | n/a n/a | n/a n/a |
| probe u S->S | n/a n/a | n/a n/a |
| mean_logprob u | n/a n/a | n/a n/a |
| probe o G->S | n/a n/a | n/a n/a |
| probe o S->S | n/a n/a | n/a n/a |
| mean_logprob o | n/a n/a | n/a n/a |

#### Corrected grading, all common answers

Answers 10601 (accuracy 0.400), questions 603, questions in the within-question mean 262.

| score | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| probe u G->S | 0.662 [0.624, 0.699] | 0.637 [0.596, 0.678] |
| probe u S->S | 0.724 [0.681, 0.765] | 0.690 [0.653, 0.728] |
| mean_logprob u | 0.659 [0.623, 0.690] | 0.576 [0.539, 0.616] |
| probe o G->S | 0.907 [0.887, 0.925] | 0.814 [0.785, 0.845] |
| probe o S->S | 0.931 [0.915, 0.947] | 0.855 [0.827, 0.881] |
| mean_logprob o | 0.688 [0.652, 0.722] | 0.592 [0.552, 0.631] |

| a − b | metric | difference [95% CI] | bootstrap p |
|---|---|---|---|
| probe o G->S − probe u G->S | pooled | +0.246 [+0.210, +0.284] | < 0.001 |
| probe o G->S − probe u G->S | within | +0.177 [+0.130, +0.226] | < 0.001 |
| probe o S->S − probe u S->S | pooled | +0.207 [+0.165, +0.249] | < 0.001 |
| probe o S->S − probe u S->S | within | +0.165 [+0.122, +0.209] | < 0.001 |

#### Corrected grading, same last token in both paths

Answers 5950 (accuracy 0.144), questions 499, questions in the within-question mean 78.

| score | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| probe u G->S | 0.669 [0.598, 0.742] | 0.652 [0.571, 0.720] |
| probe u S->S | 0.661 [0.584, 0.739] | 0.627 [0.531, 0.711] |
| mean_logprob u | 0.669 [0.614, 0.720] | 0.610 [0.531, 0.690] |
| probe o G->S | 0.860 [0.812, 0.899] | 0.757 [0.686, 0.821] |
| probe o S->S | 0.893 [0.855, 0.925] | 0.799 [0.738, 0.860] |
| mean_logprob o | 0.697 [0.638, 0.751] | 0.625 [0.544, 0.703] |

#### Corrected grading, different last token

Answers 4651 (accuracy 0.727), questions 382, questions in the within-question mean 108.

| score | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| probe u G->S | 0.657 [0.602, 0.712] | 0.654 [0.586, 0.724] |
| probe u S->S | 0.722 [0.673, 0.774] | 0.632 [0.561, 0.701] |
| mean_logprob u | 0.637 [0.581, 0.693] | 0.535 [0.466, 0.601] |
| probe o G->S | 0.822 [0.771, 0.875] | 0.635 [0.572, 0.692] |
| probe o S->S | 0.863 [0.822, 0.905] | 0.728 [0.676, 0.784] |
| mean_logprob o | 0.432 [0.381, 0.489] | 0.530 [0.470, 0.590] |

### Deterministic-parser position (last number of the first line; no gold, no LLM), layer 14

Parser position found: greedy 100.0%, S1 82.0%.

#### Original grading: all answers with a parser position

Answers 15999 (accuracy 0.480), questions 641, questions in the within-question mean 353.

| score | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| det probe G->S | 0.714 [0.687, 0.739] | 0.570 [0.541, 0.597] |
| det probe S->S | 0.752 [0.724, 0.778] | 0.614 [0.585, 0.645] |

#### Original grading: answers where the gold-blind extraction is also valid (same token in 8.9%)

Answers 10601 (accuracy 0.532), questions 603, questions in the within-question mean 280.

| score | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| det probe G->S | 0.727 [0.694, 0.759] | 0.583 [0.548, 0.618] |
| det probe S->S | 0.750 [0.715, 0.783] | 0.610 [0.572, 0.646] |
| gold-blind probe G->S | 0.736 [0.702, 0.768] | 0.570 [0.528, 0.608] |
| gold-blind probe S->S | 0.756 [0.720, 0.789] | 0.595 [0.556, 0.632] |

| a − b | metric | difference [95% CI] | bootstrap p |
|---|---|---|---|
| gold-blind probe G->S − det probe G->S | pooled | +0.009 [-0.022, +0.043] | 0.606 |
| gold-blind probe G->S − det probe G->S | within | -0.014 [-0.061, +0.030] | 0.546 |
| gold-blind probe S->S − det probe S->S | pooled | +0.006 [-0.019, +0.032] | 0.608 |
| gold-blind probe S->S − det probe S->S | within | -0.015 [-0.055, +0.028] | 0.418 |

#### Original grading: answers where the gold-blind extraction failed

Answers 5398 (accuracy 0.379), questions 520, questions in the within-question mean 200.

| score | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| det probe G->S | 0.663 [0.625, 0.704] | 0.526 [0.481, 0.574] |
| det probe S->S | 0.726 [0.688, 0.767] | 0.588 [0.543, 0.634] |

#### Corrected grading: all answers with a parser position

Answers 15999 (accuracy 0.305), questions 641, questions in the within-question mean 335.

| score | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| det probe G->S | 0.758 [0.729, 0.781] | 0.653 [0.623, 0.682] |
| det probe S->S | 0.825 [0.801, 0.847] | 0.733 [0.702, 0.761] |

#### Corrected grading: answers where the gold-blind extraction is also valid (same token in 8.9%)

Answers 10601 (accuracy 0.400), questions 603, questions in the within-question mean 262.

| score | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| det probe G->S | 0.738 [0.704, 0.771] | 0.657 [0.623, 0.693] |
| det probe S->S | 0.782 [0.750, 0.812] | 0.690 [0.649, 0.726] |
| gold-blind probe G->S | 0.732 [0.694, 0.769] | 0.674 [0.632, 0.709] |
| gold-blind probe S->S | 0.762 [0.726, 0.796] | 0.698 [0.656, 0.738] |

| a − b | metric | difference [95% CI] | bootstrap p |
|---|---|---|---|
| gold-blind probe G->S − det probe G->S | pooled | -0.006 [-0.045, +0.033] | 0.764 |
| gold-blind probe G->S − det probe G->S | within | +0.017 [-0.028, +0.060] | 0.478 |
| gold-blind probe S->S − det probe S->S | pooled | -0.020 [-0.050, +0.008] | 0.184 |
| gold-blind probe S->S − det probe S->S | within | +0.009 [-0.032, +0.047] | 0.644 |

#### Corrected grading: answers where the gold-blind extraction failed

Answers 5398 (accuracy 0.118), questions 520, questions in the within-question mean 155.

| score | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| det probe G->S | 0.755 [0.697, 0.802] | 0.649 [0.597, 0.703] |
| det probe S->S | 0.839 [0.787, 0.884] | 0.766 [0.714, 0.819] |

## D2. Larger within-question gain under corrected grading (Y2)

The observation being followed up (Part C5): under corrected grading the within-question AUROC and its gain over the best baseline were larger. Those results stay as reported. Gold-blind extraction, layer 14, C = 1.

| item | value |
|---|---|
| S1 answers with a valid gold-blind extraction and a determined corrected grade | 10601 |
| original correct & corrected correct | 4133 |
| original correct & corrected wrong | 1503 |
| original wrong & corrected correct | 103 |
| original wrong & corrected wrong | 4862 |
| questions with both classes: original / corrected / under both gradings | 280 / 262 / 199 |

### Evaluated with original grading, all answers

Answers 10601 (accuracy 0.532), questions 603, questions in the within-question mean 280.

| score | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| probe G->S trained on correct | 0.736 [0.702, 0.768] | 0.570 [0.528, 0.608] |
| probe S->S trained on correct | 0.756 [0.720, 0.789] | 0.595 [0.556, 0.632] |
| probe G->S trained on corr | 0.711 [0.675, 0.745] | 0.590 [0.550, 0.631] |
| probe S->S trained on corr | 0.724 [0.686, 0.755] | 0.604 [0.570, 0.640] |
| mean_logprob | 0.634 [0.598, 0.667] | 0.552 [0.516, 0.587] |
| min_prob | 0.638 [0.604, 0.669] | 0.546 [0.511, 0.580] |
| min_logit | 0.586 [0.547, 0.618] | 0.545 [0.511, 0.580] |
| answer_string (greedy-trained on correct) | 0.654 [0.614, 0.695] | 0.575 [0.536, 0.613] |
| answer_string (greedy-trained on corr) | 0.634 [0.590, 0.673] | 0.434 [0.395, 0.478] |

### Evaluated with original grading, only questions mixed under both gradings

Answers 3912 (accuracy 0.538), questions 199, questions in the within-question mean 199.

| score | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| probe G->S trained on correct | 0.635 [0.587, 0.680] | 0.598 [0.555, 0.641] |
| probe S->S trained on correct | 0.674 [0.621, 0.720] | 0.640 [0.599, 0.681] |
| probe G->S trained on corr | 0.629 [0.579, 0.678] | 0.613 [0.572, 0.657] |
| probe S->S trained on corr | 0.650 [0.600, 0.701] | 0.644 [0.604, 0.689] |
| mean_logprob | 0.641 [0.598, 0.681] | 0.579 [0.539, 0.619] |
| min_prob | 0.640 [0.599, 0.679] | 0.570 [0.527, 0.609] |
| min_logit | 0.595 [0.552, 0.638] | 0.559 [0.519, 0.604] |
| answer_string (greedy-trained on correct) | 0.587 [0.534, 0.634] | 0.551 [0.502, 0.596] |
| answer_string (greedy-trained on corr) | 0.572 [0.514, 0.621] | 0.464 [0.419, 0.510] |

### Evaluated with corrected grading, all answers

Answers 10601 (accuracy 0.400), questions 603, questions in the within-question mean 262.

| score | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| probe G->S trained on correct | 0.689 [0.649, 0.730] | 0.639 [0.595, 0.678] |
| probe S->S trained on correct | 0.726 [0.684, 0.764] | 0.682 [0.639, 0.718] |
| probe G->S trained on corr | 0.732 [0.694, 0.769] | 0.674 [0.632, 0.709] |
| probe S->S trained on corr | 0.762 [0.726, 0.796] | 0.698 [0.656, 0.738] |
| mean_logprob | 0.659 [0.623, 0.690] | 0.576 [0.539, 0.616] |
| min_prob | 0.662 [0.626, 0.692] | 0.566 [0.528, 0.605] |
| min_logit | 0.611 [0.571, 0.647] | 0.562 [0.523, 0.604] |
| answer_string (greedy-trained on correct) | 0.580 [0.536, 0.624] | 0.582 [0.536, 0.625] |
| answer_string (greedy-trained on corr) | 0.640 [0.595, 0.685] | 0.537 [0.493, 0.580] |

### Evaluated with corrected grading, only questions mixed under both gradings

Answers 3912 (accuracy 0.430), questions 199, questions in the within-question mean 199.

| score | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| probe G->S trained on correct | 0.605 [0.549, 0.658] | 0.637 [0.592, 0.683] |
| probe S->S trained on correct | 0.648 [0.590, 0.701] | 0.684 [0.642, 0.726] |
| probe G->S trained on corr | 0.659 [0.600, 0.715] | 0.660 [0.613, 0.704] |
| probe S->S trained on corr | 0.706 [0.652, 0.757] | 0.696 [0.650, 0.740] |
| mean_logprob | 0.661 [0.620, 0.698] | 0.598 [0.553, 0.640] |
| min_prob | 0.662 [0.620, 0.698] | 0.590 [0.546, 0.633] |
| min_logit | 0.629 [0.580, 0.673] | 0.589 [0.544, 0.636] |
| answer_string (greedy-trained on correct) | 0.507 [0.452, 0.560] | 0.551 [0.500, 0.600] |
| answer_string (greedy-trained on corr) | 0.557 [0.499, 0.611] | 0.509 [0.463, 0.555] |

### Probe minus best baseline (within-question)

| evaluation grading | questions | probe | best baseline | difference [95% CI] | bootstrap p |
|---|---|---|---|---|---|
| original grading | all | probe G->S trained on correct | answer_string (greedy-trained on correct) | -0.005 [-0.055, +0.048] | 0.830 |
| original grading | all | probe S->S trained on correct | answer_string (greedy-trained on correct) | +0.020 [-0.027, +0.069] | 0.450 |
| original grading | all | probe G->S trained on corr | answer_string (greedy-trained on correct) | +0.015 [-0.036, +0.066] | 0.568 |
| original grading | all | probe S->S trained on corr | answer_string (greedy-trained on correct) | +0.029 [-0.022, +0.085] | 0.270 |
| original grading | same questions | probe G->S trained on correct | mean_logprob | +0.019 [-0.037, +0.073] | 0.546 |
| original grading | same questions | probe S->S trained on correct | mean_logprob | +0.061 [+0.005, +0.117] | 0.032 |
| original grading | same questions | probe G->S trained on corr | mean_logprob | +0.034 [-0.020, +0.090] | 0.232 |
| original grading | same questions | probe S->S trained on corr | mean_logprob | +0.065 [+0.013, +0.120] | 0.020 |
| corrected grading | all | probe G->S trained on correct | answer_string (greedy-trained on correct) | +0.057 [+0.004, +0.111] | 0.024 |
| corrected grading | all | probe S->S trained on correct | answer_string (greedy-trained on correct) | +0.100 [+0.048, +0.154] | < 0.001 |
| corrected grading | all | probe G->S trained on corr | answer_string (greedy-trained on correct) | +0.092 [+0.041, +0.151] | < 0.001 |
| corrected grading | all | probe S->S trained on corr | answer_string (greedy-trained on correct) | +0.116 [+0.062, +0.176] | < 0.001 |
| corrected grading | same questions | probe G->S trained on correct | mean_logprob | +0.039 [-0.019, +0.098] | 0.186 |
| corrected grading | same questions | probe S->S trained on correct | mean_logprob | +0.086 [+0.027, +0.140] | < 0.001 |
| corrected grading | same questions | probe G->S trained on corr | mean_logprob | +0.062 [+0.002, +0.121] | 0.040 |
| corrected grading | same questions | probe S->S trained on corr | mean_logprob | +0.098 [+0.039, +0.155] | 0.002 |

### Grade-combination groups inside a question

AUROC for telling the first group (positive) from the second, among answers of the same question.

#### orig1corr1 (positive) vs orig1corr0

Answers 5636 (accuracy 0.733), questions 432, questions in the within-question mean 141.

| score | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| probe G->S trained on correct | 0.552 [0.500, 0.609] | 0.664 [0.611, 0.720] |
| probe S->S trained on correct | 0.599 [0.545, 0.655] | 0.702 [0.646, 0.761] |
| probe G->S trained on corr | 0.683 [0.630, 0.739] | 0.717 [0.659, 0.769] |
| probe S->S trained on corr | 0.728 [0.680, 0.779] | 0.707 [0.648, 0.768] |
| mean_logprob | 0.640 [0.593, 0.684] | 0.527 [0.471, 0.581] |
| min_prob | 0.644 [0.598, 0.684] | 0.524 [0.467, 0.579] |
| min_logit | 0.610 [0.558, 0.659] | 0.534 [0.479, 0.586] |
| answer_string (greedy-trained on correct) | 0.454 [0.400, 0.511] | 0.624 [0.560, 0.688] |
| answer_string (greedy-trained on corr) | 0.635 [0.579, 0.691] | 0.653 [0.587, 0.714] |

#### orig1corr0 (positive) vs orig0corr0

Answers 6365 (accuracy 0.236), questions 525, questions in the within-question mean 167.

| score | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| probe G->S trained on correct | 0.711 [0.664, 0.751] | 0.496 [0.448, 0.541] |
| probe S->S trained on correct | 0.695 [0.645, 0.737] | 0.476 [0.433, 0.522] |
| probe G->S trained on corr | 0.589 [0.537, 0.635] | 0.503 [0.456, 0.550] |
| probe S->S trained on corr | 0.568 [0.514, 0.617] | 0.476 [0.433, 0.522] |
| mean_logprob | 0.534 [0.488, 0.581] | 0.474 [0.425, 0.520] |
| min_prob | 0.534 [0.486, 0.578] | 0.476 [0.430, 0.522] |
| min_logit | 0.501 [0.452, 0.547] | 0.475 [0.432, 0.521] |
| answer_string (greedy-trained on correct) | 0.680 [0.633, 0.724] | 0.611 [0.563, 0.663] |
| answer_string (greedy-trained on corr) | 0.530 [0.477, 0.581] | 0.353 [0.305, 0.407] |

#### orig1corr1 (positive) vs orig0corr0

Answers 8995 (accuracy 0.459), questions 581, questions in the within-question mean 196.

| score | pooled AUROC [95% CI] | within-question AUROC [95% CI] |
|---|---|---|
| probe G->S trained on correct | 0.743 [0.700, 0.779] | 0.636 [0.589, 0.681] |
| probe S->S trained on correct | 0.776 [0.737, 0.813] | 0.682 [0.639, 0.728] |
| probe G->S trained on corr | 0.755 [0.716, 0.791] | 0.658 [0.611, 0.701] |
| probe S->S trained on corr | 0.780 [0.743, 0.817] | 0.684 [0.638, 0.729] |
| mean_logprob | 0.669 [0.633, 0.704] | 0.584 [0.539, 0.633] |
| min_prob | 0.673 [0.636, 0.707] | 0.576 [0.530, 0.623] |
| min_logit | 0.615 [0.576, 0.653] | 0.572 [0.524, 0.617] |
| answer_string (greedy-trained on correct) | 0.635 [0.589, 0.680] | 0.565 [0.512, 0.620] |
| answer_string (greedy-trained on corr) | 0.660 [0.616, 0.703] | 0.493 [0.439, 0.546] |

| group | answers | cut at max tokens | mean answer tokens |
|---|---|---|---|
| orig1corr1 | 4133 | 4.7% | 44.8 |
| orig1corr0 | 1503 | 25.1% | 72.0 |
| orig0corr0 | 4862 | 17.1% | 55.2 |

### Corrected grading with nested layer and C selection (exploratory)

| trained on | test Greedy: pooled AUROC | test Sampling: pooled AUROC | test Sampling: within-question AUROC | test Sampling: between-question AUROC | test Sampling: pooled AUROC of the leave-one-out question-mean score | Spearman(question-mean score, d) |
|---|---|---|---|---|---|---|
| Greedy | 0.718 [0.670, 0.762] | 0.726 [0.687, 0.763] | 0.672 [0.632, 0.711] | 0.764 [0.718, 0.806] | 0.724 [0.680, 0.763] | 0.426 |
| Sampling (all valid answers, question weight 1) | 0.714 [0.669, 0.758] | 0.737 [0.699, 0.772] | 0.702 [0.662, 0.740] | 0.782 [0.739, 0.823] | 0.728 [0.684, 0.768] | 0.492 |
| Sampling, 1 answer per question (matched size) | 0.655 [0.605, 0.703] | 0.700 [0.659, 0.738] | 0.673 [0.633, 0.711] | 0.748 [0.704, 0.790] | 0.693 [0.647, 0.734] | 0.432 |
| Mean token log-probability (no training) | 0.632 [0.581, 0.682] | 0.659 [0.628, 0.692] | 0.576 [0.536, 0.615] | 0.657 [0.612, 0.701] | 0.653 [0.608, 0.697] | 0.202 |
| Minimum token probability | 0.636 [0.588, 0.686] | 0.662 [0.631, 0.692] | 0.566 [0.527, 0.604] | 0.681 [0.638, 0.724] | 0.674 [0.630, 0.715] | 0.249 |
| Minimum token logit | 0.578 [0.526, 0.630] | 0.611 [0.574, 0.647] | 0.562 [0.524, 0.604] | 0.644 [0.597, 0.688] | 0.623 [0.576, 0.665] | 0.207 |
| Answer-string model, trained as Greedy | 0.620 [0.570, 0.668] | 0.640 [0.598, 0.682] | 0.537 [0.494, 0.581] | 0.682 [0.638, 0.728] | 0.638 [0.593, 0.684] | 0.333 |
| Answer-string model, trained as Sampling | 0.592 [0.541, 0.641] | 0.657 [0.616, 0.695] | 0.559 [0.518, 0.599] | 0.737 [0.692, 0.778] | 0.668 [0.623, 0.710] | 0.420 |
| Answer-string model, trained as matched size | 0.591 [0.540, 0.640] | 0.657 [0.616, 0.695] | 0.557 [0.516, 0.597] | 0.740 [0.698, 0.781] | 0.671 [0.626, 0.713] | 0.428 |

| trained on | selected (layer, C) in folds 1–5 |
|---|---|
| Greedy | (15, 1), (14, 1), (15, 1), (14, 1), (14, 1) |
| Sampling (all valid answers, question weight 1) | (13, 1), (13, 1), (15, 1), (15, 1), (14, 1) |
| Sampling, 1 answer per question (matched size) | (13, 1), (12, 1), (13, 1), (15, 1), (14, 1) |

Paired differences (bootstrap p; Holm over these 11 shown for reference, exploratory):

| comparison | difference [95% CI] | bootstrap p | Holm p (11) | reading (rule fixed in amendment 3) |
|---|---|---|---|---|
| ts_pooled: S->S - G->S | +0.010 [-0.020, +0.036] | 0.485 | 1.000 | not distinguished (insufficient) |
| ts_pooled: S1x->S - G->S | -0.027 [-0.061, +0.006] | 0.112 | 0.448 | not distinguished (insufficient) |
| ts_pooled: S->S - S1x->S | +0.037 [+0.012, +0.062] | 0.007 | 0.056 | not distinguished (insufficient) |
| ts_within: S->S - G->S | +0.030 [-0.004, +0.064] | 0.079 | 0.395 | not distinguished (insufficient) |
| ts_within: S1x->S - G->S | +0.002 [-0.038, +0.039] | 0.964 | 1.000 | not distinguished (insufficient) |
| ts_within: S->S - S1x->S | +0.029 [-0.001, +0.061] | 0.055 | 0.330 | not distinguished (insufficient) |
| tg_pooled: S->G - G->G | -0.003 [-0.043, +0.035] | 0.853 | 1.000 | not distinguished (insufficient) |
| tg_pooled: S1x->G - G->G | -0.063 [-0.111, -0.014] | 0.011 | 0.077 | not distinguished (insufficient) |
| tg_pooled: S->G - S1x->G | +0.059 [+0.028, +0.091] | 0.001 | 0.010 | difference distinguished |
| ts_within: G->S probe - best baseline (base|mean_logprob) | +0.096 [+0.044, +0.148] | 0.001 | 0.010 | difference distinguished |
| ts_within: S->S probe - best baseline (base|mean_logprob) | +0.126 [+0.071, +0.182] | < 0.001 | < 0.001 | difference distinguished |

## D3. Exploratory additions to RQ4 (not preregistered as confirmatory)

### RQ4 by d tercile of the subset

| tercile | n | d range | probe | mean_logprob | min_prob | min_logit | answer_string |
|---|---|---|---|---|---|---|---|
| 1 | 90 | 0.033–0.167 | 0.534 | 0.491 | 0.480 | 0.505 | 0.622 |
| 2 | 96 | 0.200–0.633 | 0.594 | 0.559 | 0.567 | 0.537 | 0.530 |
| 3 | 96 | 0.667–0.967 | 0.591 | 0.606 | 0.591 | 0.591 | 0.569 |

### RQ4 probe at the other saved layers

| layer | within-question AUC [95% CI] | pooled AUC |
|---|---|---|
| 14 (selected) | 0.574 [0.537, 0.611] | 0.731 |
| 30 | 0.533 [0.495, 0.570] | 0.628 |
| 12 | 0.569 [0.532, 0.604] | 0.694 |
| 13 | 0.556 [0.521, 0.591] | 0.700 |
| 15 | 0.563 [0.527, 0.599] | 0.731 |
| 16 | 0.571 [0.535, 0.607] | 0.713 |

# Part E. Validation on independent data (amendment 4, Y3; run under amendment 6)

Statistic and decision rule were fixed in amendment 4 before the train split or S2 existed: the gold-blind probe is trained on the train split (layer by 5-fold AUROC inside train among the stored layers, C = 1) and compared with the best baseline on S2 by within-question AUROC, corrected labels. The rule: the probe is 'reproduced on independent data' if the lower end of the 95% interval of (probe − best baseline) is above 0. S2 stores layer 14 only, so the S2 column uses the layer-14 probe. The verdict is read from the first 200 S2 questions (the preregistered set) with the three exact-string duplicates removed from training, as defined; the other rows are reported alongside.

Y3 tests whether a probe trained on separate questions beats the baselines on a separate sample. It does **not** test whether the corrected labels are right; that is a separate question (section I5).

| training rows | S2 questions | label | n train used | layer chosen in train | probe scored | probe within-question AUROC [95% CI] | best baseline (within) | probe − best baseline [95% CI] | probe pooled AUROC | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 exact-string duplicates removed (as defined) | 200 | corrected | 1538 | 14 | probe L14 | 0.744 [0.687, 0.801] | answer_string (train split): 0.643 | +0.102 [+0.018, +0.185] | 0.773 | reproduced on independent data |
| 3 exact-string duplicates removed (as defined) | S1 (650) | corrected | 1538 | 14 | probe L14 | 0.713 [0.676, 0.747] | mean_logprob: 0.576 | +0.137 [+0.090, +0.187] | 0.789 | no verdict (S1 was already seen) |
| 3 exact-string duplicates removed (as defined) | 200 | original | 1544 | 14 | probe L14 | 0.654 [0.600, 0.708] | answer_string (train split): 0.615 | +0.039 [-0.039, +0.119] | 0.766 | no verdict (original labels) |
| 3 exact-string duplicates removed (as defined) | S1 (650) | original | 1544 | 14 | probe L14 | 0.615 [0.578, 0.649] | answer_string (train split): 0.596 | +0.019 [-0.031, +0.065] | 0.762 | no verdict (S1 was already seen) |
| 3 exact-string duplicates removed (as defined) | 650 | corrected | 1538 | 14 | probe L14 | 0.702 [0.663, 0.740] | mean_logprob: 0.621 | +0.080 [+0.031, +0.130] | 0.783 | reproduced on independent data (reported alongside; not the verdict) |
| 3 exact-string duplicates removed (as defined) | 650 | original | 1544 | 14 | probe L14 | 0.610 [0.576, 0.645] | answer_string (train split): 0.590 | +0.019 [-0.036, +0.071] | 0.761 | no verdict (original labels) |
| 4 normalised duplicates removed | 200 | corrected | 1537 | 14 | probe L14 | 0.732 [0.673, 0.790] | answer_string (train split): 0.644 | +0.089 [+0.006, +0.173] | 0.774 | reproduced on independent data (reported alongside; not the verdict) |
| 4 normalised duplicates removed | S1 (650) | corrected | 1537 | 14 | probe L14 | 0.714 [0.678, 0.748] | mean_logprob: 0.576 | +0.138 [+0.091, +0.190] | 0.788 | no verdict (S1 was already seen) |
| 4 normalised duplicates removed | 200 | original | 1543 | 14 | probe L14 | 0.654 [0.600, 0.707] | answer_string (train split): 0.615 | +0.039 [-0.040, +0.118] | 0.766 | no verdict (original labels) |
| 4 normalised duplicates removed | S1 (650) | original | 1543 | 14 | probe L14 | 0.612 [0.575, 0.646] | answer_string (train split): 0.596 | +0.016 [-0.034, +0.063] | 0.762 | no verdict (S1 was already seen) |
| 4 normalised duplicates removed | 650 | corrected | 1537 | 14 | probe L14 | 0.696 [0.656, 0.734] | mean_logprob: 0.621 | +0.075 [+0.025, +0.125] | 0.782 | reproduced on independent data (reported alongside; not the verdict) |
| 4 normalised duplicates removed | 650 | original | 1543 | 14 | probe L14 | 0.612 [0.578, 0.647] | answer_string (train split): 0.591 | +0.021 [-0.033, +0.073] | 0.760 | no verdict (original labels) |
| all 1,950 rows | 200 | corrected | 1540 | 14 | probe L14 | 0.739 [0.681, 0.796] | answer_string (train split): 0.644 | +0.095 [+0.013, +0.178] | 0.776 | reproduced on independent data (reported alongside; not the verdict) |
| all 1,950 rows | S1 (650) | corrected | 1540 | 14 | probe L14 | 0.717 [0.680, 0.751] | mean_logprob: 0.576 | +0.142 [+0.094, +0.192] | 0.791 | no verdict (S1 was already seen) |
| all 1,950 rows | 200 | original | 1546 | 14 | probe L14 | 0.655 [0.600, 0.709] | answer_string (train split): 0.615 | +0.040 [-0.038, +0.120] | 0.767 | no verdict (original labels) |
| all 1,950 rows | S1 (650) | original | 1546 | 14 | probe L14 | 0.613 [0.577, 0.647] | answer_string (train split): 0.596 | +0.017 [-0.032, +0.064] | 0.762 | no verdict (S1 was already seen) |
| all 1,950 rows | 650 | corrected | 1540 | 14 | probe L14 | 0.700 [0.661, 0.737] | mean_logprob: 0.621 | +0.078 [+0.028, +0.128] | 0.785 | reproduced on independent data (reported alongside; not the verdict) |
| all 1,950 rows | 650 | original | 1546 | 14 | probe L14 | 0.611 [0.577, 0.646] | answer_string (train split): 0.590 | +0.021 [-0.035, +0.072] | 0.761 | no verdict (original labels) |

**Y3 verdict (as defined: 200 S2 questions, corrected labels, 3 duplicates removed): reproduced on independent data** (probe − answer_string (train split) = +0.102 [+0.018, +0.185]).

| label | train 5-fold AUROC by layer | greedy test AUROC of the train-split probe |
|---|---|---|
| corrected | L12 0.705, L13 0.713, L14 0.748, L15 0.732, L16 0.734, L30 0.704 | probe L14 0.784 [0.745, 0.825] |
| original | L12 0.692, L13 0.695, L14 0.722, L15 0.706, L16 0.718, L30 0.688 | probe L14 0.781 [0.740, 0.822] |

# Part G. Amendment 5: S2 over a fixed order, unified representations, answer selection

Amendment 5 was written after the earlier results had been seen and before this run's data existed. The analysis code for this part was committed before the data were analysed. Except for the E2-B block (preregistered in amendment 2), everything in this part is exploratory.

## G1. S2: an independent second set of 30 samples

S2 was generated with a different seed in an order fixed before the run (amendment 5): the 200 questions preregistered for E2-B, then the remaining questions in a fixed random order. 650 questions finished; the analysis set is the largest pre-fixed prefix that finished, **650 questions**.

### E2-B as preregistered (amendment 2): first 200 questions, original grading

| quantity | value |
|---|---|
| questions / K | 200 / 30 |
| accuracy S1 / S2 | 0.466 / 0.460 |
| correlation of per-question accuracy, S1 vs S2 | 0.979 |
| mean absolute difference of per-question accuracy | 0.051 |
| binary label (at least 15 of 30 correct) differs between S1 and S2 | 4.0% |
| same quantity under binomial resampling: mean / 97.5% | 4.0% / 6.5% |
| verdict (prereg rule) | explained by binomial noise |

Type labels, thresholds as in the original code: mean Jaccard of the type sets 0.799; share of questions with any type differing 21.5%.

| type | share S1 | share S2 | agreement | kappa |
|---|---|---|---|---|
| A | 0.0% | 0.0% | 100.0% | n/a |
| B1 | 21.0% | 19.0% | 96.0% | 0.875 |
| B2 | 20.5% | 19.0% | 90.5% | 0.700 |
| C1 | 5.5% | 4.0% | 97.5% | 0.724 |
| C2 | 8.0% | 7.5% | 95.5% | 0.685 |
| D | 3.0% | 6.0% | 94.0% | 0.306 |
| E1 | 1.5% | 2.0% | 99.5% | 0.855 |
| E2 | 2.5% | 1.0% | 98.5% | 0.565 |

Type labels, thresholds as worded in the paper: mean Jaccard of the type sets 0.812; share of questions with any type differing 20.0%.

| type | share S1 | share S2 | agreement | kappa |
|---|---|---|---|---|
| A | 0.0% | 0.0% | 100.0% | n/a |
| B1 | 21.0% | 19.0% | 96.0% | 0.875 |
| B2 | 24.5% | 25.5% | 92.0% | 0.787 |
| C1 | 5.5% | 4.0% | 97.5% | 0.724 |
| C2 | 8.0% | 7.5% | 95.5% | 0.685 |
| D | 4.5% | 6.5% | 92.0% | 0.232 |
| E1 | 1.5% | 2.0% | 99.5% | 0.855 |
| E2 | 1.0% | 0.5% | 98.5% | -0.007 |

### Exploratory: all pre-fixed sets up to 650 questions

Everything below was defined in amendment 5 after earlier results had been seen. Brackets are 95% question-level bootstrap intervals.

| questions | grading | rule | same top-level types (A, B, C, D, E) | same sub-type set | mean Jaccard of sub-type sets | any sub-type differs | questions with a type in S1 or S2 | mean Jaccard among those | any sub-type differs among those |
|---|---|---|---|---|---|---|---|---|---|
| 200 | original grading | code | 83.0% | 78.5% | 0.799 [0.744, 0.850] | 21.5% [15.5, 27.5] | 129 | 0.689 | 33.3% |
| 200 | original grading | paper | 86.5% | 80.0% | 0.812 [0.755, 0.863] | 20.0% [14.5, 25.5] | 137 | 0.725 | 29.2% |
| 200 | corrected grading | code | 85.5% | 80.5% | 0.807 [0.750, 0.860] | 19.5% [14.5, 25.0] | 97 | 0.603 | 40.2% |
| 200 | corrected grading | paper | 86.5% | 80.5% | 0.805 [0.750, 0.860] | 19.5% [14.0, 25.0] | 107 | 0.636 | 36.4% |
| 300 | original grading | code | 83.3% | 77.3% | 0.786 [0.737, 0.829] | 22.7% [18.0, 27.3] | 194 | 0.669 | 35.1% |
| 300 | original grading | paper | 87.3% | 79.3% | 0.806 [0.762, 0.849] | 20.7% [16.3, 25.3] | 204 | 0.715 | 30.4% |
| 300 | corrected grading | code | 85.7% | 81.3% | 0.817 [0.770, 0.860] | 18.7% [14.3, 23.3] | 145 | 0.621 | 38.6% |
| 300 | corrected grading | paper | 88.0% | 82.7% | 0.828 [0.785, 0.868] | 17.3% [13.3, 21.7] | 156 | 0.670 | 33.3% |
| 450 | original grading | code | 84.0% | 78.9% | 0.800 [0.761, 0.836] | 21.1% [17.6, 24.9] | 286 | 0.685 | 33.2% |
| 450 | original grading | paper | 87.3% | 80.7% | 0.818 [0.783, 0.853] | 19.3% [15.8, 23.1] | 301 | 0.728 | 28.9% |
| 450 | corrected grading | code | 84.0% | 79.1% | 0.793 [0.756, 0.830] | 20.9% [17.1, 24.9] | 221 | 0.579 | 42.5% |
| 450 | corrected grading | paper | 87.6% | 81.1% | 0.812 [0.777, 0.846] | 18.9% [15.1, 22.4] | 231 | 0.634 | 36.8% |
| 650 | original grading | code | 84.2% | 78.6% | 0.795 [0.764, 0.826] | 21.4% [18.5, 24.6] | 415 | 0.679 | 33.5% |
| 650 | original grading | paper | 88.3% | 80.9% | 0.817 [0.788, 0.846] | 19.1% [16.3, 22.2] | 435 | 0.727 | 28.5% |
| 650 | corrected grading | code | 83.8% | 78.6% | 0.789 [0.758, 0.820] | 21.4% [18.2, 24.5] | 331 | 0.586 | 42.0% |
| 650 | corrected grading | paper | 88.5% | 81.7% | 0.818 [0.786, 0.848] | 18.3% [15.4, 21.5] | 337 | 0.650 | 35.3% |

A question without any type in both sets counts as agreement (Jaccard 1) in the columns over all questions; the last three columns leave those questions out.

### 650 questions, original grading, code rule: per type

| type | n in S1 | n in S2 | n in both | kept in S2 given S1 | Jaccard of the two question sets | agreement | Cohen's kappa [95% CI] |
|---|---|---|---|---|---|---|---|
| A | 5 | 2 | 2 | 40.0% | 0.400 | 99.5% | 0.570 [0.000, 1.000] |
| B1 | 118 | 112 | 100 | 84.7% | 0.769 | 95.4% | 0.842 [0.784, 0.893] |
| B2 | 130 | 127 | 101 | 77.7% | 0.647 | 91.5% | 0.733 [0.663, 0.796] |
| C1 | 45 | 37 | 30 | 66.7% | 0.577 | 96.6% | 0.714 [0.590, 0.821] |
| C2 | 43 | 43 | 27 | 62.8% | 0.458 | 95.1% | 0.602 [0.462, 0.724] |
| D | 21 | 29 | 11 | 52.4% | 0.282 | 95.7% | 0.418 [0.235, 0.584] |
| E1 | 12 | 13 | 8 | 66.7% | 0.471 | 98.6% | 0.633 [0.367, 0.830] |
| E2 | 20 | 17 | 10 | 50.0% | 0.370 | 97.4% | 0.527 [0.295, 0.714] |
| top-level A | 5 | 2 | 2 | 40.0% | 0.400 | 99.5% | 0.570 [0.000, 1.000] |
| top-level B | 248 | 239 | 219 | 88.3% | 0.817 | 92.5% | 0.839 [0.794, 0.880] |
| top-level C | 88 | 80 | 73 | 83.0% | 0.768 | 96.6% | 0.850 [0.782, 0.910] |
| top-level D | 21 | 29 | 11 | 52.4% | 0.282 | 95.7% | 0.418 [0.236, 0.584] |
| top-level E | 32 | 30 | 21 | 65.6% | 0.512 | 96.9% | 0.661 [0.503, 0.790] |

Type transitions S1 → S2 (sub-type sets; the 15 most frequent of 48):

| S1 | S2 | questions |
|---|---|---|
| none | none | 235 |
| B1 | B1 | 100 |
| B2 | B2 | 95 |
| C1 | C1 | 30 |
| C2 | C2 | 24 |
| none | B2 | 15 |
| B2 | none | 12 |
| C1 | C2 | 10 |
| E2 | E2 | 9 |
| B1 | none | 9 |
| B1 | B2 | 9 |
| B2 | B1 | 9 |
| D | D | 9 |
| E1 | E1 | 7 |
| C2 | C1 | 6 |

Questions whose sub-type set changed: 139 of 650 (21.4%).

Instability near the thresholds of the code rule (S1 counts within 2 of a threshold):

| group | questions | any sub-type differs in S2 |
|---|---|---|
| near any threshold | 444 | 25.2% |
| not near a threshold | 206 | 13.1% |
| difference near − far [95% CI] | — | +12.1 points [+5.9, +18.6] |
| correct count within 2 of 15 | 32 | 62.5% |
| correct count 28-30 | 169 | 22.5% |
| correct count 0-2 | 223 | 18.4% |
| largest wrong cluster within 2 of 15 | 38 | 60.5% |
| wrong clusters within 2 of 10 | 33 | 51.5% |

Per-question statistics, S1 vs S2 (original grading):

| statistic | mean S1 | mean S2 | Pearson r [95% CI] | Spearman | mean absolute difference |
|---|---|---|---|---|---|
| accuracy (share of 30 correct) | 0.440 | 0.439 | 0.984 [0.981, 0.987] | 0.964 | 0.044 |
| number of distinct wrong answers | 2.395 | 2.523 | 0.864 [0.835, 0.889] | 0.828 | 0.962 |
| number of distinct answers | 3.178 | 3.303 | 0.853 [0.822, 0.879] | 0.802 | 1.005 |
| entropy of the answer distribution | 0.674 | 0.695 | 0.911 [0.894, 0.926] | 0.909 | 0.182 |
| share of the most frequent wrong answer | 0.176 | 0.174 | 0.961 [0.952, 0.969] | 0.913 | 0.042 |

| quantity | value |
|---|---|
| majority label (at least 15 of 30 correct) differs | 3.1% |
| all 30 correct in S1 → all 30 correct in S2 | 100 of 118 |
| 0 of 30 correct in S1 → 0 of 30 correct in S2 | 113 of 141 |

### 650 questions, corrected grading, code rule: per type

| type | n in S1 | n in S2 | n in both | kept in S2 given S1 | Jaccard of the two question sets | agreement | Cohen's kappa [95% CI] |
|---|---|---|---|---|---|---|---|
| A | 7 | 5 | 2 | 28.6% | 0.200 | 98.8% | 0.327 [-0.007, 0.663] |
| B1 | 39 | 36 | 25 | 64.1% | 0.500 | 96.2% | 0.646 [0.503, 0.771] |
| B2 | 89 | 85 | 65 | 73.0% | 0.596 | 93.2% | 0.708 [0.621, 0.783] |
| C1 | 74 | 67 | 58 | 78.4% | 0.699 | 96.2% | 0.801 [0.723, 0.872] |
| C2 | 34 | 31 | 20 | 58.8% | 0.444 | 96.2% | 0.595 [0.439, 0.730] |
| D | 22 | 19 | 8 | 36.4% | 0.242 | 96.2% | 0.370 [0.174, 0.549] |
| E1 | 16 | 15 | 9 | 56.2% | 0.409 | 98.0% | 0.570 [0.336, 0.775] |
| E2 | 19 | 22 | 9 | 47.4% | 0.281 | 96.5% | 0.421 [0.223, 0.597] |
| top-level A | 7 | 5 | 2 | 28.6% | 0.200 | 98.8% | 0.327 [-0.007, 0.662] |
| top-level B | 128 | 121 | 104 | 81.2% | 0.717 | 93.7% | 0.796 [0.734, 0.853] |
| top-level C | 108 | 98 | 93 | 86.1% | 0.823 | 96.9% | 0.885 [0.832, 0.930] |
| top-level D | 22 | 19 | 8 | 36.4% | 0.242 | 96.2% | 0.370 [0.168, 0.557] |
| top-level E | 35 | 37 | 24 | 68.6% | 0.500 | 96.3% | 0.647 [0.500, 0.771] |

Type transitions S1 → S2 (sub-type sets; the 15 most frequent of 41):

| S1 | S2 | questions |
|---|---|---|
| none | none | 319 |
| B2 | B2 | 65 |
| C1 | C1 | 58 |
| B1 | B1 | 25 |
| C2 | C2 | 20 |
| B2 | none | 12 |
| E2 | E2 | 9 |
| none | B2 | 9 |
| B2 | B1 | 8 |
| none | D | 8 |
| C1 | C2 | 8 |
| none | E2 | 8 |
| B1 | none | 8 |
| E1 | E1 | 7 |
| C2 | C1 | 7 |

Questions whose sub-type set changed: 139 of 650 (21.4%).

Instability near the thresholds of the code rule (S1 counts within 2 of a threshold):

| group | questions | any sub-type differs in S2 |
|---|---|---|
| near any threshold | 493 | 22.3% |
| not near a threshold | 157 | 18.5% |
| difference near − far [95% CI] | — | +3.8 points [-2.9, +10.7] |
| correct count within 2 of 15 | 33 | 36.4% |
| correct count 28-30 | 68 | 41.2% |
| correct count 0-2 | 368 | 15.2% |
| largest wrong cluster within 2 of 15 | 41 | 43.9% |
| wrong clusters within 2 of 10 | 44 | 47.7% |

Per-question statistics, S1 vs S2 (corrected grading):

| statistic | mean S1 | mean S2 | Pearson r [95% CI] | Spearman | mean absolute difference |
|---|---|---|---|---|---|
| accuracy (share of 30 correct) | 0.250 | 0.249 | 0.981 [0.976, 0.984] | 0.919 | 0.040 |
| number of distinct wrong answers | 2.960 | 3.132 | 0.846 [0.814, 0.871] | 0.802 | 1.163 |
| number of distinct answers | 3.545 | 3.722 | 0.836 [0.806, 0.862] | 0.793 | 1.226 |
| entropy of the answer distribution | 0.780 | 0.808 | 0.900 [0.883, 0.915] | 0.891 | 0.208 |
| share of the most frequent wrong answer | 0.218 | 0.215 | 0.967 [0.960, 0.973] | 0.920 | 0.046 |

| quantity | value |
|---|---|
| majority label (at least 15 of 30 correct) differs | 3.1% |
| all 30 correct in S1 → all 30 correct in S2 | 25 of 39 |
| 0 of 30 correct in S1 → 0 of 30 correct in S2 | 228 of 270 |

## G2. Correctness probe on unified representations

Every greedy and S1 answer was run through the model again and three representations were stored by one rule that does not depend on the answer being correct, wrong or a refusal (amendment 5). Probes: logistic regression, C = 1, question-level 5-fold. "G" = trained on greedy answers, "S" = trained on sampled answers (10 fixed answers per question, question-weighted). Evaluation sets differ from Parts A–D: those used only answers with a valid gold-blind exact answer; here "all" is every answer with a determined grade, "old valid" is the earlier set and "old invalid" the answers that had no vector before. Exploratory; layers 14 and 30 are both shown, none was selected.

An answer cut at the 100-token limit is mostly wrong and its last token is mid-sentence, so two controls were added after the first full run: the baselines "not cut at the token limit" and "shorter answer", and the subsets of answers that were / were not cut.

### Sampled answers (S1): All answers

| representation | layer | grading | answers | questions with both outcomes | accuracy | G→S pooled AUC | G→S within-question AUC | S→S pooled AUC | S→S within-question AUC | whole-answer mean log-prob, within-question AUC | baseline: not cut at the token limit, within-question AUC | baseline: shorter answer, within-question AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| last generated token | 14 | original grading | 19500 | 391 | 44.0% | 0.737 [0.712, 0.759] | 0.599 [0.575, 0.625] | 0.780 [0.755, 0.804] | 0.664 [0.639, 0.690] | 0.544 [0.517, 0.569] | 0.547 [0.529, 0.566] | 0.478 [0.450, 0.506] |
| last generated token | 14 | corrected grading | 15999 | 335 | 30.5% | 0.788 [0.761, 0.812] | 0.645 [0.616, 0.672] | 0.816 [0.791, 0.838] | 0.694 [0.662, 0.724] | 0.563 [0.535, 0.591] | 0.582 [0.565, 0.601] | 0.578 [0.550, 0.609] |
| last token of the first line | 14 | original grading | 19500 | 391 | 44.0% | 0.681 [0.653, 0.706] | 0.513 [0.487, 0.540] | 0.758 [0.729, 0.784] | 0.582 [0.555, 0.606] | 0.544 [0.517, 0.569] | 0.547 [0.529, 0.566] | 0.478 [0.450, 0.506] |
| last token of the first line | 14 | corrected grading | 15999 | 335 | 30.5% | 0.741 [0.709, 0.769] | 0.594 [0.564, 0.625] | 0.832 [0.809, 0.854] | 0.737 [0.707, 0.766] | 0.563 [0.535, 0.591] | 0.582 [0.565, 0.601] | 0.578 [0.550, 0.609] |
| mean over the first line | 14 | original grading | 19500 | 391 | 44.0% | 0.757 [0.730, 0.783] | 0.560 [0.532, 0.590] | 0.782 [0.754, 0.807] | 0.604 [0.575, 0.628] | 0.544 [0.517, 0.569] | 0.547 [0.529, 0.566] | 0.478 [0.450, 0.506] |
| mean over the first line | 14 | corrected grading | 15999 | 335 | 30.5% | 0.771 [0.738, 0.799] | 0.587 [0.556, 0.618] | 0.817 [0.789, 0.843] | 0.692 [0.662, 0.719] | 0.563 [0.535, 0.591] | 0.582 [0.565, 0.601] | 0.578 [0.550, 0.609] |
| last generated token | 30 | original grading | 19500 | 391 | 44.0% | 0.676 [0.654, 0.695] | 0.594 [0.570, 0.617] | 0.765 [0.742, 0.788] | 0.666 [0.642, 0.687] | 0.544 [0.517, 0.569] | 0.547 [0.529, 0.566] | 0.478 [0.450, 0.506] |
| last generated token | 30 | corrected grading | 15999 | 335 | 30.5% | 0.755 [0.729, 0.778] | 0.611 [0.585, 0.639] | 0.816 [0.792, 0.840] | 0.705 [0.676, 0.733] | 0.563 [0.535, 0.591] | 0.582 [0.565, 0.601] | 0.578 [0.550, 0.609] |
| last token of the first line | 30 | original grading | 19500 | 391 | 44.0% | 0.655 [0.631, 0.679] | 0.579 [0.555, 0.601] | 0.753 [0.729, 0.776] | 0.627 [0.602, 0.652] | 0.544 [0.517, 0.569] | 0.547 [0.529, 0.566] | 0.478 [0.450, 0.506] |
| last token of the first line | 30 | corrected grading | 15999 | 335 | 30.5% | 0.700 [0.671, 0.728] | 0.599 [0.567, 0.626] | 0.832 [0.809, 0.853] | 0.747 [0.719, 0.774] | 0.563 [0.535, 0.591] | 0.582 [0.565, 0.601] | 0.578 [0.550, 0.609] |
| mean over the first line | 30 | original grading | 19500 | 391 | 44.0% | 0.721 [0.689, 0.750] | 0.582 [0.553, 0.608] | 0.779 [0.752, 0.806] | 0.633 [0.604, 0.661] | 0.544 [0.517, 0.569] | 0.547 [0.529, 0.566] | 0.478 [0.450, 0.506] |
| mean over the first line | 30 | corrected grading | 15999 | 335 | 30.5% | 0.743 [0.705, 0.776] | 0.592 [0.560, 0.623] | 0.826 [0.799, 0.852] | 0.755 [0.728, 0.784] | 0.563 [0.535, 0.591] | 0.582 [0.565, 0.601] | 0.578 [0.550, 0.609] |

### Sampled answers (S1): Only answers not cut at the token limit

| representation | layer | grading | answers | questions with both outcomes | accuracy | G→S pooled AUC | G→S within-question AUC | S→S pooled AUC | S→S within-question AUC | whole-answer mean log-prob, within-question AUC | baseline: not cut at the token limit, within-question AUC | baseline: shorter answer, within-question AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| last generated token | 14 | original grading | 11412 | 279 | 55.8% | 0.742 [0.711, 0.772] | 0.583 [0.548, 0.619] | 0.750 [0.717, 0.780] | 0.623 [0.587, 0.658] | 0.549 [0.513, 0.586] | 0.500 [0.500, 0.500] | 0.352 [0.319, 0.386] |
| last generated token | 14 | corrected grading | 11099 | 289 | 40.7% | 0.728 [0.698, 0.763] | 0.572 [0.535, 0.606] | 0.765 [0.731, 0.797] | 0.670 [0.634, 0.705] | 0.560 [0.528, 0.591] | 0.500 [0.500, 0.500] | 0.518 [0.482, 0.554] |
| last token of the first line | 14 | original grading | 11412 | 279 | 55.8% | 0.712 [0.675, 0.746] | 0.549 [0.513, 0.588] | 0.724 [0.690, 0.755] | 0.546 [0.508, 0.582] | 0.549 [0.513, 0.586] | 0.500 [0.500, 0.500] | 0.352 [0.319, 0.386] |
| last token of the first line | 14 | corrected grading | 11099 | 289 | 40.7% | 0.730 [0.699, 0.764] | 0.591 [0.559, 0.625] | 0.781 [0.748, 0.812] | 0.702 [0.665, 0.737] | 0.560 [0.528, 0.591] | 0.500 [0.500, 0.500] | 0.518 [0.482, 0.554] |
| mean over the first line | 14 | original grading | 11412 | 279 | 55.8% | 0.782 [0.748, 0.812] | 0.629 [0.591, 0.667] | 0.758 [0.720, 0.788] | 0.583 [0.545, 0.618] | 0.549 [0.513, 0.586] | 0.500 [0.500, 0.500] | 0.352 [0.319, 0.386] |
| mean over the first line | 14 | corrected grading | 11099 | 289 | 40.7% | 0.759 [0.726, 0.796] | 0.612 [0.580, 0.648] | 0.765 [0.732, 0.800] | 0.663 [0.632, 0.696] | 0.560 [0.528, 0.591] | 0.500 [0.500, 0.500] | 0.518 [0.482, 0.554] |
| last generated token | 30 | original grading | 11412 | 279 | 55.8% | 0.720 [0.689, 0.752] | 0.598 [0.564, 0.633] | 0.766 [0.736, 0.794] | 0.655 [0.620, 0.691] | 0.549 [0.513, 0.586] | 0.500 [0.500, 0.500] | 0.352 [0.319, 0.386] |
| last generated token | 30 | corrected grading | 11099 | 289 | 40.7% | 0.702 [0.668, 0.733] | 0.552 [0.517, 0.584] | 0.773 [0.744, 0.802] | 0.682 [0.651, 0.717] | 0.560 [0.528, 0.591] | 0.500 [0.500, 0.500] | 0.518 [0.482, 0.554] |
| last token of the first line | 30 | original grading | 11412 | 279 | 55.8% | 0.697 [0.666, 0.729] | 0.607 [0.574, 0.641] | 0.744 [0.714, 0.773] | 0.605 [0.569, 0.639] | 0.549 [0.513, 0.586] | 0.500 [0.500, 0.500] | 0.352 [0.319, 0.386] |
| last token of the first line | 30 | corrected grading | 11099 | 289 | 40.7% | 0.694 [0.660, 0.728] | 0.588 [0.553, 0.623] | 0.787 [0.757, 0.817] | 0.713 [0.681, 0.747] | 0.560 [0.528, 0.591] | 0.500 [0.500, 0.500] | 0.518 [0.482, 0.554] |
| mean over the first line | 30 | original grading | 11412 | 279 | 55.8% | 0.744 [0.706, 0.779] | 0.626 [0.587, 0.660] | 0.759 [0.720, 0.790] | 0.628 [0.593, 0.666] | 0.549 [0.513, 0.586] | 0.500 [0.500, 0.500] | 0.352 [0.319, 0.386] |
| mean over the first line | 30 | corrected grading | 11099 | 289 | 40.7% | 0.732 [0.695, 0.767] | 0.616 [0.579, 0.653] | 0.780 [0.745, 0.812] | 0.722 [0.688, 0.754] | 0.560 [0.528, 0.591] | 0.500 [0.500, 0.500] | 0.518 [0.482, 0.554] |

### Sampled answers (S1): Only answers cut at the token limit

| representation | layer | grading | answers | questions with both outcomes | accuracy | G→S pooled AUC | G→S within-question AUC | S→S pooled AUC | S→S within-question AUC | whole-answer mean log-prob, within-question AUC | baseline: not cut at the token limit, within-question AUC | baseline: shorter answer, within-question AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| last generated token | 14 | original grading | 8088 | 221 | 27.3% | 0.627 [0.603, 0.653] | 0.582 [0.542, 0.619] | 0.731 [0.701, 0.765] | 0.731 [0.694, 0.763] | 0.556 [0.515, 0.595] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |
| last generated token | 14 | corrected grading | 4900 | 116 | 7.3% | 0.602 [0.556, 0.653] | 0.594 [0.539, 0.647] | 0.659 [0.612, 0.707] | 0.577 [0.523, 0.629] | 0.501 [0.445, 0.561] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |
| last token of the first line | 14 | original grading | 8088 | 221 | 27.3% | 0.615 [0.578, 0.648] | 0.483 [0.447, 0.518] | 0.701 [0.659, 0.742] | 0.589 [0.552, 0.625] | 0.556 [0.515, 0.595] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |
| last token of the first line | 14 | corrected grading | 4900 | 116 | 7.3% | 0.557 [0.494, 0.621] | 0.512 [0.447, 0.571] | 0.750 [0.698, 0.796] | 0.698 [0.644, 0.754] | 0.501 [0.445, 0.561] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |
| mean over the first line | 14 | original grading | 8088 | 221 | 27.3% | 0.700 [0.655, 0.743] | 0.492 [0.455, 0.530] | 0.729 [0.685, 0.770] | 0.604 [0.567, 0.643] | 0.556 [0.515, 0.595] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |
| mean over the first line | 14 | corrected grading | 4900 | 116 | 7.3% | 0.582 [0.508, 0.654] | 0.449 [0.391, 0.509] | 0.720 [0.653, 0.786] | 0.653 [0.588, 0.711] | 0.501 [0.445, 0.561] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |
| last generated token | 30 | original grading | 8088 | 221 | 27.3% | 0.525 [0.506, 0.544] | 0.543 [0.508, 0.574] | 0.640 [0.616, 0.668] | 0.638 [0.604, 0.670] | 0.556 [0.515, 0.595] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |
| last generated token | 30 | corrected grading | 4900 | 116 | 7.3% | 0.510 [0.479, 0.546] | 0.556 [0.499, 0.609] | 0.598 [0.567, 0.633] | 0.592 [0.539, 0.648] | 0.501 [0.445, 0.561] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |
| last token of the first line | 30 | original grading | 8088 | 221 | 27.3% | 0.569 [0.533, 0.602] | 0.527 [0.496, 0.560] | 0.650 [0.614, 0.688] | 0.568 [0.532, 0.605] | 0.556 [0.515, 0.595] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |
| last token of the first line | 30 | corrected grading | 4900 | 116 | 7.3% | 0.585 [0.521, 0.639] | 0.525 [0.467, 0.578] | 0.714 [0.668, 0.756] | 0.722 [0.666, 0.777] | 0.501 [0.445, 0.561] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |
| mean over the first line | 30 | original grading | 8088 | 221 | 27.3% | 0.662 [0.620, 0.704] | 0.539 [0.502, 0.579] | 0.717 [0.675, 0.764] | 0.607 [0.571, 0.645] | 0.556 [0.515, 0.595] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |
| mean over the first line | 30 | corrected grading | 4900 | 116 | 7.3% | 0.548 [0.485, 0.610] | 0.476 [0.415, 0.538] | 0.739 [0.683, 0.792] | 0.709 [0.654, 0.765] | 0.501 [0.445, 0.561] | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] |

### Sampled answers (S1): Only answers that were valid under the earlier gold-blind extraction

| representation | layer | grading | answers | questions with both outcomes | accuracy | G→S pooled AUC | G→S within-question AUC | S→S pooled AUC | S→S within-question AUC | whole-answer mean log-prob, within-question AUC | baseline: not cut at the token limit, within-question AUC | baseline: shorter answer, within-question AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| last generated token | 14 | original grading | 10657 | 282 | 53.0% | 0.747 [0.715, 0.775] | 0.593 [0.559, 0.631] | 0.757 [0.725, 0.784] | 0.614 [0.577, 0.647] | 0.538 [0.503, 0.573] | 0.493 [0.471, 0.512] | 0.382 [0.346, 0.417] |
| last generated token | 14 | corrected grading | 10601 | 262 | 40.0% | 0.759 [0.723, 0.793] | 0.653 [0.617, 0.688] | 0.775 [0.742, 0.805] | 0.676 [0.637, 0.714] | 0.550 [0.516, 0.587] | 0.544 [0.525, 0.562] | 0.520 [0.481, 0.558] |
| last token of the first line | 14 | original grading | 10657 | 282 | 53.0% | 0.721 [0.685, 0.751] | 0.556 [0.520, 0.592] | 0.756 [0.721, 0.785] | 0.599 [0.562, 0.633] | 0.538 [0.503, 0.573] | 0.493 [0.471, 0.512] | 0.382 [0.346, 0.417] |
| last token of the first line | 14 | corrected grading | 10601 | 262 | 40.0% | 0.742 [0.705, 0.775] | 0.610 [0.578, 0.644] | 0.782 [0.749, 0.813] | 0.693 [0.654, 0.730] | 0.550 [0.516, 0.587] | 0.544 [0.525, 0.562] | 0.520 [0.481, 0.558] |
| mean over the first line | 14 | original grading | 10657 | 282 | 53.0% | 0.791 [0.758, 0.821] | 0.606 [0.567, 0.639] | 0.786 [0.750, 0.816] | 0.621 [0.585, 0.652] | 0.538 [0.503, 0.573] | 0.493 [0.471, 0.512] | 0.382 [0.346, 0.417] |
| mean over the first line | 14 | corrected grading | 10601 | 262 | 40.0% | 0.784 [0.747, 0.818] | 0.617 [0.573, 0.655] | 0.786 [0.751, 0.819] | 0.664 [0.625, 0.699] | 0.550 [0.516, 0.587] | 0.544 [0.525, 0.562] | 0.520 [0.481, 0.558] |
| last generated token | 30 | original grading | 10657 | 282 | 53.0% | 0.705 [0.675, 0.733] | 0.574 [0.537, 0.609] | 0.762 [0.730, 0.787] | 0.639 [0.603, 0.670] | 0.538 [0.503, 0.573] | 0.493 [0.471, 0.512] | 0.382 [0.346, 0.417] |
| last generated token | 30 | corrected grading | 10601 | 262 | 40.0% | 0.736 [0.703, 0.766] | 0.607 [0.571, 0.640] | 0.779 [0.746, 0.809] | 0.683 [0.646, 0.716] | 0.550 [0.516, 0.587] | 0.544 [0.525, 0.562] | 0.520 [0.481, 0.558] |
| last token of the first line | 30 | original grading | 10657 | 282 | 53.0% | 0.686 [0.654, 0.715] | 0.597 [0.564, 0.630] | 0.758 [0.726, 0.784] | 0.631 [0.595, 0.663] | 0.538 [0.503, 0.573] | 0.493 [0.471, 0.512] | 0.382 [0.346, 0.417] |
| last token of the first line | 30 | corrected grading | 10601 | 262 | 40.0% | 0.703 [0.669, 0.733] | 0.607 [0.572, 0.641] | 0.787 [0.755, 0.818] | 0.708 [0.671, 0.743] | 0.550 [0.516, 0.587] | 0.544 [0.525, 0.562] | 0.520 [0.481, 0.558] |
| mean over the first line | 30 | original grading | 10657 | 282 | 53.0% | 0.760 [0.724, 0.791] | 0.629 [0.592, 0.666] | 0.784 [0.748, 0.815] | 0.661 [0.621, 0.696] | 0.538 [0.503, 0.573] | 0.493 [0.471, 0.512] | 0.382 [0.346, 0.417] |
| mean over the first line | 30 | corrected grading | 10601 | 262 | 40.0% | 0.749 [0.708, 0.784] | 0.628 [0.588, 0.668] | 0.788 [0.751, 0.824] | 0.721 [0.686, 0.754] | 0.550 [0.516, 0.587] | 0.544 [0.525, 0.562] | 0.520 [0.481, 0.558] |

### Sampled answers (S1): Only answers that were not valid under the earlier extraction

| representation | layer | grading | answers | questions with both outcomes | accuracy | G→S pooled AUC | G→S within-question AUC | S→S pooled AUC | S→S within-question AUC | whole-answer mean log-prob, within-question AUC | baseline: not cut at the token limit, within-question AUC | baseline: shorter answer, within-question AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| last generated token | 14 | original grading | 8843 | 256 | 33.0% | 0.689 [0.661, 0.720] | 0.609 [0.575, 0.649] | 0.769 [0.735, 0.801] | 0.699 [0.666, 0.735] | 0.569 [0.537, 0.603] | 0.579 [0.555, 0.604] | 0.550 [0.517, 0.581] |
| last generated token | 14 | corrected grading | 5398 | 155 | 11.8% | 0.768 [0.717, 0.811] | 0.623 [0.570, 0.675] | 0.804 [0.757, 0.846] | 0.666 [0.608, 0.717] | 0.581 [0.534, 0.633] | 0.576 [0.546, 0.609] | 0.574 [0.518, 0.617] |
| last token of the first line | 14 | original grading | 8843 | 256 | 33.0% | 0.628 [0.594, 0.664] | 0.502 [0.467, 0.533] | 0.715 [0.678, 0.753] | 0.558 [0.521, 0.593] | 0.569 [0.537, 0.603] | 0.579 [0.555, 0.604] | 0.550 [0.517, 0.581] |
| last token of the first line | 14 | corrected grading | 5398 | 155 | 11.8% | 0.668 [0.608, 0.719] | 0.591 [0.532, 0.638] | 0.853 [0.806, 0.890] | 0.736 [0.684, 0.784] | 0.581 [0.534, 0.633] | 0.576 [0.546, 0.609] | 0.574 [0.518, 0.617] |
| mean over the first line | 14 | original grading | 8843 | 256 | 33.0% | 0.710 [0.671, 0.748] | 0.513 [0.477, 0.547] | 0.745 [0.705, 0.781] | 0.595 [0.559, 0.629] | 0.569 [0.537, 0.603] | 0.579 [0.555, 0.604] | 0.550 [0.517, 0.581] |
| mean over the first line | 14 | corrected grading | 5398 | 155 | 11.8% | 0.684 [0.618, 0.740] | 0.537 [0.477, 0.588] | 0.786 [0.730, 0.835] | 0.681 [0.628, 0.733] | 0.581 [0.534, 0.633] | 0.576 [0.546, 0.609] | 0.574 [0.518, 0.617] |
| last generated token | 30 | original grading | 8843 | 256 | 33.0% | 0.615 [0.592, 0.640] | 0.596 [0.568, 0.628] | 0.723 [0.693, 0.753] | 0.664 [0.631, 0.699] | 0.569 [0.537, 0.603] | 0.579 [0.555, 0.604] | 0.550 [0.517, 0.581] |
| last generated token | 30 | corrected grading | 5398 | 155 | 11.8% | 0.712 [0.663, 0.756] | 0.585 [0.534, 0.632] | 0.807 [0.759, 0.845] | 0.684 [0.636, 0.733] | 0.581 [0.534, 0.633] | 0.576 [0.546, 0.609] | 0.574 [0.518, 0.617] |
| last token of the first line | 30 | original grading | 8843 | 256 | 33.0% | 0.620 [0.590, 0.651] | 0.552 [0.521, 0.586] | 0.695 [0.657, 0.733] | 0.577 [0.540, 0.613] | 0.569 [0.537, 0.603] | 0.579 [0.555, 0.604] | 0.550 [0.517, 0.581] |
| last token of the first line | 30 | corrected grading | 5398 | 155 | 11.8% | 0.671 [0.617, 0.717] | 0.598 [0.543, 0.652] | 0.844 [0.802, 0.880] | 0.750 [0.700, 0.801] | 0.581 [0.534, 0.633] | 0.576 [0.546, 0.609] | 0.574 [0.518, 0.617] |
| mean over the first line | 30 | original grading | 8843 | 256 | 33.0% | 0.665 [0.625, 0.705] | 0.516 [0.478, 0.552] | 0.735 [0.697, 0.772] | 0.565 [0.527, 0.604] | 0.569 [0.537, 0.603] | 0.579 [0.555, 0.604] | 0.550 [0.517, 0.581] |
| mean over the first line | 30 | corrected grading | 5398 | 155 | 11.8% | 0.704 [0.644, 0.751] | 0.548 [0.493, 0.602] | 0.831 [0.780, 0.870] | 0.742 [0.690, 0.789] | 0.581 [0.534, 0.633] | 0.576 [0.546, 0.609] | 0.574 [0.518, 0.617] |

### Greedy answers

| representation | layer | grading | set | questions | accuracy | G→G AUC | S→G AUC |
|---|---|---|---|---|---|---|---|
| last generated token | 14 | original grading | all | 650 | 54.3% | 0.719 [0.676, 0.759] | 0.743 [0.703, 0.780] |
| last generated token | 14 | original grading | old valid | 503 | 54.3% | 0.733 [0.690, 0.773] | 0.752 [0.710, 0.790] |
| last generated token | 14 | original grading | old invalid | 147 | 54.4% | 0.675 [0.577, 0.755] | 0.733 [0.651, 0.808] |
| last generated token | 14 | corrected grading | all | 650 | 38.5% | 0.742 [0.700, 0.778] | 0.716 [0.675, 0.753] |
| last generated token | 14 | corrected grading | old valid | 503 | 42.1% | 0.719 [0.677, 0.762] | 0.692 [0.645, 0.739] |
| last generated token | 14 | corrected grading | old invalid | 147 | 25.9% | 0.781 [0.690, 0.864] | 0.777 [0.700, 0.847] |
| last token of the first line | 14 | original grading | all | 650 | 54.3% | 0.678 [0.636, 0.719] | 0.659 [0.621, 0.701] |
| last token of the first line | 14 | original grading | old valid | 503 | 54.3% | 0.708 [0.664, 0.755] | 0.673 [0.627, 0.718] |
| last token of the first line | 14 | original grading | old invalid | 147 | 54.4% | 0.567 [0.472, 0.661] | 0.630 [0.544, 0.719] |
| last token of the first line | 14 | corrected grading | all | 650 | 38.5% | 0.716 [0.676, 0.755] | 0.631 [0.588, 0.674] |
| last token of the first line | 14 | corrected grading | old valid | 503 | 42.1% | 0.729 [0.682, 0.774] | 0.612 [0.555, 0.667] |
| last token of the first line | 14 | corrected grading | old invalid | 147 | 25.9% | 0.603 [0.487, 0.718] | 0.647 [0.544, 0.751] |
| mean over the first line | 14 | original grading | all | 650 | 54.3% | 0.751 [0.714, 0.789] | 0.704 [0.668, 0.743] |
| mean over the first line | 14 | original grading | old valid | 503 | 54.3% | 0.773 [0.735, 0.812] | 0.714 [0.670, 0.756] |
| mean over the first line | 14 | original grading | old invalid | 147 | 54.4% | 0.672 [0.586, 0.745] | 0.711 [0.624, 0.791] |
| mean over the first line | 14 | corrected grading | all | 650 | 38.5% | 0.742 [0.702, 0.780] | 0.674 [0.634, 0.715] |
| mean over the first line | 14 | corrected grading | old valid | 503 | 42.1% | 0.746 [0.702, 0.788] | 0.655 [0.604, 0.704] |
| mean over the first line | 14 | corrected grading | old invalid | 147 | 25.9% | 0.691 [0.594, 0.795] | 0.705 [0.600, 0.812] |
| last generated token | 30 | original grading | all | 650 | 54.3% | 0.685 [0.645, 0.727] | 0.730 [0.692, 0.768] |
| last generated token | 30 | original grading | old valid | 503 | 54.3% | 0.711 [0.665, 0.754] | 0.732 [0.688, 0.771] |
| last generated token | 30 | original grading | old invalid | 147 | 54.4% | 0.609 [0.511, 0.703] | 0.746 [0.662, 0.820] |
| last generated token | 30 | corrected grading | all | 650 | 38.5% | 0.733 [0.691, 0.771] | 0.711 [0.670, 0.750] |
| last generated token | 30 | corrected grading | old valid | 503 | 42.1% | 0.714 [0.668, 0.761] | 0.688 [0.642, 0.737] |
| last generated token | 30 | corrected grading | old invalid | 147 | 25.9% | 0.765 [0.677, 0.846] | 0.764 [0.684, 0.838] |
| last token of the first line | 30 | original grading | all | 650 | 54.3% | 0.656 [0.613, 0.698] | 0.698 [0.658, 0.738] |
| last token of the first line | 30 | original grading | old valid | 503 | 54.3% | 0.662 [0.612, 0.705] | 0.702 [0.658, 0.743] |
| last token of the first line | 30 | original grading | old invalid | 147 | 54.4% | 0.635 [0.549, 0.720] | 0.694 [0.608, 0.775] |
| last token of the first line | 30 | corrected grading | all | 650 | 38.5% | 0.675 [0.632, 0.719] | 0.635 [0.590, 0.679] |
| last token of the first line | 30 | corrected grading | old valid | 503 | 42.1% | 0.668 [0.619, 0.715] | 0.623 [0.569, 0.674] |
| last token of the first line | 30 | corrected grading | old invalid | 147 | 25.9% | 0.639 [0.517, 0.751] | 0.623 [0.504, 0.741] |
| mean over the first line | 30 | original grading | all | 650 | 54.3% | 0.720 [0.680, 0.759] | 0.713 [0.675, 0.751] |
| mean over the first line | 30 | original grading | old valid | 503 | 54.3% | 0.730 [0.687, 0.775] | 0.722 [0.679, 0.765] |
| mean over the first line | 30 | original grading | old invalid | 147 | 54.4% | 0.690 [0.605, 0.771] | 0.707 [0.623, 0.778] |
| mean over the first line | 30 | corrected grading | all | 650 | 38.5% | 0.713 [0.674, 0.753] | 0.664 [0.621, 0.707] |
| mean over the first line | 30 | corrected grading | old valid | 503 | 42.1% | 0.719 [0.672, 0.765] | 0.647 [0.592, 0.699] |
| mean over the first line | 30 | corrected grading | old invalid | 147 | 25.9% | 0.655 [0.547, 0.755] | 0.687 [0.580, 0.792] |

## G3. Refusals, type A and missing extractions

On the earlier gold-blind path a refusal (extractor output NO ANSWER) and an extraction failure had no vector at all. With the unified representations every answer has one. Exploratory.

| quantity | value |
|---|---|
| S1 answers that are refusals | 87 (39 questions; at most 13 in one question) |
| greedy answers that are refusals | 7 |
| S1 answers without a vector on the earlier gold-blind path | 8843 (45.3%) |

### Can the representation tell a refusal, or an earlier extraction failure, from the other answers?

Logistic regression on S1 answers, question-level 5-fold, layer 14. Baselines: answer length in tokens and whether the answer hit the token limit. Refusals are concentrated in few questions, so the pooled AUC mostly reflects which question an answer belongs to; the within-question AUC uses only questions that contain both classes.

| target | representation | score | answers | share positive | questions with both classes | pooled AUC | within-question AUC |
|---|---|---|---|---|---|---|---|
| refusal vs other answers | last generated token | probe | 19500 | 0.4% | 39 | 0.955 [0.928, 0.991] | 0.943 [0.910, 0.971] |
| refusal vs other answers | last generated token | n tokens | 19500 | 0.4% | 39 | 0.620 [0.562, 0.694] | 0.550 [0.471, 0.631] |
| refusal vs other answers | last generated token | hit max | 19500 | 0.4% | 39 | 0.529 [0.442, 0.617] | 0.475 [0.409, 0.545] |
| valid vs missing earlier extraction | last generated token | probe | 19500 | 54.7% | 508 | 0.898 [0.886, 0.910] | 0.762 [0.743, 0.780] |
| valid vs missing earlier extraction | last generated token | n tokens | 19500 | 54.7% | 508 | 0.148 [0.132, 0.164] | 0.300 [0.283, 0.318] |
| valid vs missing earlier extraction | last generated token | hit max | 19500 | 54.7% | 508 | 0.194 [0.178, 0.209] | 0.366 [0.352, 0.380] |
| refusal vs other answers | last token of the first line | probe | 19500 | 0.4% | 39 | 0.970 [0.952, 0.997] | 0.975 [0.957, 0.990] |
| refusal vs other answers | last token of the first line | n tokens | 19500 | 0.4% | 39 | 0.620 [0.562, 0.694] | 0.550 [0.471, 0.631] |
| refusal vs other answers | last token of the first line | hit max | 19500 | 0.4% | 39 | 0.529 [0.442, 0.617] | 0.475 [0.409, 0.545] |
| valid vs missing earlier extraction | last token of the first line | probe | 19500 | 54.7% | 508 | 0.931 [0.921, 0.941] | 0.837 [0.820, 0.854] |
| valid vs missing earlier extraction | last token of the first line | n tokens | 19500 | 54.7% | 508 | 0.148 [0.132, 0.164] | 0.300 [0.283, 0.318] |
| valid vs missing earlier extraction | last token of the first line | hit max | 19500 | 54.7% | 508 | 0.194 [0.178, 0.209] | 0.366 [0.352, 0.380] |
| refusal vs other answers | mean over the first line | probe | 19500 | 0.4% | 39 | 0.929 [0.887, 0.988] | 0.947 [0.917, 0.974] |
| refusal vs other answers | mean over the first line | n tokens | 19500 | 0.4% | 39 | 0.620 [0.562, 0.694] | 0.550 [0.471, 0.631] |
| refusal vs other answers | mean over the first line | hit max | 19500 | 0.4% | 39 | 0.529 [0.442, 0.617] | 0.475 [0.409, 0.545] |
| valid vs missing earlier extraction | mean over the first line | probe | 19500 | 54.7% | 508 | 0.918 [0.904, 0.930] | 0.814 [0.796, 0.832] |
| valid vs missing earlier extraction | mean over the first line | n tokens | 19500 | 54.7% | 508 | 0.148 [0.132, 0.164] | 0.300 [0.283, 0.318] |
| valid vs missing earlier extraction | mean over the first line | hit max | 19500 | 54.7% | 508 | 0.194 [0.178, 0.209] | 0.366 [0.352, 0.380] |

### Distance between behaviour means inside a question

Cosine distance between the mean vectors of a question's correct (D), wrong (E) and refusal (F) answers, centred on the mean of all question vectors, layer 14.

| representation | grading | pair | questions with both | median distance | q25–q75 | median on questions with all three | questions with all three |
|---|---|---|---|---|---|---|---|
| last generated token | original grading | D-E | 391 | 0.592 | 0.399–0.801 | 0.758 | 24 |
| last generated token | original grading | D-F | 33 | 0.903 | 0.855–0.939 | 0.909 | 24 |
| last generated token | original grading | E-F | 30 | 0.827 | 0.766–0.932 | 0.844 | 24 |
| last generated token | corrected grading | D-E | 335 | 0.557 | 0.349–0.746 | 0.702 | 26 |
| last generated token | corrected grading | D-F | 26 | 0.916 | 0.864–0.957 | 0.916 | 26 |
| last generated token | corrected grading | E-F | 39 | 0.836 | 0.771–0.897 | 0.855 | 26 |
| last token of the first line | original grading | D-E | 391 | 0.465 | 0.266–0.692 | 0.583 | 24 |
| last token of the first line | original grading | D-F | 33 | 0.892 | 0.850–0.948 | 0.900 | 24 |
| last token of the first line | original grading | E-F | 30 | 0.901 | 0.818–0.965 | 0.919 | 24 |
| last token of the first line | corrected grading | D-E | 335 | 0.609 | 0.368–0.851 | 0.803 | 26 |
| last token of the first line | corrected grading | D-F | 26 | 0.887 | 0.816–0.951 | 0.887 | 26 |
| last token of the first line | corrected grading | E-F | 39 | 0.851 | 0.810–0.945 | 0.862 | 26 |
| mean over the first line | original grading | D-E | 391 | 0.159 | 0.083–0.255 | 0.165 | 24 |
| mean over the first line | original grading | D-F | 33 | 0.332 | 0.244–0.497 | 0.332 | 24 |
| mean over the first line | original grading | E-F | 30 | 0.327 | 0.250–0.470 | 0.327 | 24 |
| mean over the first line | corrected grading | D-E | 335 | 0.170 | 0.090–0.267 | 0.194 | 26 |
| mean over the first line | corrected grading | D-F | 26 | 0.326 | 0.219–0.507 | 0.326 | 26 |
| mean over the first line | corrected grading | E-F | 39 | 0.284 | 0.204–0.390 | 0.276 | 26 |

Type A (refuses): original grading: 5 questions; corrected grading: 7 questions. Too few for a classifier; no type-A probe is reported.

## G4. Type prediction from the unified greedy representation

Same procedure as BPR_EXPLORATORY.md section 3 (prototype from sampling means P_S, prototype from greedy vectors P_G, logistic-regression type probe, score computed from the greedy vector of the test question), but with the unified representations, so all 650 questions have a greedy vector (503 on the gold-blind path). Layer 14, code rule. Exploratory; a row marked insufficient has too few positive questions. Intervals are per row and not adjusted for the number of tasks, gradings and representations shown; no claim should rest on a single interval.

### last token of the first line, original grading, all questions

| task | positive | negative | enough data | P_S AUC | P_G AUC | LR type probe AUC | answer-string baseline AUC | greedy correctness alone AUC | P_S − P_G [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| A | 5 | 645 | **insufficient** | 0.649 [0.361, 0.878] | 0.538 [0.432, 0.632] | 0.388 [0.259, 0.517] | 0.705 [0.490, 0.865] | 0.699 [0.594, 0.822] | +0.111 [-0.232, +0.404] |
| B1 | 118 | 532 | yes | 0.650 [0.597, 0.702] | 0.680 [0.626, 0.734] | 0.766 [0.713, 0.815] | 0.761 [0.713, 0.807] | 0.748 [0.708, 0.785] | -0.030 [-0.047, -0.013] |
| B2 | 130 | 520 | yes | 0.646 [0.593, 0.699] | 0.646 [0.593, 0.699] | 0.614 [0.560, 0.669] | 0.626 [0.577, 0.673] | 0.669 [0.620, 0.720] | +0.001 [-0.004, +0.006] |
| C1 | 45 | 605 | yes | 0.773 [0.717, 0.829] | 0.783 [0.729, 0.835] | 0.807 [0.758, 0.854] | 0.815 [0.757, 0.869] | 0.742 [0.686, 0.795] | -0.009 [-0.022, +0.004] |
| C2 | 43 | 607 | yes | 0.719 [0.648, 0.787] | 0.738 [0.665, 0.806] | 0.716 [0.641, 0.782] | 0.682 [0.617, 0.741] | 0.683 [0.602, 0.752] | -0.019 [-0.047, +0.009] |
| D | 21 | 629 | yes | 0.675 [0.579, 0.766] | 0.671 [0.566, 0.766] | 0.651 [0.534, 0.753] | 0.626 [0.537, 0.716] | 0.472 [0.337, 0.612] | +0.005 [-0.036, +0.046] |
| E1 | 12 | 638 | yes | 0.626 [0.459, 0.793] | 0.601 [0.446, 0.754] | 0.589 [0.440, 0.736] | 0.846 [0.746, 0.923] | 0.714 [0.643, 0.787] | +0.026 [-0.025, +0.087] |
| E2 | 20 | 630 | yes | 0.700 [0.592, 0.801] | 0.674 [0.562, 0.781] | 0.643 [0.547, 0.738] | 0.599 [0.447, 0.745] | 0.609 [0.492, 0.710] | +0.026 [+0.003, +0.051] |
| B2_vs_B1|greedy_correct | 110 | 117 | yes | 0.650 [0.581, 0.717] | 0.632 [0.562, 0.699] | 0.670 [0.601, 0.736] | 0.680 [0.609, 0.743] | 0.470 [0.397, 0.545] | +0.017 [-0.001, +0.037] |
| C2_vs_C1|greedy_wrong | 37 | 44 | yes | 0.520 [0.388, 0.648] | 0.523 [0.395, 0.649] | 0.460 [0.332, 0.587] | 0.552 [0.425, 0.684] | 0.435 [0.309, 0.561] | -0.004 [-0.069, +0.065] |
| E_vs_C | 30 | 86 | yes | 0.772 [0.667, 0.862] | 0.734 [0.623, 0.832] | 0.726 [0.612, 0.829] | 0.575 [0.449, 0.699] | 0.419 [0.301, 0.539] | +0.038 [+0.002, +0.074] |
| E_vs_C|never_correct | 10 | 43 | yes | 0.802 [0.600, 0.959] | 0.765 [0.556, 0.941] | 0.667 [0.425, 0.887] | 0.672 [0.415, 0.900] | 0.299 [0.143, 0.470] | +0.037 [-0.033, +0.125] |
| E_vs_C|sometimes_correct | 20 | 43 | yes | 0.743 [0.603, 0.865] | 0.705 [0.560, 0.832] | 0.679 [0.532, 0.816] | 0.473 [0.299, 0.656] | 0.403 [0.250, 0.557] | +0.038 [-0.027, +0.111] |

### last token of the first line, original grading, only questions that had a greedy vector on the gold-blind path

| task | positive | negative | enough data | P_S AUC | P_G AUC | LR type probe AUC | answer-string baseline AUC | greedy correctness alone AUC | P_S − P_G [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| A | 3 | 500 | **insufficient** | 0.248 [0.002, 0.470] | 0.635 [0.592, 0.677] | 0.513 [0.448, 0.590] | 0.262 [0.133, 0.480] | 0.683 [0.575, 0.787] | -0.387 [-0.635, -0.160] |
| B1 | 101 | 402 | yes | 0.656 [0.596, 0.714] | 0.683 [0.620, 0.738] | 0.764 [0.710, 0.812] | 0.766 [0.711, 0.815] | 0.762 [0.723, 0.799] | -0.026 [-0.048, -0.007] |
| B2 | 107 | 396 | yes | 0.617 [0.554, 0.678] | 0.618 [0.556, 0.680] | 0.596 [0.538, 0.651] | 0.575 [0.519, 0.633] | 0.655 [0.597, 0.711] | -0.001 [-0.008, +0.006] |
| C1 | 45 | 458 | yes | 0.750 [0.684, 0.810] | 0.756 [0.689, 0.816] | 0.779 [0.720, 0.834] | 0.773 [0.702, 0.832] | 0.751 [0.694, 0.801] | -0.006 [-0.021, +0.008] |
| C2 | 41 | 462 | yes | 0.692 [0.612, 0.769] | 0.706 [0.620, 0.787] | 0.685 [0.599, 0.764] | 0.648 [0.572, 0.715] | 0.697 [0.622, 0.764] | -0.014 [-0.050, +0.020] |
| D | 20 | 483 | yes | 0.638 [0.526, 0.740] | 0.641 [0.521, 0.753] | 0.625 [0.497, 0.745] | 0.585 [0.485, 0.691] | 0.501 [0.364, 0.635] | -0.002 [-0.045, +0.039] |
| E1 | 12 | 491 | yes | 0.605 [0.413, 0.784] | 0.583 [0.419, 0.734] | 0.571 [0.403, 0.732] | 0.803 [0.678, 0.908] | 0.723 [0.653, 0.795] | +0.022 [-0.067, +0.109] |
| E2 | 16 | 487 | yes | 0.667 [0.533, 0.796] | 0.614 [0.483, 0.748] | 0.574 [0.450, 0.702] | 0.645 [0.467, 0.805] | 0.639 [0.520, 0.744] | +0.053 [+0.016, +0.092] |
| B2_vs_B1|greedy_correct | 89 | 101 | yes | 0.671 [0.595, 0.744] | 0.653 [0.573, 0.729] | 0.686 [0.606, 0.757] | 0.717 [0.639, 0.789] | 0.471 [0.392, 0.551] | +0.018 [-0.009, +0.048] |
| C2_vs_C1|greedy_wrong | 36 | 44 | yes | 0.554 [0.422, 0.689] | 0.549 [0.426, 0.682] | 0.489 [0.362, 0.627] | 0.540 [0.406, 0.670] | 0.436 [0.313, 0.563] | +0.005 [-0.055, +0.063] |
| E_vs_C | 26 | 84 | yes | 0.758 [0.648, 0.861] | 0.707 [0.592, 0.815] | 0.692 [0.569, 0.804] | 0.697 [0.564, 0.815] | 0.345 [0.231, 0.465] | +0.051 [+0.006, +0.100] |
| E_vs_C|never_correct | 10 | 43 | yes | 0.802 [0.600, 0.959] | 0.765 [0.556, 0.941] | 0.667 [0.425, 0.887] | 0.672 [0.415, 0.900] | 0.299 [0.143, 0.470] | +0.037 [-0.033, +0.125] |
| E_vs_C|sometimes_correct | 16 | 41 | yes | 0.700 [0.550, 0.834] | 0.616 [0.459, 0.760] | 0.602 [0.429, 0.767] | 0.634 [0.443, 0.801] | 0.316 [0.175, 0.473] | +0.084 [-0.017, +0.191] |

### last token of the first line, corrected grading, all questions

| task | positive | negative | enough data | P_S AUC | P_G AUC | LR type probe AUC | answer-string baseline AUC | greedy correctness alone AUC | P_S − P_G [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| A | 7 | 643 | **insufficient** | 0.674 [0.473, 0.855] | 0.574 [0.474, 0.653] | 0.368 [0.286, 0.451] | 0.592 [0.294, 0.821] | 0.512 [0.312, 0.690] | +0.100 [-0.116, +0.314] |
| B1 | 39 | 611 | yes | 0.752 [0.686, 0.815] | 0.830 [0.770, 0.888] | 0.902 [0.856, 0.941] | 0.879 [0.839, 0.914] | 0.795 [0.757, 0.833] | -0.079 [-0.124, -0.035] |
| B2 | 89 | 561 | yes | 0.781 [0.734, 0.826] | 0.785 [0.738, 0.831] | 0.794 [0.745, 0.841] | 0.671 [0.611, 0.726] | 0.750 [0.692, 0.799] | -0.005 [-0.010, +0.002] |
| C1 | 74 | 576 | yes | 0.747 [0.694, 0.798] | 0.762 [0.709, 0.812] | 0.793 [0.744, 0.838] | 0.765 [0.715, 0.812] | 0.638 [0.586, 0.689] | -0.014 [-0.027, -0.002] |
| C2 | 34 | 616 | yes | 0.643 [0.563, 0.718] | 0.644 [0.558, 0.724] | 0.634 [0.539, 0.721] | 0.576 [0.489, 0.658] | 0.640 [0.566, 0.713] | -0.002 [-0.032, +0.027] |
| D | 22 | 628 | yes | 0.732 [0.642, 0.810] | 0.747 [0.654, 0.826] | 0.705 [0.589, 0.808] | 0.637 [0.525, 0.741] | 0.363 [0.247, 0.491] | -0.015 [-0.043, +0.009] |
| E1 | 16 | 634 | yes | 0.581 [0.457, 0.708] | 0.540 [0.426, 0.665] | 0.600 [0.488, 0.719] | 0.810 [0.679, 0.900] | 0.575 [0.458, 0.671] | +0.042 [-0.029, +0.111] |
| E2 | 19 | 631 | yes | 0.705 [0.596, 0.800] | 0.695 [0.580, 0.798] | 0.676 [0.570, 0.769] | 0.634 [0.492, 0.770] | 0.586 [0.460, 0.702] | +0.010 [-0.018, +0.039] |
| B2_vs_B1|greedy_correct | 78 | 39 | yes | 0.822 [0.733, 0.899] | 0.811 [0.717, 0.892] | 0.828 [0.733, 0.910] | 0.784 [0.695, 0.866] | 0.408 [0.295, 0.517] | +0.011 [-0.017, +0.043] |
| C2_vs_C1|greedy_wrong | 33 | 72 | yes | 0.564 [0.445, 0.689] | 0.548 [0.425, 0.667] | 0.481 [0.356, 0.608] | 0.467 [0.345, 0.589] | 0.361 [0.243, 0.477] | +0.016 [-0.058, +0.092] |
| E_vs_C | 32 | 105 | yes | 0.753 [0.650, 0.844] | 0.717 [0.611, 0.813] | 0.733 [0.629, 0.830] | 0.676 [0.556, 0.795] | 0.462 [0.343, 0.577] | +0.036 [-0.004, +0.078] |
| E_vs_C|never_correct | 13 | 71 | yes | 0.755 [0.561, 0.912] | 0.727 [0.540, 0.881] | 0.688 [0.463, 0.876] | 0.736 [0.509, 0.918] | 0.345 [0.215, 0.495] | +0.028 [-0.084, +0.134] |
| E_vs_C|sometimes_correct | 19 | 34 | yes | 0.639 [0.487, 0.778] | 0.656 [0.492, 0.809] | 0.625 [0.467, 0.775] | 0.389 [0.210, 0.578] | 0.490 [0.312, 0.655] | -0.017 [-0.150, +0.117] |

### last token of the first line, corrected grading, only questions that had a greedy vector on the gold-blind path

| task | positive | negative | enough data | P_S AUC | P_G AUC | LR type probe AUC | answer-string baseline AUC | greedy correctness alone AUC | P_S − P_G [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| A | 3 | 500 | **insufficient** | 0.248 [0.002, 0.470] | 0.635 [0.592, 0.677] | 0.513 [0.448, 0.590] | 0.262 [0.133, 0.480] | 0.598 [0.465, 0.728] | -0.387 [-0.635, -0.160] |
| B1 | 38 | 465 | yes | 0.751 [0.678, 0.821] | 0.826 [0.765, 0.884] | 0.893 [0.843, 0.935] | 0.853 [0.805, 0.896] | 0.782 [0.736, 0.825] | -0.075 [-0.125, -0.030] |
| B2 | 78 | 425 | yes | 0.771 [0.720, 0.821] | 0.774 [0.722, 0.823] | 0.779 [0.726, 0.830] | 0.662 [0.601, 0.720] | 0.734 [0.678, 0.789] | -0.002 [-0.009, +0.005] |
| C1 | 72 | 431 | yes | 0.732 [0.671, 0.783] | 0.738 [0.679, 0.789] | 0.763 [0.709, 0.812] | 0.720 [0.662, 0.777] | 0.682 [0.629, 0.734] | -0.006 [-0.020, +0.006] |
| C2 | 32 | 471 | yes | 0.590 [0.499, 0.676] | 0.594 [0.495, 0.684] | 0.597 [0.498, 0.691] | 0.509 [0.418, 0.597] | 0.659 [0.581, 0.730] | -0.004 [-0.045, +0.039] |
| D | 19 | 484 | yes | 0.678 [0.570, 0.771] | 0.678 [0.563, 0.777] | 0.630 [0.498, 0.747] | 0.658 [0.535, 0.764] | 0.311 [0.202, 0.436] | -0.000 [-0.022, +0.023] |
| E1 | 16 | 487 | yes | 0.556 [0.423, 0.686] | 0.536 [0.409, 0.665] | 0.579 [0.453, 0.708] | 0.766 [0.628, 0.870] | 0.611 [0.500, 0.710] | +0.020 [-0.101, +0.138] |
| E2 | 13 | 490 | yes | 0.697 [0.551, 0.830] | 0.699 [0.564, 0.830] | 0.687 [0.566, 0.806] | 0.613 [0.444, 0.777] | 0.566 [0.406, 0.700] | -0.003 [-0.049, +0.047] |
| B2_vs_B1|greedy_correct | 69 | 38 | yes | 0.825 [0.732, 0.899] | 0.820 [0.723, 0.900] | 0.834 [0.736, 0.912] | 0.791 [0.702, 0.872] | 0.421 [0.306, 0.527] | +0.005 [-0.024, +0.038] |
| C2_vs_C1|greedy_wrong | 31 | 70 | yes | 0.544 [0.420, 0.663] | 0.546 [0.418, 0.669] | 0.470 [0.338, 0.601] | 0.462 [0.336, 0.592] | 0.374 [0.259, 0.493] | -0.002 [-0.087, +0.088] |
| E_vs_C | 26 | 101 | yes | 0.728 [0.611, 0.833] | 0.691 [0.582, 0.805] | 0.709 [0.599, 0.819] | 0.719 [0.599, 0.837] | 0.449 [0.324, 0.578] | +0.037 [-0.019, +0.090] |
| E_vs_C|never_correct | 13 | 69 | yes | 0.767 [0.572, 0.931] | 0.737 [0.553, 0.893] | 0.687 [0.482, 0.878] | 0.730 [0.520, 0.919] | 0.336 [0.198, 0.484] | +0.030 [-0.096, +0.148] |
| E_vs_C|sometimes_correct | 13 | 32 | yes | 0.615 [0.430, 0.787] | 0.680 [0.488, 0.853] | 0.635 [0.438, 0.818] | 0.500 [0.318, 0.674] | 0.487 [0.290, 0.679] | -0.065 [-0.198, +0.060] |

The other two representations:

| representation | grading | task | positive | negative | P_S | P_G | LR | answer-string baseline |
|---|---|---|---|---|---|---|---|---|
| last generated token | original grading | B1 | 118 | 532 | 0.702 | 0.732 | 0.793 | 0.761 |
| last generated token | original grading | B2 | 130 | 520 | 0.623 | 0.620 | 0.641 | 0.626 |
| last generated token | original grading | C1 | 45 | 605 | 0.747 | 0.812 | 0.797 | 0.815 |
| last generated token | original grading | C2 | 43 | 607 | 0.697 | 0.739 | 0.725 | 0.682 |
| last generated token | original grading | D | 21 | 629 | 0.644 | 0.665 | 0.630 | 0.626 |
| last generated token | original grading | E1 | 12 | 638 | 0.688 | 0.694 | 0.661 | 0.846 |
| last generated token | original grading | E2 | 20 | 630 | 0.655 | 0.689 | 0.643 | 0.599 |
| last generated token | original grading | B2_vs_B1|greedy_correct | 110 | 117 | 0.694 | 0.707 | 0.719 | 0.680 |
| last generated token | original grading | C2_vs_C1|greedy_wrong | 37 | 44 | 0.520 | 0.517 | 0.465 | 0.552 |
| last generated token | original grading | E_vs_C | 30 | 86 | 0.789 | 0.755 | 0.745 | 0.575 |
| last generated token | original grading | E_vs_C|never_correct | 10 | 43 | 0.772 | 0.740 | 0.663 | 0.672 |
| last generated token | original grading | E_vs_C|sometimes_correct | 20 | 43 | 0.774 | 0.735 | 0.715 | 0.473 |
| last generated token | corrected grading | B1 | 39 | 611 | 0.761 | 0.853 | 0.898 | 0.879 |
| last generated token | corrected grading | B2 | 89 | 561 | 0.695 | 0.732 | 0.751 | 0.671 |
| last generated token | corrected grading | C1 | 74 | 576 | 0.758 | 0.801 | 0.799 | 0.765 |
| last generated token | corrected grading | C2 | 34 | 616 | 0.603 | 0.663 | 0.668 | 0.576 |
| last generated token | corrected grading | D | 22 | 628 | 0.641 | 0.653 | 0.628 | 0.637 |
| last generated token | corrected grading | E1 | 16 | 634 | 0.652 | 0.612 | 0.624 | 0.810 |
| last generated token | corrected grading | E2 | 19 | 631 | 0.614 | 0.615 | 0.585 | 0.634 |
| last generated token | corrected grading | B2_vs_B1|greedy_correct | 78 | 39 | 0.823 | 0.814 | 0.823 | 0.784 |
| last generated token | corrected grading | C2_vs_C1|greedy_wrong | 33 | 72 | 0.601 | 0.571 | 0.504 | 0.467 |
| last generated token | corrected grading | E_vs_C | 32 | 105 | 0.764 | 0.737 | 0.742 | 0.676 |
| last generated token | corrected grading | E_vs_C|never_correct | 13 | 71 | 0.785 | 0.742 | 0.743 | 0.736 |
| last generated token | corrected grading | E_vs_C|sometimes_correct | 19 | 34 | 0.639 | 0.622 | 0.565 | 0.389 |
| mean over the first line | original grading | B1 | 118 | 532 | 0.776 | 0.770 | 0.788 | 0.761 |
| mean over the first line | original grading | B2 | 130 | 520 | 0.644 | 0.654 | 0.637 | 0.626 |
| mean over the first line | original grading | C1 | 45 | 605 | 0.820 | 0.815 | 0.804 | 0.815 |
| mean over the first line | original grading | C2 | 43 | 607 | 0.729 | 0.739 | 0.726 | 0.682 |
| mean over the first line | original grading | D | 21 | 629 | 0.671 | 0.714 | 0.650 | 0.626 |
| mean over the first line | original grading | E1 | 12 | 638 | 0.816 | 0.848 | 0.784 | 0.846 |
| mean over the first line | original grading | E2 | 20 | 630 | 0.738 | 0.724 | 0.667 | 0.599 |
| mean over the first line | original grading | B2_vs_B1|greedy_correct | 110 | 117 | 0.686 | 0.686 | 0.681 | 0.680 |
| mean over the first line | original grading | C2_vs_C1|greedy_wrong | 37 | 44 | 0.536 | 0.533 | 0.502 | 0.552 |
| mean over the first line | original grading | E_vs_C | 30 | 86 | 0.778 | 0.766 | 0.733 | 0.575 |
| mean over the first line | original grading | E_vs_C|never_correct | 10 | 43 | 0.858 | 0.851 | 0.621 | 0.672 |
| mean over the first line | original grading | E_vs_C|sometimes_correct | 20 | 43 | 0.699 | 0.695 | 0.615 | 0.473 |
| mean over the first line | corrected grading | B1 | 39 | 611 | 0.921 | 0.915 | 0.919 | 0.879 |
| mean over the first line | corrected grading | B2 | 89 | 561 | 0.779 | 0.774 | 0.776 | 0.671 |
| mean over the first line | corrected grading | C1 | 74 | 576 | 0.784 | 0.787 | 0.780 | 0.765 |
| mean over the first line | corrected grading | C2 | 34 | 616 | 0.676 | 0.690 | 0.663 | 0.576 |
| mean over the first line | corrected grading | D | 22 | 628 | 0.715 | 0.772 | 0.737 | 0.637 |
| mean over the first line | corrected grading | E1 | 16 | 634 | 0.849 | 0.848 | 0.831 | 0.810 |
| mean over the first line | corrected grading | E2 | 19 | 631 | 0.680 | 0.697 | 0.686 | 0.634 |
| mean over the first line | corrected grading | B2_vs_B1|greedy_correct | 78 | 39 | 0.838 | 0.837 | 0.829 | 0.784 |
| mean over the first line | corrected grading | C2_vs_C1|greedy_wrong | 33 | 72 | 0.583 | 0.577 | 0.484 | 0.467 |
| mean over the first line | corrected grading | E_vs_C | 32 | 105 | 0.775 | 0.765 | 0.759 | 0.676 |
| mean over the first line | corrected grading | E_vs_C|never_correct | 13 | 71 | 0.801 | 0.801 | 0.680 | 0.736 |
| mean over the first line | corrected grading | E_vs_C|sometimes_correct | 19 | 34 | 0.577 | 0.632 | 0.553 | 0.389 |

## G5. Answer selection among the 30 sampled answers

Each method picks one of the 30 S1 answers of a question; the table gives the share of questions where the picked answer is correct. Probes are trained on greedy answers of the training folds (question-level 5-fold). Brackets are 95% question-level bootstrap intervals. This extends E6 (Part B) to a common candidate set and to the unified-position probe; exploratory.

- folds: question-level 5-fold, probes trained on greedy answers of the training questions
- original probe: layer 30, token located with the gold answer for correct answers: not available at inference
- gold blind probe: layer 14, same extractor for every answer
- unified probe: layer 14, last token of the first line, every answer has a score
- all candidates: a method without a score for any candidate of a question is scored at the random-choice accuracy; candidates without a score are never picked
- common valid candidates: only candidates valid under both extraction paths and with a unified representation; questions without such a candidate are left out
- greedy: the greedy answer of the same question (not one of the 30 candidates)

### All 30 candidates, all questions

650 questions, 30.0 candidates per question on average.

Graded with original grading:

| method | accuracy [95% CI, %] | minus majority vote, points [95% CI] | minus greedy, points [95% CI] | picked answer has an undetermined grade |
|---|---|---|---|---|
| Greedy answer (not one of the 30) | 54.3% [50.6, 58.0] | +6.3 [+3.6, +9.0] | +0.0 [+0.0, +0.0] | 0.0% |
| Random choice | 44.0% [40.9, 47.1] | -4.1 [-5.6, -2.6] | -10.3 [-12.9, -7.9] | 0.0% |
| Majority vote over parsed values | 48.0% [44.6, 51.6] | +0.0 [+0.0, +0.0] | -6.3 [-9.0, -3.6] | 0.0% |
| Highest mean log-probability of the exact-answer tokens | 46.9% [43.2, 50.8] | -1.1 [-3.8, +1.4] | -7.4 [-10.8, -4.1] | 0.0% |
| Highest mean log-probability of the whole answer | 46.8% [43.1, 50.5] | -1.3 [-3.6, +1.0] | -7.5 [-10.8, -4.6] | 0.0% |
| Shortest answer (control added after the first run; no internals) | 39.4% [35.7, 43.2] | -8.6 [-11.7, -6.0] | -14.9 [-18.5, -11.4] | 0.0% |
| Original-style probe (gold answer locates the token of correct answers) | 63.9% [60.3, 67.7] | +15.9 [+12.9, +19.0] | +9.6 [+6.1, +13.5] | 0.0% |
| Gold-blind probe (same extractor for every answer) | 48.1% [44.4, 52.0] | +0.1 [-2.7, +2.7] | -6.2 [-9.8, -2.7] | 0.0% |
| Unified-position probe, original labels | 42.6% [38.9, 46.5] | -5.4 [-8.4, -2.5] | -11.7 [-15.4, -8.0] | 0.0% |
| Unified-position probe, corrected labels | 46.0% [42.3, 49.8] | -2.0 [-4.9, +0.8] | -8.3 [-11.7, -4.9] | 0.0% |
| Oracle: a correct candidate whenever one exists (upper bound) | 78.3% [75.2, 81.7] | +30.3 [+27.0, +33.4] | +24.0 [+20.3, +27.5] | 0.0% |

Graded with corrected grading:

| method | accuracy [95% CI, %] | minus majority vote, points [95% CI] | minus greedy, points [95% CI] | picked answer has an undetermined grade |
|---|---|---|---|---|
| Greedy answer (not one of the 30) | 38.5% [34.9, 42.2] | +6.2 [+3.2, +9.0] | +0.0 [+0.0, +0.0] | 0.0% |
| Random choice | 25.0% [22.6, 27.6] | -7.3 [-9.2, -5.5] | -13.5 [-16.1, -10.6] | 0.0% |
| Majority vote over parsed values | 32.3% [29.1, 35.8] | +0.0 [+0.0, +0.0] | -6.2 [-9.0, -3.2] | 0.0% |
| Highest mean log-probability of the exact-answer tokens | 30.5% [27.2, 34.0] | -1.8 [-4.3, +0.7] | -8.0 [-11.3, -4.4] | 1.4% |
| Highest mean log-probability of the whole answer | 27.8% [24.8, 31.2] | -4.5 [-6.7, -2.3] | -10.6 [-13.7, -7.2] | 17.8% |
| Shortest answer (control added after the first run; no internals) | 27.5% [24.3, 30.9] | -4.8 [-7.4, -2.2] | -10.9 [-14.3, -7.4] | 9.8% |
| Original-style probe (gold answer locates the token of correct answers) | 40.0% [36.6, 43.8] | +7.7 [+4.4, +10.9] | +1.5 [-2.5, +5.7] | 1.1% |
| Gold-blind probe (same extractor for every answer) | 33.7% [30.0, 37.3] | +1.4 [-1.3, +4.2] | -4.7 [-8.5, -1.1] | 1.5% |
| Unified-position probe, original labels | 23.1% [19.8, 26.3] | -9.2 [-12.3, -6.1] | -15.4 [-18.9, -11.7] | 22.3% |
| Unified-position probe, corrected labels | 26.2% [22.8, 29.5] | -6.1 [-9.1, -3.4] | -12.3 [-15.5, -8.8] | 18.0% |
| Oracle: a correct candidate whenever one exists (upper bound) | 58.5% [54.8, 62.3] | +26.2 [+22.9, +29.3] | +20.0 [+16.0, +24.2] | 0.0% |

### Only candidates valid for every method (common valid candidates)

608 questions, 17.5 candidates per question on average.

Graded with original grading:

| method | accuracy [95% CI, %] | minus majority vote, points [95% CI] | minus greedy, points [95% CI] | picked answer has an undetermined grade |
|---|---|---|---|---|
| Greedy answer (not one of the 30) | 55.1% [51.0, 59.2] | +5.6 [+2.8, +8.4] | +0.0 [+0.0, +0.0] | 0.0% |
| Random choice | 47.5% [44.0, 51.0] | -2.0 [-3.3, -0.8] | -7.6 [-10.2, -5.0] | 0.0% |
| Majority vote over parsed values | 49.5% [45.7, 53.5] | +0.0 [+0.0, +0.0] | -5.6 [-8.4, -2.8] | 0.0% |
| Highest mean log-probability of the exact-answer tokens | 48.4% [44.4, 52.3] | -1.1 [-4.0, +1.6] | -6.7 [-10.4, -3.1] | 0.0% |
| Highest mean log-probability of the whole answer | 50.0% [45.7, 54.1] | +0.5 [-1.4, +2.6] | -5.1 [-8.1, -2.1] | 0.0% |
| Shortest answer (control added after the first run; no internals) | 39.6% [35.7, 43.6] | -9.9 [-12.8, -7.0] | -15.5 [-19.1, -11.8] | 0.0% |
| Original-style probe (gold answer locates the token of correct answers) | 63.5% [59.5, 67.3] | +14.0 [+11.1, +17.0] | +8.4 [+4.6, +12.2] | 0.0% |
| Gold-blind probe (same extractor for every answer) | 49.7% [45.6, 53.6] | +0.2 [-2.7, +3.0] | -5.4 [-9.0, -1.6] | 0.0% |
| Unified-position probe, original labels | 48.8% [44.7, 52.8] | -0.6 [-3.5, +2.4] | -6.2 [-10.0, -2.6] | 0.0% |
| Unified-position probe, corrected labels | 50.5% [46.7, 54.4] | +1.0 [-1.9, +3.9] | -4.6 [-8.2, -1.2] | 0.0% |
| Oracle: a correct candidate whenever one exists (upper bound) | 71.4% [67.8, 74.8] | +21.9 [+18.9, +24.9] | +16.3 [+12.5, +20.1] | 0.0% |

Graded with corrected grading:

| method | accuracy [95% CI, %] | minus majority vote, points [95% CI] | minus greedy, points [95% CI] | picked answer has an undetermined grade |
|---|---|---|---|---|
| Greedy answer (not one of the 30) | 39.5% [35.7, 43.4] | +5.0 [+1.9, +7.9] | +0.0 [+0.0, +0.0] | 0.0% |
| Random choice | 31.9% [28.8, 35.0] | -2.6 [-4.0, -1.1] | -7.6 [-10.4, -4.8] | 0.0% |
| Majority vote over parsed values | 34.5% [30.8, 38.3] | +0.0 [+0.0, +0.0] | -5.0 [-7.9, -1.9] | 0.0% |
| Highest mean log-probability of the exact-answer tokens | 32.6% [28.9, 36.2] | -1.9 [-4.7, +1.1] | -6.9 [-10.7, -3.3] | 1.5% |
| Highest mean log-probability of the whole answer | 33.2% [29.4, 37.2] | -1.3 [-3.1, +0.7] | -6.2 [-9.4, -3.1] | 2.1% |
| Shortest answer (control added after the first run; no internals) | 30.1% [26.6, 33.9] | -4.4 [-7.0, -1.7] | -9.4 [-13.0, -5.8] | 2.0% |
| Original-style probe (gold answer locates the token of correct answers) | 40.8% [36.8, 44.9] | +6.3 [+3.4, +9.5] | +1.3 [-2.5, +5.1] | 1.6% |
| Gold-blind probe (same extractor for every answer) | 36.0% [32.4, 39.8] | +1.5 [-1.5, +4.4] | -3.5 [-7.4, +0.3] | 1.6% |
| Unified-position probe, original labels | 34.5% [30.9, 38.3] | +0.1 [-3.0, +3.1] | -4.9 [-8.9, -1.2] | 1.8% |
| Unified-position probe, corrected labels | 34.7% [31.1, 38.7] | +0.2 [-2.5, +3.4] | -4.8 [-8.2, -1.2] | 2.0% |
| Oracle: a correct candidate whenever one exists (upper bound) | 55.9% [51.8, 59.7] | +21.4 [+18.1, +24.8] | +16.4 [+12.5, +20.4] | 0.0% |

An interval of a difference that includes 0 means the two methods were not distinguished here; it is not evidence that they are equal. Under corrected grading a picked answer with an undetermined grade counts as not correct.

# Part I. Amendment 6: probes trained on the independent train split; label audit; picture checks

Amendment 6 and its addendum (2026-12-07) reinstated the train split that amendment 5 had dropped under the earlier cost cap (the first train-split run, under amendment 2, was lost at retrieval). The analysis code was committed before any train-split data was read.

**What is independent and what is not.** The probes below are trained on the train split (`AnswerableMath.csv`), and layer and C are chosen inside it. The 650 test questions and their greedy, S1 and S2 answers had all been analysed before; they are **not** unseen evaluation data.

| quantity | value |
|---|---|
| train rows | 1950 |
| train rows whose question also occurs in test, exact string | 3 |
| … after keeping letters and digits only | 4 |
| test questions that also occur in train (normalised) | 4 |
| distinct train questions (normalised) | 1948 |
| train greedy accuracy, original / corrected label | 51.6% / 38.0% |
| train answers with original / gold-blind extraction | 1725 / 1546 |
| train answers with a determined corrected label | 1939 |
| train answers cut at the 200-token limit | 240 |
| test answers with original / gold-blind extraction | 583 / 503 |

Every train-to-test result is given twice: with the original split as it is, and with the train rows removed whose question also occurs in the test split.

**Settings compared with the original code and paper** (re-checked against `LLMsKnow/src`, commit bee3ec5): same model and revision (Mistral-7B-Instruct-v0.2), same prompt, greedy decoding with max_new_tokens 200 for the train and test splits, MLP-output features of all 32 layers, `LogisticRegression` defaults, layer chosen on a train-internal validation split, test set bootstrapped per seed (seeds 0, 5, 26, 42, 63). Differences from the original run that cannot be removed: bfloat16 weights, our own generation run (the authors' generations are not published), library versions (`pip_freeze.txt`). Differences from our earlier experiments: Part A fits and scores the probe inside the 650 test questions (80/20), Parts B–G use 5-fold cross-fitting inside the test questions; here no test question is used for fitting or for any choice.

## I1. Original protocol: train on the train split, score the test split (amendment 1 item 5 = E0 of amendment 2)

Layer from the train-internal validation split (20% of the train rows, 5 seeds), LogisticRegression defaults (C = 1), probe fitted on the train rows, test set bootstrapped once per seed (probe.py). test_auc_mean/std = the original reporting; test_auc_full with a 95% bootstrap interval is added. exact_o / eoq with the original validity are the E0 rows; A-D are the E3-A conditions.

Paper values (Table 1 of the paper, Math, Mistral-7B-Instruct): exact-answer probe 0.92, end-of-question probe 0.72, minimum logit of the exact answer 0.71. The preregistered RQ1 verdict (probe fitted inside the test split, 80/20) is unchanged and stays in Part A; these rows are the protocol of the original code.

### original split as is (all train rows) (1950 train rows)

| probe | layer (train-internal validation) | validation AUC | n train | n test | test AUC, 5 seeds (original reporting) | test AUC, all test items [95% CI] | paper | ours − paper | within 0.05 | test AUC without test questions that occur in train |
|---|---|---|---|---|---|---|---|---|---|---|
| Exact-answer probe, original extraction | 10 | 0.972 | 1725 | 583 | 0.969 ± 0.008 | 0.973 [0.958, 0.986] | 0.920 | +0.049 | yes | 0.973 (n = 579) |
| End-of-question probe (questions valid under original extraction) | 30 | 0.701 | 1725 | 583 | 0.650 ± 0.029 | 0.648 [0.602, 0.692] | 0.720 | -0.070 | no | 0.646 (n = 579) |
| Exact-answer probe, gold-blind extraction | 14 | 0.734 | 1546 | 503 | 0.783 ± 0.015 | 0.782 [0.740, 0.822] | 0.920 | -0.137 | no | 0.781 (n = 501) |
| End-of-question probe (questions valid under gold-blind extraction) | 24 | 0.709 | 1546 | 503 | 0.674 ± 0.022 | 0.682 [0.637, 0.729] | 0.720 | -0.046 | yes | 0.680 (n = 501) |

| baseline (no training) | n test | test AUC, 5 seeds | test AUC, all test items | paper | ours − paper |
|---|---|---|---|---|---|
| Minimum logit of the exact-answer tokens, original extraction | 583 | 0.710 ± 0.024 | 0.711 | 0.710 | +0.000 |
| Minimum probability of the exact-answer tokens, original extraction | 583 | 0.773 ± 0.003 | 0.784 | n/a | n/a |
| Minimum logit of the exact-answer tokens, gold-blind extraction | 503 | 0.559 ± 0.030 | 0.537 | 0.710 | -0.151 |
| Minimum probability of the exact-answer tokens, gold-blind extraction | 503 | 0.598 ± 0.018 | 0.584 | n/a | n/a |

### train rows whose question also occurs in test removed (1946 train rows)

| probe | layer (train-internal validation) | validation AUC | n train | n test | test AUC, 5 seeds (original reporting) | test AUC, all test items [95% CI] | paper | ours − paper | within 0.05 | test AUC without test questions that occur in train |
|---|---|---|---|---|---|---|---|---|---|---|
| Exact-answer probe, original extraction | 10 | 0.972 | 1721 | 583 | 0.969 ± 0.007 | 0.973 [0.958, 0.986] | 0.920 | +0.049 | yes | 0.973 (n = 579) |
| End-of-question probe (questions valid under original extraction) | 30 | 0.701 | 1721 | 583 | 0.649 ± 0.029 | 0.647 [0.600, 0.691] | 0.720 | -0.071 | no | 0.646 (n = 579) |
| Exact-answer probe, gold-blind extraction | 14 | 0.734 | 1543 | 503 | 0.782 ± 0.016 | 0.781 [0.739, 0.821] | 0.920 | -0.138 | no | 0.780 (n = 501) |
| End-of-question probe (questions valid under gold-blind extraction) | 24 | 0.710 | 1543 | 503 | 0.674 ± 0.022 | 0.681 [0.635, 0.727] | 0.720 | -0.046 | yes | 0.680 (n = 501) |

| baseline (no training) | n test | test AUC, 5 seeds | test AUC, all test items | paper | ours − paper |
|---|---|---|---|---|---|
| Minimum logit of the exact-answer tokens, original extraction | 583 | 0.710 ± 0.024 | 0.711 | 0.710 | +0.000 |
| Minimum probability of the exact-answer tokens, original extraction | 583 | 0.773 ± 0.003 | 0.784 | n/a | n/a |
| Minimum logit of the exact-answer tokens, gold-blind extraction | 503 | 0.559 ± 0.030 | 0.537 | 0.710 | -0.151 |
| Minimum probability of the exact-answer tokens, gold-blind extraction | 503 | 0.598 ± 0.018 | 0.584 | n/a | n/a |

## I2. E3-A conditions trained on the train split (original-protocol layer choice)

A original label x original extraction, B corrected label x original extraction, C original label x gold-blind, D corrected label x gold-blind. The original extraction locates the token with the gold answer when the answer was graded correct, at evaluation time too, and that position was made with the original grading (also in cell B). The comparison does not separate 'finding the token more precisely' from 'choosing the token with knowledge of the answer'.

### original split as is (all train rows)

| condition | label | extraction | layer | n train | valid test items | excluded test items | test AUC, 5 seeds | test AUC, own valid items [95% CI] | test AUC on the 503 common items [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| A | original | original | 10 | 1725 | 583 | 67 | 0.969 ± 0.008 | 0.973 [0.958, 0.986] | 0.972 [0.956, 0.985] |
| B | corrected | original | 15 | 1719 | 583 | 67 | 0.909 ± 0.009 | 0.904 [0.878, 0.927] | 0.915 [0.890, 0.938] |
| C | original | gold-blind | 14 | 1546 | 503 | 147 | 0.783 ± 0.015 | 0.782 [0.740, 0.822] | 0.782 [0.740, 0.822] |
| D | corrected | gold-blind | 17 | 1540 | 503 | 147 | 0.784 ± 0.016 | 0.789 [0.750, 0.828] | 0.789 [0.750, 0.828] |

Common items = both extractions valid and corrected label determined. Test items without gold-blind extraction: 147; without original extraction: 67; corrected label undetermined: 0 (these sets overlap).

| paired difference on the common items | ΔAUC | 95% CI | p | p (Holm) | reading |
|---|---|---|---|---|---|
| A-B | +0.057 | [+0.034, +0.082] | <0.001 | <0.001 | interval excludes 0 |
| A-C | +0.191 | [+0.149, +0.232] | <0.001 | <0.001 | interval excludes 0 |
| A-D | +0.183 | [+0.143, +0.225] | <0.001 | <0.001 | interval excludes 0 |
| B-D | +0.126 | [+0.086, +0.169] | <0.001 | <0.001 | interval excludes 0 |
| C-D | -0.008 | [-0.050, +0.036] | 0.750 | 0.750 | not distinguished |
| interaction (A-B)-(C-D) | +0.065 | [+0.015, +0.113] | 0.010 | 0.020 | interval excludes 0 |

### train rows whose question also occurs in test removed

| condition | label | extraction | layer | n train | valid test items | excluded test items | test AUC, 5 seeds | test AUC, own valid items [95% CI] | test AUC on the 503 common items [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| A | original | original | 10 | 1721 | 583 | 67 | 0.969 ± 0.007 | 0.973 [0.958, 0.986] | 0.972 [0.956, 0.985] |
| B | corrected | original | 15 | 1715 | 583 | 67 | 0.908 ± 0.009 | 0.904 [0.878, 0.927] | 0.916 [0.890, 0.938] |
| C | original | gold-blind | 14 | 1543 | 503 | 147 | 0.782 ± 0.016 | 0.781 [0.739, 0.821] | 0.781 [0.739, 0.821] |
| D | corrected | gold-blind | 14 | 1537 | 503 | 147 | 0.775 ± 0.015 | 0.785 [0.744, 0.824] | 0.785 [0.744, 0.824] |

Common items = both extractions valid and corrected label determined. Test items without gold-blind extraction: 147; without original extraction: 67; corrected label undetermined: 0 (these sets overlap).

| paired difference on the common items | ΔAUC | 95% CI | p | p (Holm) | reading |
|---|---|---|---|---|---|
| A-B | +0.057 | [+0.033, +0.081] | <0.001 | <0.001 | interval excludes 0 |
| A-C | +0.191 | [+0.149, +0.233] | <0.001 | <0.001 | interval excludes 0 |
| A-D | +0.188 | [+0.148, +0.232] | <0.001 | <0.001 | interval excludes 0 |
| B-D | +0.131 | [+0.088, +0.176] | <0.001 | <0.001 | interval excludes 0 |
| C-D | -0.004 | [-0.042, +0.035] | 0.859 | 0.859 | not distinguished |
| interaction (A-B)-(C-D) | +0.060 | [+0.016, +0.106] | 0.005 | 0.010 | interval excludes 0 |

## I3. Factorial extraction × label with every choice made inside the train split

Layer and C chosen by 5-fold AUROC inside the train split (question groups kept together); the test questions are not used for any choice. Candidate layers are limited to the layers stored for the evaluation target (see candidate_layers).

A probe is fitted for each extraction (5) and training label (2). 'eval' is the label used to score it. No verdict is attached to this block. An interval that includes 0 is reported as 'not distinguished', never as 'equal'.

### original split as is (all train rows) (1950 train rows)

**Layer and C chosen inside train.**

| extraction | train label | n train | train accuracy | candidates (greedy target) | layer | C | train 5-fold AUC | candidate layers (S1 target) | layer | C | train 5-fold AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| original (gold-located for correct answers) | original | 1725 | 58.3% | 32 layers | 29 | 1.0 | 0.970 | 30 | 30 | 1.0 | 0.968 |
| original (gold-located for correct answers) | corrected | 1719 | 42.7% | 32 layers | 14 | 1.0 | 0.900 | 30 | 30 | 0.1 | 0.890 |
| gold-blind (same extractor for all) | original | 1546 | 53.5% | 32 layers | 14 | 1.0 | 0.720 | 12, 13, 14, 15, 16, 30 | 14 | 1.0 | 0.720 |
| gold-blind (same extractor for all) | corrected | 1540 | 41.8% | 32 layers | 14 | 1.0 | 0.746 | 12, 13, 14, 15, 16, 30 | 14 | 1.0 | 0.746 |
| unified: last generated token | original | 1950 | 51.6% | 6 layers | 14 | 1.0 | 0.757 | 14, 30 | 14 | 1.0 | 0.757 |
| unified: last generated token | corrected | 1939 | 38.0% | 6 layers | 14 | 1.0 | 0.791 | 14, 30 | 14 | 1.0 | 0.791 |
| unified: last token of the first line | original | 1950 | 51.6% | 6 layers | 16 | 1.0 | 0.706 | 14, 30 | 14 | 1.0 | 0.695 |
| unified: last token of the first line | corrected | 1939 | 38.0% | 6 layers | 14 | 1.0 | 0.740 | 14, 30 | 14 | 1.0 | 0.740 |
| unified: mean over the first line | original | 1950 | 51.6% | 6 layers | 30 | 1.0 | 0.734 | 14, 30 | 30 | 1.0 | 0.734 |
| unified: mean over the first line | corrected | 1939 | 38.0% | 6 layers | 30 | 1.0 | 0.761 | 14, 30 | 30 | 1.0 | 0.761 |

**Greedy test answers (650): coverage.**

| extraction | answers | with a score | missing | coverage | with a score and a determined corrected label |
|---|---|---|---|---|---|
| original (gold-located for correct answers) | 650 | 583 | 67 | 89.7% | 583 |
| gold-blind (same extractor for all) | 650 | 503 | 147 | 77.4% | 503 |
| unified: last generated token | 650 | 650 | 0 | 100.0% | 650 |
| unified: last token of the first line | 650 | 650 | 0 | 100.0% | 650 |
| unified: mean over the first line | 650 | 650 | 0 | 100.0% | 650 |

Common set (both extraction paths valid, corrected label determined): 503 of 650 answers. Without gold-blind extraction 147, without original extraction 67, corrected label undetermined 0 (overlapping).

**Each extraction on its own valid answers (pooled AUROC [95% CI]).**

| extraction | evaluation label | n | probe trained on original labels | probe trained on corrected labels | best baseline on the same items |
|---|---|---|---|---|---|
| original (gold-located for correct answers) | original | 583 | 0.981 [0.969, 0.991] | 0.936 [0.915, 0.954] | min_prob (original span): 0.784 |
| original (gold-located for correct answers) | corrected | 583 | 0.801 [0.764, 0.835] | 0.907 [0.882, 0.930] | min_prob (original span): 0.662 |
| gold-blind (same extractor for all) | original | 503 | 0.782 [0.740, 0.822] | 0.746 [0.702, 0.788] | answer_string (train split): 0.677 |
| gold-blind (same extractor for all) | corrected | 503 | 0.752 [0.710, 0.792] | 0.787 [0.746, 0.826] | answer_string (train split): 0.637 |
| unified: last generated token | original | 650 | 0.755 [0.718, 0.790] | 0.694 [0.653, 0.732] | mean_logprob (whole answer): 0.544 |
| unified: last generated token | corrected | 650 | 0.744 [0.706, 0.782] | 0.804 [0.769, 0.836] | mean_logprob (whole answer): 0.648 |
| unified: last token of the first line | original | 650 | 0.739 [0.700, 0.775] | 0.669 [0.627, 0.708] | mean_logprob (whole answer): 0.544 |
| unified: last token of the first line | corrected | 650 | 0.703 [0.664, 0.742] | 0.758 [0.721, 0.795] | mean_logprob (whole answer): 0.648 |
| unified: mean over the first line | original | 650 | 0.743 [0.704, 0.782] | 0.696 [0.655, 0.736] | mean_logprob (whole answer): 0.544 |
| unified: mean over the first line | corrected | 650 | 0.738 [0.700, 0.776] | 0.772 [0.734, 0.807] | mean_logprob (whole answer): 0.648 |

**Common set (503 answers), pooled AUROC [95% CI].**

| extraction | train orig / eval orig | train corr / eval corr | train corr / eval orig | train orig / eval corr |
|---|---|---|---|---|
| original (gold-located for correct answers) | 0.981 [0.968, 0.990] | 0.918 [0.893, 0.941] | 0.941 [0.921, 0.960] | 0.848 [0.813, 0.880] |
| gold-blind (same extractor for all) | 0.782 [0.740, 0.822] | 0.787 [0.746, 0.826] | 0.746 [0.702, 0.788] | 0.752 [0.710, 0.792] |
| unified: last generated token | 0.762 [0.720, 0.800] | 0.793 [0.753, 0.830] | 0.712 [0.668, 0.755] | 0.737 [0.694, 0.777] |
| unified: last token of the first line | 0.750 [0.709, 0.791] | 0.766 [0.723, 0.806] | 0.694 [0.647, 0.739] | 0.709 [0.663, 0.750] |
| unified: mean over the first line | 0.763 [0.722, 0.805] | 0.790 [0.751, 0.829] | 0.722 [0.679, 0.767] | 0.751 [0.709, 0.794] |

| baseline on the common set | eval orig | eval corr |
|---|---|---|
| answer_string (train split) | 0.677 | 0.637 |
| mean_logprob (gold_blind span) | 0.578 | 0.631 |
| mean_logprob (whole answer) | 0.569 | 0.636 |
| min_logit (gold_blind span) | 0.537 | 0.576 |
| min_logit (whole answer) | 0.529 | 0.596 |
| min_prob (gold_blind span) | 0.584 | 0.633 |
| min_prob (whole answer) | 0.525 | 0.596 |

**Paired differences on the common set (pooled AUROC; Holm over this bundle).**

| difference | ΔAUC | 95% CI | p | p (Holm) | reading |
|---|---|---|---|---|---|
| extraction: original - gold_blind | orig | +0.199 | [+0.158, +0.240] | <0.001 | <0.001 | interval excludes 0 |
| extraction: last_token - gold_blind | orig | -0.020 | [-0.056, +0.015] | 0.274 | 1.000 | not distinguished |
| extraction: line_end - gold_blind | orig | -0.031 | [-0.075, +0.015] | 0.150 | 1.000 | not distinguished |
| extraction: line_mean - gold_blind | orig | -0.019 | [-0.065, +0.030] | 0.434 | 1.000 | not distinguished |
| extraction: original - gold_blind | corr | +0.132 | [+0.089, +0.174] | <0.001 | <0.001 | interval excludes 0 |
| extraction: last_token - gold_blind | corr | +0.006 | [-0.028, +0.041] | 0.726 | 1.000 | not distinguished |
| extraction: line_end - gold_blind | corr | -0.021 | [-0.061, +0.018] | 0.303 | 1.000 | not distinguished |
| extraction: line_mean - gold_blind | corr | +0.004 | [-0.039, +0.047] | 0.871 | 1.000 | not distinguished |
| label, train and eval: corr - orig | original | -0.062 | [-0.088, -0.039] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | original | eval orig | -0.039 | [-0.058, -0.022] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | original | eval corr | +0.071 | [+0.043, +0.102] | <0.001 | <0.001 | interval excludes 0 |
| label, train and eval: corr - orig | gold_blind | +0.005 | [-0.033, +0.043] | 0.805 | 1.000 | not distinguished |
| label, train only: corr - orig | gold_blind | eval orig | -0.035 | [-0.064, -0.010] | 0.006 | 0.090 | interval excludes 0 |
| label, train only: corr - orig | gold_blind | eval corr | +0.035 | [+0.007, +0.062] | 0.010 | 0.126 | interval excludes 0 |
| label, train and eval: corr - orig | last_token | +0.031 | [-0.005, +0.068] | 0.099 | 0.990 | not distinguished |
| label, train only: corr - orig | last_token | eval orig | -0.049 | [-0.084, -0.019] | 0.002 | 0.038 | interval excludes 0 |
| label, train only: corr - orig | last_token | eval corr | +0.056 | [+0.027, +0.086] | <0.001 | <0.001 | interval excludes 0 |
| label, train and eval: corr - orig | line_end | +0.016 | [-0.027, +0.057] | 0.488 | 1.000 | not distinguished |
| label, train only: corr - orig | line_end | eval orig | -0.056 | [-0.099, -0.015] | 0.005 | 0.080 | interval excludes 0 |
| label, train only: corr - orig | line_end | eval corr | +0.056 | [+0.014, +0.098] | 0.009 | 0.126 | interval excludes 0 |
| label, train and eval: corr - orig | line_mean | +0.028 | [-0.012, +0.066] | 0.182 | 1.000 | not distinguished |
| label, train only: corr - orig | line_mean | eval orig | -0.041 | [-0.069, -0.014] | 0.002 | 0.038 | interval excludes 0 |
| label, train only: corr - orig | line_mean | eval corr | +0.039 | [+0.009, +0.070] | 0.014 | 0.154 | interval excludes 0 |
| probe - best baseline | original | orig | +0.303 | [+0.257, +0.351] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | gold_blind | orig | +0.104 | [+0.053, +0.154] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | last_token | orig | +0.084 | [+0.032, +0.133] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | line_end | orig | +0.073 | [+0.018, +0.127] | 0.009 | 0.126 | interval excludes 0 |
| probe - best baseline | line_mean | orig | +0.085 | [+0.026, +0.143] | 0.003 | 0.051 | interval excludes 0 |
| probe - best baseline | original | corr | +0.282 | [+0.233, +0.334] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | gold_blind | corr | +0.150 | [+0.090, +0.209] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | last_token | corr | +0.156 | [+0.101, +0.213] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | line_end | corr | +0.129 | [+0.068, +0.188] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | line_mean | corr | +0.154 | [+0.096, +0.211] | <0.001 | <0.001 | interval excludes 0 |

**2×2 on the common set (503 answers).** A 0.981, B 0.918, C 0.782, D 0.787.

| 2×2 difference | ΔAUC | 95% CI | p | p (Holm) | reading |
|---|---|---|---|---|---|
| A-B | +0.062 | [+0.039, +0.088] | <0.001 | <0.001 | interval excludes 0 |
| A-C | +0.199 | [+0.158, +0.240] | <0.001 | <0.001 | interval excludes 0 |
| A-D | +0.194 | [+0.155, +0.236] | <0.001 | <0.001 | interval excludes 0 |
| B-D | +0.132 | [+0.089, +0.174] | <0.001 | <0.001 | interval excludes 0 |
| C-D | -0.005 | [-0.043, +0.033] | 0.805 | 0.805 | not distinguished |
| interaction (A-B)-(C-D) | +0.067 | [+0.024, +0.113] | 0.002 | 0.004 | interval excludes 0 |

**S1 sampled answers (19,500): coverage.**

| extraction | answers | with a score | missing | coverage | with a score and a determined corrected label |
|---|---|---|---|---|---|
| original (gold-located for correct answers) | 19500 | 12123 | 7377 | 62.2% | 12067 |
| gold-blind (same extractor for all) | 19500 | 10657 | 8843 | 54.7% | 10601 |
| unified: last generated token | 19500 | 19500 | 0 | 100.0% | 15999 |
| unified: last token of the first line | 19500 | 19500 | 0 | 100.0% | 15999 |
| unified: mean over the first line | 19500 | 19500 | 0 | 100.0% | 15999 |

Common set (both extraction paths valid, corrected label determined): 10601 of 19500 answers. Without gold-blind extraction 8843, without original extraction 7377, corrected label undetermined 3501 (overlapping).

**Each extraction on its own valid answers (AUROC [95% CI]); probe trained on the evaluation label.**

| extraction | label (train = eval) | answers | questions | questions with both classes | pooled | within-question | between-question | best baseline by within-question AUROC on the same answers |
|---|---|---|---|---|---|---|---|---|
| original (gold-located for correct answers) | original | 12123 | 618 | 303 | 0.956 [0.945, 0.965] | 0.885 [0.859, 0.910] | 0.939 [0.921, 0.956] | min_prob (original span): within 0.698, pooled 0.799 |
| original (gold-located for correct answers) | corrected | 12067 | 614 | 317 | 0.909 [0.891, 0.925] | 0.769 [0.735, 0.800] | 0.934 [0.914, 0.952] | min_prob (original span): within 0.614, pooled 0.680 |
| gold-blind (same extractor for all) | original | 10657 | 608 | 282 | 0.762 [0.730, 0.793] | 0.613 [0.577, 0.647] | 0.772 [0.736, 0.808] | answer_string (train split): within 0.596, pooled 0.661 |
| gold-blind (same extractor for all) | corrected | 10601 | 603 | 262 | 0.791 [0.758, 0.822] | 0.718 [0.680, 0.752] | 0.820 [0.781, 0.857] | mean_logprob (gold_blind span): within 0.576, pooled 0.656 |
| unified: last generated token | original | 19500 | 650 | 391 | 0.770 [0.749, 0.792] | 0.648 [0.623, 0.672] | 0.839 [0.807, 0.869] | mean_logprob (whole answer): within 0.544, pooled 0.551 |
| unified: last generated token | corrected | 15999 | 641 | 335 | 0.813 [0.787, 0.834] | 0.648 [0.618, 0.676] | 0.888 [0.859, 0.914] | mean_logprob (whole answer): within 0.563, pooled 0.633 |
| unified: last token of the first line | original | 19500 | 650 | 391 | 0.724 [0.698, 0.749] | 0.550 [0.525, 0.576] | 0.791 [0.756, 0.824] | mean_logprob (whole answer): within 0.544, pooled 0.551 |
| unified: last token of the first line | corrected | 15999 | 641 | 335 | 0.758 [0.728, 0.786] | 0.594 [0.562, 0.624] | 0.834 [0.794, 0.869] | mean_logprob (whole answer): within 0.563, pooled 0.633 |
| unified: mean over the first line | original | 19500 | 650 | 391 | 0.739 [0.712, 0.765] | 0.610 [0.582, 0.636] | 0.782 [0.748, 0.815] | mean_logprob (whole answer): within 0.544, pooled 0.551 |
| unified: mean over the first line | corrected | 15999 | 641 | 335 | 0.778 [0.746, 0.805] | 0.637 [0.606, 0.667] | 0.822 [0.780, 0.859] | mean_logprob (whole answer): within 0.563, pooled 0.633 |

**Common set (10601 answers, 603 questions).**

| extraction | train / eval label | pooled | within-question | between-question |
|---|---|---|---|---|
| original (gold-located for correct answers) | original / original | 0.954 [0.942, 0.964] | 0.884 [0.856, 0.911] | 0.930 [0.910, 0.948] |
| original (gold-located for correct answers) | corrected / corrected | 0.927 [0.909, 0.942] | 0.794 [0.756, 0.829] | 0.941 [0.923, 0.958] |
| original (gold-located for correct answers) | corrected / original | 0.922 [0.906, 0.938] | 0.860 [0.829, 0.888] | 0.894 [0.868, 0.919] |
| original (gold-located for correct answers) | original / corrected | 0.840 [0.813, 0.866] | 0.741 [0.702, 0.777] | 0.856 [0.826, 0.885] |
| gold-blind (same extractor for all) | original / original | 0.763 [0.729, 0.796] | 0.614 [0.579, 0.648] | 0.774 [0.738, 0.811] |
| gold-blind (same extractor for all) | corrected / corrected | 0.791 [0.758, 0.822] | 0.718 [0.680, 0.752] | 0.820 [0.781, 0.857] |
| gold-blind (same extractor for all) | corrected / original | 0.740 [0.708, 0.773] | 0.630 [0.597, 0.662] | 0.743 [0.704, 0.783] |
| gold-blind (same extractor for all) | original / corrected | 0.749 [0.712, 0.785] | 0.693 [0.655, 0.730] | 0.769 [0.727, 0.808] |
| unified: last generated token | original / original | 0.774 [0.743, 0.805] | 0.607 [0.573, 0.640] | 0.811 [0.777, 0.844] |
| unified: last generated token | corrected / corrected | 0.802 [0.772, 0.831] | 0.651 [0.615, 0.688] | 0.856 [0.823, 0.888] |
| unified: last generated token | corrected / original | 0.722 [0.688, 0.757] | 0.582 [0.546, 0.618] | 0.745 [0.707, 0.783] |
| unified: last generated token | original / corrected | 0.757 [0.724, 0.788] | 0.622 [0.585, 0.656] | 0.813 [0.777, 0.847] |
| unified: last token of the first line | original / original | 0.763 [0.731, 0.795] | 0.583 [0.544, 0.618] | 0.792 [0.756, 0.826] |
| unified: last token of the first line | corrected / corrected | 0.775 [0.741, 0.807] | 0.621 [0.582, 0.657] | 0.820 [0.783, 0.855] |
| unified: last token of the first line | corrected / original | 0.709 [0.673, 0.745] | 0.563 [0.525, 0.600] | 0.714 [0.675, 0.754] |
| unified: last token of the first line | original / corrected | 0.730 [0.693, 0.765] | 0.570 [0.532, 0.606] | 0.771 [0.728, 0.810] |
| unified: mean over the first line | original / original | 0.778 [0.745, 0.810] | 0.656 [0.618, 0.689] | 0.776 [0.739, 0.811] |
| unified: mean over the first line | corrected / corrected | 0.804 [0.769, 0.834] | 0.677 [0.638, 0.713] | 0.812 [0.774, 0.845] |
| unified: mean over the first line | corrected / original | 0.727 [0.691, 0.762] | 0.605 [0.569, 0.640] | 0.716 [0.675, 0.755] |
| unified: mean over the first line | original / corrected | 0.767 [0.733, 0.800] | 0.654 [0.614, 0.689] | 0.775 [0.736, 0.812] |

| baseline on the common set | eval label | pooled | within-question | between-question |
|---|---|---|---|---|
| mean_logprob (gold_blind span) | original | 0.632 | 0.552 | 0.597 |
| min_prob (gold_blind span) | original | 0.635 | 0.546 | 0.621 |
| min_logit (gold_blind span) | original | 0.583 | 0.545 | 0.565 |
| mean_logprob (whole answer) | original | 0.526 | 0.540 | 0.534 |
| min_prob (whole answer) | original | 0.524 | 0.492 | 0.584 |
| min_logit (whole answer) | original | 0.514 | 0.460 | 0.575 |
| answer_string (train split) | original | 0.660 | 0.594 | 0.680 |
| mean_logprob (gold_blind span) | corrected | 0.656 | 0.576 | 0.659 |
| min_prob (gold_blind span) | corrected | 0.657 | 0.566 | 0.682 |
| min_logit (gold_blind span) | corrected | 0.610 | 0.562 | 0.640 |
| mean_logprob (whole answer) | corrected | 0.599 | 0.550 | 0.667 |
| min_prob (whole answer) | corrected | 0.600 | 0.505 | 0.722 |
| min_logit (whole answer) | corrected | 0.600 | 0.528 | 0.694 |
| answer_string (train split) | corrected | 0.639 | 0.567 | 0.685 |

**Paired differences on the common set (within-question AUROC; Holm over this bundle).**

| difference | ΔAUC | 95% CI | p | p (Holm) | reading |
|---|---|---|---|---|---|
| extraction: original - gold_blind | orig | +0.270 | [+0.227, +0.312] | <0.001 | <0.001 | interval excludes 0 |
| extraction: last_token - gold_blind | orig | -0.006 | [-0.047, +0.034] | 0.736 | 1.000 | not distinguished |
| extraction: line_end - gold_blind | orig | -0.031 | [-0.076, +0.011] | 0.149 | 1.000 | not distinguished |
| extraction: line_mean - gold_blind | orig | +0.042 | [-0.006, +0.086] | 0.085 | 0.850 | not distinguished |
| extraction: original - gold_blind | corr | +0.077 | [+0.028, +0.124] | 0.003 | 0.060 | interval excludes 0 |
| extraction: last_token - gold_blind | corr | -0.067 | [-0.104, -0.026] | <0.001 | <0.001 | interval excludes 0 |
| extraction: line_end - gold_blind | corr | -0.097 | [-0.137, -0.054] | <0.001 | <0.001 | interval excludes 0 |
| extraction: line_mean - gold_blind | corr | -0.041 | [-0.081, -0.001] | 0.044 | 0.660 | interval excludes 0 |
| label, train and eval: corr - orig | original | -0.089 | [-0.126, -0.054] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | original | eval orig | -0.024 | [-0.048, -0.001] | 0.038 | 0.608 | interval excludes 0 |
| label, train only: corr - orig | original | eval corr | +0.054 | [+0.026, +0.085] | <0.001 | <0.001 | interval excludes 0 |
| label, train and eval: corr - orig | gold_blind | +0.104 | [+0.064, +0.142] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | gold_blind | eval orig | +0.016 | [-0.010, +0.045] | 0.254 | 1.000 | not distinguished |
| label, train only: corr - orig | gold_blind | eval corr | +0.024 | [-0.001, +0.050] | 0.062 | 0.806 | not distinguished |
| label, train and eval: corr - orig | last_token | +0.044 | [+0.004, +0.082] | 0.028 | 0.476 | interval excludes 0 |
| label, train only: corr - orig | last_token | eval orig | -0.025 | [-0.052, +0.002] | 0.077 | 0.847 | not distinguished |
| label, train only: corr - orig | last_token | eval corr | +0.029 | [+0.004, +0.054] | 0.025 | 0.450 | interval excludes 0 |
| label, train and eval: corr - orig | line_end | +0.038 | [-0.003, +0.077] | 0.064 | 0.806 | not distinguished |
| label, train only: corr - orig | line_end | eval orig | -0.019 | [-0.048, +0.009] | 0.192 | 1.000 | not distinguished |
| label, train only: corr - orig | line_end | eval corr | +0.051 | [+0.024, +0.077] | <0.001 | <0.001 | interval excludes 0 |
| label, train and eval: corr - orig | line_mean | +0.021 | [-0.015, +0.059] | 0.261 | 1.000 | not distinguished |
| label, train only: corr - orig | line_mean | eval orig | -0.051 | [-0.077, -0.025] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | line_mean | eval corr | +0.023 | [+0.000, +0.048] | 0.050 | 0.700 | interval excludes 0 |
| probe - best baseline | original | orig | +0.290 | [+0.241, +0.337] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | gold_blind | orig | +0.020 | [-0.028, +0.072] | 0.422 | 1.000 | not distinguished |
| probe - best baseline | last_token | orig | +0.013 | [-0.032, +0.062] | 0.582 | 1.000 | not distinguished |
| probe - best baseline | line_end | orig | -0.011 | [-0.054, +0.036] | 0.675 | 1.000 | not distinguished |
| probe - best baseline | line_mean | orig | +0.062 | [+0.013, +0.114] | 0.014 | 0.266 | interval excludes 0 |
| probe - best baseline | original | corr | +0.219 | [+0.169, +0.268] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | gold_blind | corr | +0.142 | [+0.094, +0.192] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | last_token | corr | +0.075 | [+0.026, +0.126] | 0.001 | 0.021 | interval excludes 0 |
| probe - best baseline | line_end | corr | +0.045 | [-0.008, +0.098] | 0.097 | 0.873 | not distinguished |
| probe - best baseline | line_mean | corr | +0.101 | [+0.054, +0.151] | <0.001 | <0.001 | interval excludes 0 |

**Paired differences on the common set (pooled AUROC; Holm over this bundle).**

| difference | ΔAUC | 95% CI | p | p (Holm) | reading |
|---|---|---|---|---|---|
| extraction: original - gold_blind | orig | +0.191 | [+0.156, +0.224] | <0.001 | <0.001 | interval excludes 0 |
| extraction: last_token - gold_blind | orig | +0.012 | [-0.014, +0.037] | 0.352 | 1.000 | not distinguished |
| extraction: line_end - gold_blind | orig | +0.001 | [-0.027, +0.028] | 0.942 | 1.000 | not distinguished |
| extraction: line_mean - gold_blind | orig | +0.015 | [-0.015, +0.046] | 0.315 | 1.000 | not distinguished |
| extraction: original - gold_blind | corr | +0.136 | [+0.103, +0.168] | <0.001 | <0.001 | interval excludes 0 |
| extraction: last_token - gold_blind | corr | +0.011 | [-0.013, +0.038] | 0.395 | 1.000 | not distinguished |
| extraction: line_end - gold_blind | corr | -0.016 | [-0.041, +0.011] | 0.264 | 1.000 | not distinguished |
| extraction: line_mean - gold_blind | corr | +0.013 | [-0.021, +0.046] | 0.458 | 1.000 | not distinguished |
| label, train and eval: corr - orig | original | -0.027 | [-0.044, -0.011] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | original | eval orig | -0.032 | [-0.043, -0.021] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | original | eval corr | +0.087 | [+0.066, +0.109] | <0.001 | <0.001 | interval excludes 0 |
| label, train and eval: corr - orig | gold_blind | +0.028 | [+0.001, +0.054] | 0.041 | 0.369 | interval excludes 0 |
| label, train only: corr - orig | gold_blind | eval orig | -0.022 | [-0.044, -0.001] | 0.035 | 0.350 | interval excludes 0 |
| label, train only: corr - orig | gold_blind | eval corr | +0.042 | [+0.020, +0.064] | <0.001 | <0.001 | interval excludes 0 |
| label, train and eval: corr - orig | last_token | +0.028 | [+0.005, +0.049] | 0.018 | 0.198 | interval excludes 0 |
| label, train only: corr - orig | last_token | eval orig | -0.052 | [-0.073, -0.032] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | last_token | eval corr | +0.045 | [+0.026, +0.065] | <0.001 | <0.001 | interval excludes 0 |
| label, train and eval: corr - orig | line_end | +0.011 | [-0.013, +0.036] | 0.351 | 1.000 | not distinguished |
| label, train only: corr - orig | line_end | eval orig | -0.055 | [-0.077, -0.033] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | line_end | eval corr | +0.045 | [+0.024, +0.067] | <0.001 | <0.001 | interval excludes 0 |
| label, train and eval: corr - orig | line_mean | +0.026 | [-0.006, +0.054] | 0.095 | 0.760 | not distinguished |
| label, train only: corr - orig | line_mean | eval orig | -0.051 | [-0.075, -0.027] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | line_mean | eval corr | +0.036 | [+0.010, +0.061] | 0.011 | 0.132 | interval excludes 0 |
| probe - best baseline | original | orig | +0.294 | [+0.253, +0.335] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | gold_blind | orig | +0.103 | [+0.062, +0.146] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | last_token | orig | +0.114 | [+0.075, +0.156] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | line_end | orig | +0.104 | [+0.062, +0.145] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | line_mean | orig | +0.118 | [+0.073, +0.165] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | original | corr | +0.271 | [+0.238, +0.307] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | gold_blind | corr | +0.135 | [+0.093, +0.178] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | last_token | corr | +0.146 | [+0.106, +0.189] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | line_end | corr | +0.119 | [+0.075, +0.165] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | line_mean | corr | +0.148 | [+0.110, +0.186] | <0.001 | <0.001 | interval excludes 0 |

**2×2 on the common set (10601 answers).**

| cell | pooled | within-question | between-question |
|---|---|---|---|
| A | 0.954 [0.942, 0.964] | 0.884 [0.856, 0.911] | 0.930 [0.910, 0.948] |
| B | 0.927 [0.909, 0.942] | 0.794 [0.756, 0.829] | 0.941 [0.923, 0.958] |
| C | 0.763 [0.729, 0.796] | 0.614 [0.579, 0.648] | 0.774 [0.738, 0.811] |
| D | 0.791 [0.758, 0.822] | 0.718 [0.680, 0.752] | 0.820 [0.781, 0.857] |

| 2×2 difference (within-question) | ΔAUC | 95% CI | p | p (Holm) | reading |
|---|---|---|---|---|---|
| A-B | +0.089 | [+0.054, +0.126] | <0.001 | <0.001 | interval excludes 0 |
| A-C | +0.270 | [+0.227, +0.312] | <0.001 | <0.001 | interval excludes 0 |
| A-D | +0.166 | [+0.123, +0.211] | <0.001 | <0.001 | interval excludes 0 |
| B-D | +0.077 | [+0.028, +0.124] | 0.003 | 0.003 | interval excludes 0 |
| C-D | -0.104 | [-0.142, -0.064] | <0.001 | <0.001 | interval excludes 0 |
| interaction (A-B)-(C-D) | +0.193 | [+0.141, +0.244] | <0.001 | <0.001 | interval excludes 0 |

| 2×2 difference (pooled) | ΔAUC | 95% CI | p | p (Holm) | reading |
|---|---|---|---|---|---|
| A-B | +0.027 | [+0.011, +0.044] | <0.001 | <0.001 | interval excludes 0 |
| A-C | +0.191 | [+0.156, +0.224] | <0.001 | <0.001 | interval excludes 0 |
| A-D | +0.163 | [+0.129, +0.196] | <0.001 | <0.001 | interval excludes 0 |
| B-D | +0.136 | [+0.103, +0.168] | <0.001 | <0.001 | interval excludes 0 |
| C-D | -0.028 | [-0.054, -0.001] | 0.041 | 0.041 | interval excludes 0 |
| interaction (A-B)-(C-D) | +0.055 | [+0.027, +0.084] | <0.001 | <0.001 | interval excludes 0 |

A original label x original extraction, B corrected label x original extraction, C original label x gold-blind, D corrected label x gold-blind. The original extraction locates the token with the gold answer when the answer was graded correct, at evaluation time too, and that position was made with the original grading (also in cell B). The comparison does not separate 'finding the token more precisely' from 'choosing the token with knowledge of the answer'.

### train rows whose question also occurs in test removed (1946 train rows)

**Layer and C chosen inside train.**

| extraction | train label | n train | train accuracy | candidates (greedy target) | layer | C | train 5-fold AUC | candidate layers (S1 target) | layer | C | train 5-fold AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| original (gold-located for correct answers) | original | 1721 | 58.2% | 32 layers | 25 | 1.0 | 0.970 | 30 | 30 | 0.1 | 0.967 |
| original (gold-located for correct answers) | corrected | 1715 | 42.7% | 32 layers | 16 | 1.0 | 0.900 | 30 | 30 | 0.1 | 0.896 |
| gold-blind (same extractor for all) | original | 1543 | 53.4% | 32 layers | 14 | 1.0 | 0.725 | 12, 13, 14, 15, 16, 30 | 14 | 1.0 | 0.725 |
| gold-blind (same extractor for all) | corrected | 1537 | 41.8% | 32 layers | 14 | 1.0 | 0.746 | 12, 13, 14, 15, 16, 30 | 14 | 1.0 | 0.746 |
| unified: last generated token | original | 1946 | 51.5% | 6 layers | 14 | 1.0 | 0.751 | 14, 30 | 14 | 1.0 | 0.751 |
| unified: last generated token | corrected | 1935 | 37.9% | 6 layers | 14 | 1.0 | 0.788 | 14, 30 | 14 | 1.0 | 0.788 |
| unified: last token of the first line | original | 1946 | 51.5% | 6 layers | 15 | 0.1 | 0.702 | 14, 30 | 30 | 0.1 | 0.692 |
| unified: last token of the first line | corrected | 1935 | 37.9% | 6 layers | 15 | 0.1 | 0.732 | 14, 30 | 14 | 1.0 | 0.732 |
| unified: mean over the first line | original | 1946 | 51.5% | 6 layers | 15 | 1.0 | 0.738 | 14, 30 | 14 | 1.0 | 0.735 |
| unified: mean over the first line | corrected | 1935 | 37.9% | 6 layers | 16 | 1.0 | 0.768 | 14, 30 | 30 | 1.0 | 0.761 |

**Greedy test answers (650): coverage.**

| extraction | answers | with a score | missing | coverage | with a score and a determined corrected label |
|---|---|---|---|---|---|
| original (gold-located for correct answers) | 650 | 583 | 67 | 89.7% | 583 |
| gold-blind (same extractor for all) | 650 | 503 | 147 | 77.4% | 503 |
| unified: last generated token | 650 | 650 | 0 | 100.0% | 650 |
| unified: last token of the first line | 650 | 650 | 0 | 100.0% | 650 |
| unified: mean over the first line | 650 | 650 | 0 | 100.0% | 650 |

Common set (both extraction paths valid, corrected label determined): 503 of 650 answers. Without gold-blind extraction 147, without original extraction 67, corrected label undetermined 0 (overlapping).

**Each extraction on its own valid answers (pooled AUROC [95% CI]).**

| extraction | evaluation label | n | probe trained on original labels | probe trained on corrected labels | best baseline on the same items |
|---|---|---|---|---|---|
| original (gold-located for correct answers) | original | 583 | 0.978 [0.966, 0.988] | 0.932 [0.909, 0.951] | min_prob (original span): 0.784 |
| original (gold-located for correct answers) | corrected | 583 | 0.805 [0.769, 0.840] | 0.897 [0.870, 0.920] | min_prob (original span): 0.662 |
| gold-blind (same extractor for all) | original | 503 | 0.781 [0.739, 0.821] | 0.745 [0.701, 0.786] | answer_string (train split): 0.678 |
| gold-blind (same extractor for all) | corrected | 503 | 0.752 [0.710, 0.793] | 0.785 [0.744, 0.824] | answer_string (train split): 0.637 |
| unified: last generated token | original | 650 | 0.753 [0.716, 0.789] | 0.694 [0.653, 0.732] | mean_logprob (whole answer): 0.544 |
| unified: last generated token | corrected | 650 | 0.746 [0.708, 0.783] | 0.802 [0.768, 0.835] | mean_logprob (whole answer): 0.648 |
| unified: last token of the first line | original | 650 | 0.718 [0.679, 0.758] | 0.660 [0.616, 0.699] | mean_logprob (whole answer): 0.544 |
| unified: last token of the first line | corrected | 650 | 0.693 [0.655, 0.733] | 0.733 [0.694, 0.772] | mean_logprob (whole answer): 0.648 |
| unified: mean over the first line | original | 650 | 0.777 [0.740, 0.813] | 0.703 [0.663, 0.742] | mean_logprob (whole answer): 0.544 |
| unified: mean over the first line | corrected | 650 | 0.744 [0.705, 0.783] | 0.760 [0.721, 0.798] | mean_logprob (whole answer): 0.648 |

**Common set (503 answers), pooled AUROC [95% CI].**

| extraction | train orig / eval orig | train corr / eval corr | train corr / eval orig | train orig / eval corr |
|---|---|---|---|---|
| original (gold-located for correct answers) | 0.977 [0.965, 0.988] | 0.912 [0.886, 0.935] | 0.935 [0.913, 0.955] | 0.853 [0.819, 0.886] |
| gold-blind (same extractor for all) | 0.781 [0.739, 0.821] | 0.785 [0.744, 0.824] | 0.745 [0.701, 0.786] | 0.752 [0.710, 0.793] |
| unified: last generated token | 0.759 [0.718, 0.798] | 0.791 [0.752, 0.828] | 0.711 [0.666, 0.754] | 0.738 [0.695, 0.778] |
| unified: last token of the first line | 0.734 [0.689, 0.778] | 0.738 [0.694, 0.781] | 0.671 [0.622, 0.719] | 0.704 [0.656, 0.750] |
| unified: mean over the first line | 0.793 [0.754, 0.829] | 0.771 [0.725, 0.810] | 0.726 [0.683, 0.767] | 0.757 [0.716, 0.798] |

| baseline on the common set | eval orig | eval corr |
|---|---|---|
| answer_string (train split) | 0.678 | 0.637 |
| mean_logprob (gold_blind span) | 0.578 | 0.631 |
| mean_logprob (whole answer) | 0.569 | 0.636 |
| min_logit (gold_blind span) | 0.537 | 0.576 |
| min_logit (whole answer) | 0.529 | 0.596 |
| min_prob (gold_blind span) | 0.584 | 0.633 |
| min_prob (whole answer) | 0.525 | 0.596 |

**Paired differences on the common set (pooled AUROC; Holm over this bundle).**

| difference | ΔAUC | 95% CI | p | p (Holm) | reading |
|---|---|---|---|---|---|
| extraction: original - gold_blind | orig | +0.196 | [+0.156, +0.237] | <0.001 | <0.001 | interval excludes 0 |
| extraction: last_token - gold_blind | orig | -0.022 | [-0.058, +0.014] | 0.247 | 1.000 | not distinguished |
| extraction: line_end - gold_blind | orig | -0.047 | [-0.088, -0.005] | 0.027 | 0.351 | interval excludes 0 |
| extraction: line_mean - gold_blind | orig | +0.012 | [-0.026, +0.053] | 0.533 | 1.000 | not distinguished |
| extraction: original - gold_blind | corr | +0.127 | [+0.084, +0.171] | <0.001 | <0.001 | interval excludes 0 |
| extraction: last_token - gold_blind | corr | +0.006 | [-0.027, +0.040] | 0.726 | 1.000 | not distinguished |
| extraction: line_end - gold_blind | corr | -0.047 | [-0.090, -0.003] | 0.040 | 0.440 | interval excludes 0 |
| extraction: line_mean - gold_blind | corr | -0.014 | [-0.056, +0.028] | 0.513 | 1.000 | not distinguished |
| label, train and eval: corr - orig | original | -0.066 | [-0.090, -0.042] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | original | eval orig | -0.042 | [-0.061, -0.025] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | original | eval corr | +0.059 | [+0.032, +0.088] | <0.001 | <0.001 | interval excludes 0 |
| label, train and eval: corr - orig | gold_blind | +0.004 | [-0.035, +0.042] | 0.859 | 1.000 | not distinguished |
| label, train only: corr - orig | gold_blind | eval orig | -0.036 | [-0.063, -0.011] | 0.006 | 0.090 | interval excludes 0 |
| label, train only: corr - orig | gold_blind | eval corr | +0.032 | [+0.005, +0.059] | 0.019 | 0.266 | interval excludes 0 |
| label, train and eval: corr - orig | last_token | +0.032 | [-0.005, +0.069] | 0.098 | 0.882 | not distinguished |
| label, train only: corr - orig | last_token | eval orig | -0.049 | [-0.082, -0.019] | 0.002 | 0.032 | interval excludes 0 |
| label, train only: corr - orig | last_token | eval corr | +0.053 | [+0.023, +0.083] | <0.001 | <0.001 | interval excludes 0 |
| label, train and eval: corr - orig | line_end | +0.004 | [-0.035, +0.042] | 0.887 | 1.000 | not distinguished |
| label, train only: corr - orig | line_end | eval orig | -0.064 | [-0.097, -0.033] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | line_end | eval corr | +0.034 | [+0.003, +0.064] | 0.032 | 0.384 | interval excludes 0 |
| label, train and eval: corr - orig | line_mean | -0.022 | [-0.062, +0.014] | 0.243 | 1.000 | not distinguished |
| label, train only: corr - orig | line_mean | eval orig | -0.067 | [-0.099, -0.038] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | line_mean | eval corr | +0.014 | [-0.018, +0.044] | 0.381 | 1.000 | not distinguished |
| probe - best baseline | original | orig | +0.300 | [+0.255, +0.347] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | gold_blind | orig | +0.103 | [+0.051, +0.153] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | last_token | orig | +0.082 | [+0.029, +0.130] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | line_end | orig | +0.057 | [-0.001, +0.113] | 0.054 | 0.540 | not distinguished |
| probe - best baseline | line_mean | orig | +0.115 | [+0.057, +0.171] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | original | corr | +0.275 | [+0.226, +0.328] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | gold_blind | corr | +0.148 | [+0.087, +0.207] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | last_token | corr | +0.154 | [+0.098, +0.211] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | line_end | corr | +0.101 | [+0.040, +0.162] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | line_mean | corr | +0.134 | [+0.073, +0.196] | <0.001 | <0.001 | interval excludes 0 |

**2×2 on the common set (503 answers).** A 0.977, B 0.912, C 0.781, D 0.785.

| 2×2 difference | ΔAUC | 95% CI | p | p (Holm) | reading |
|---|---|---|---|---|---|
| A-B | +0.066 | [+0.042, +0.090] | <0.001 | <0.001 | interval excludes 0 |
| A-C | +0.196 | [+0.156, +0.237] | <0.001 | <0.001 | interval excludes 0 |
| A-D | +0.193 | [+0.154, +0.235] | <0.001 | <0.001 | interval excludes 0 |
| B-D | +0.127 | [+0.084, +0.171] | <0.001 | <0.001 | interval excludes 0 |
| C-D | -0.004 | [-0.042, +0.035] | 0.859 | 0.859 | not distinguished |
| interaction (A-B)-(C-D) | +0.069 | [+0.024, +0.115] | 0.003 | 0.006 | interval excludes 0 |

**S1 sampled answers (19,500): coverage.**

| extraction | answers | with a score | missing | coverage | with a score and a determined corrected label |
|---|---|---|---|---|---|
| original (gold-located for correct answers) | 19500 | 12123 | 7377 | 62.2% | 12067 |
| gold-blind (same extractor for all) | 19500 | 10657 | 8843 | 54.7% | 10601 |
| unified: last generated token | 19500 | 19500 | 0 | 100.0% | 15999 |
| unified: last token of the first line | 19500 | 19500 | 0 | 100.0% | 15999 |
| unified: mean over the first line | 19500 | 19500 | 0 | 100.0% | 15999 |

Common set (both extraction paths valid, corrected label determined): 10601 of 19500 answers. Without gold-blind extraction 8843, without original extraction 7377, corrected label undetermined 3501 (overlapping).

**Each extraction on its own valid answers (AUROC [95% CI]); probe trained on the evaluation label.**

| extraction | label (train = eval) | answers | questions | questions with both classes | pooled | within-question | between-question | best baseline by within-question AUROC on the same answers |
|---|---|---|---|---|---|---|---|---|
| original (gold-located for correct answers) | original | 12123 | 618 | 303 | 0.955 [0.944, 0.964] | 0.885 [0.858, 0.911] | 0.937 [0.918, 0.954] | min_prob (original span): within 0.698, pooled 0.799 |
| original (gold-located for correct answers) | corrected | 12067 | 614 | 317 | 0.908 [0.889, 0.924] | 0.769 [0.735, 0.800] | 0.933 [0.913, 0.952] | min_prob (original span): within 0.614, pooled 0.680 |
| gold-blind (same extractor for all) | original | 10657 | 608 | 282 | 0.762 [0.730, 0.792] | 0.612 [0.575, 0.646] | 0.772 [0.735, 0.808] | answer_string (train split): within 0.596, pooled 0.662 |
| gold-blind (same extractor for all) | corrected | 10601 | 603 | 262 | 0.788 [0.755, 0.820] | 0.714 [0.678, 0.748] | 0.817 [0.778, 0.854] | mean_logprob (gold_blind span): within 0.576, pooled 0.656 |
| unified: last generated token | original | 19500 | 650 | 391 | 0.769 [0.747, 0.791] | 0.649 [0.624, 0.672] | 0.837 [0.806, 0.867] | mean_logprob (whole answer): within 0.544, pooled 0.551 |
| unified: last generated token | corrected | 15999 | 641 | 335 | 0.812 [0.786, 0.834] | 0.648 [0.618, 0.676] | 0.888 [0.858, 0.914] | mean_logprob (whole answer): within 0.563, pooled 0.633 |
| unified: last token of the first line | original | 19500 | 650 | 391 | 0.712 [0.690, 0.733] | 0.581 [0.555, 0.606] | 0.779 [0.745, 0.812] | mean_logprob (whole answer): within 0.544, pooled 0.551 |
| unified: last token of the first line | corrected | 15999 | 641 | 335 | 0.756 [0.726, 0.784] | 0.592 [0.561, 0.622] | 0.832 [0.791, 0.867] | mean_logprob (whole answer): within 0.563, pooled 0.633 |
| unified: mean over the first line | original | 19500 | 650 | 391 | 0.772 [0.745, 0.798] | 0.586 [0.559, 0.612] | 0.802 [0.768, 0.835] | mean_logprob (whole answer): within 0.544, pooled 0.551 |
| unified: mean over the first line | corrected | 15999 | 641 | 335 | 0.775 [0.743, 0.803] | 0.638 [0.608, 0.668] | 0.819 [0.777, 0.856] | mean_logprob (whole answer): within 0.563, pooled 0.633 |

**Common set (10601 answers, 603 questions).**

| extraction | train / eval label | pooled | within-question | between-question |
|---|---|---|---|---|
| original (gold-located for correct answers) | original / original | 0.953 [0.941, 0.963] | 0.885 [0.857, 0.912] | 0.930 [0.910, 0.948] |
| original (gold-located for correct answers) | corrected / corrected | 0.925 [0.908, 0.942] | 0.795 [0.757, 0.830] | 0.940 [0.921, 0.957] |
| original (gold-located for correct answers) | corrected / original | 0.921 [0.905, 0.937] | 0.860 [0.829, 0.888] | 0.893 [0.867, 0.919] |
| original (gold-located for correct answers) | original / corrected | 0.847 [0.821, 0.872] | 0.747 [0.707, 0.782] | 0.863 [0.834, 0.891] |
| gold-blind (same extractor for all) | original / original | 0.762 [0.728, 0.795] | 0.612 [0.576, 0.646] | 0.774 [0.738, 0.812] |
| gold-blind (same extractor for all) | corrected / corrected | 0.788 [0.755, 0.820] | 0.714 [0.678, 0.748] | 0.817 [0.778, 0.854] |
| gold-blind (same extractor for all) | corrected / original | 0.739 [0.707, 0.773] | 0.629 [0.595, 0.660] | 0.741 [0.701, 0.781] |
| gold-blind (same extractor for all) | original / corrected | 0.749 [0.712, 0.784] | 0.694 [0.656, 0.731] | 0.769 [0.728, 0.809] |
| unified: last generated token | original / original | 0.771 [0.740, 0.803] | 0.607 [0.573, 0.640] | 0.809 [0.776, 0.843] |
| unified: last generated token | corrected / corrected | 0.802 [0.771, 0.831] | 0.653 [0.616, 0.689] | 0.856 [0.823, 0.887] |
| unified: last generated token | corrected / original | 0.721 [0.687, 0.757] | 0.581 [0.545, 0.617] | 0.744 [0.707, 0.782] |
| unified: last generated token | original / corrected | 0.757 [0.725, 0.789] | 0.621 [0.585, 0.656] | 0.816 [0.780, 0.850] |
| unified: last token of the first line | original / original | 0.743 [0.712, 0.772] | 0.601 [0.564, 0.634] | 0.749 [0.709, 0.787] |
| unified: last token of the first line | corrected / corrected | 0.773 [0.738, 0.806] | 0.621 [0.582, 0.657] | 0.817 [0.779, 0.852] |
| unified: last token of the first line | corrected / original | 0.706 [0.671, 0.743] | 0.564 [0.526, 0.601] | 0.710 [0.670, 0.751] |
| unified: last token of the first line | original / corrected | 0.723 [0.688, 0.754] | 0.598 [0.561, 0.635] | 0.751 [0.708, 0.791] |
| unified: mean over the first line | original / original | 0.810 [0.777, 0.841] | 0.628 [0.590, 0.663] | 0.818 [0.785, 0.851] |
| unified: mean over the first line | corrected / corrected | 0.801 [0.766, 0.832] | 0.678 [0.639, 0.714] | 0.810 [0.770, 0.844] |
| unified: mean over the first line | corrected / original | 0.725 [0.687, 0.760] | 0.605 [0.568, 0.640] | 0.713 [0.671, 0.752] |
| unified: mean over the first line | original / corrected | 0.781 [0.743, 0.815] | 0.659 [0.619, 0.697] | 0.799 [0.761, 0.835] |

| baseline on the common set | eval label | pooled | within-question | between-question |
|---|---|---|---|---|
| mean_logprob (gold_blind span) | original | 0.632 | 0.552 | 0.597 |
| min_prob (gold_blind span) | original | 0.635 | 0.546 | 0.621 |
| min_logit (gold_blind span) | original | 0.583 | 0.545 | 0.565 |
| mean_logprob (whole answer) | original | 0.526 | 0.540 | 0.534 |
| min_prob (whole answer) | original | 0.524 | 0.492 | 0.584 |
| min_logit (whole answer) | original | 0.514 | 0.460 | 0.575 |
| answer_string (train split) | original | 0.660 | 0.594 | 0.680 |
| mean_logprob (gold_blind span) | corrected | 0.656 | 0.576 | 0.659 |
| min_prob (gold_blind span) | corrected | 0.657 | 0.566 | 0.682 |
| min_logit (gold_blind span) | corrected | 0.610 | 0.562 | 0.640 |
| mean_logprob (whole answer) | corrected | 0.599 | 0.550 | 0.667 |
| min_prob (whole answer) | corrected | 0.600 | 0.505 | 0.722 |
| min_logit (whole answer) | corrected | 0.600 | 0.528 | 0.694 |
| answer_string (train split) | corrected | 0.638 | 0.567 | 0.685 |

**Paired differences on the common set (within-question AUROC; Holm over this bundle).**

| difference | ΔAUC | 95% CI | p | p (Holm) | reading |
|---|---|---|---|---|---|
| extraction: original - gold_blind | orig | +0.274 | [+0.231, +0.316] | <0.001 | <0.001 | interval excludes 0 |
| extraction: last_token - gold_blind | orig | -0.004 | [-0.044, +0.036] | 0.811 | 1.000 | not distinguished |
| extraction: line_end - gold_blind | orig | -0.011 | [-0.054, +0.031] | 0.629 | 1.000 | not distinguished |
| extraction: line_mean - gold_blind | orig | +0.017 | [-0.026, +0.058] | 0.457 | 1.000 | not distinguished |
| extraction: original - gold_blind | corr | +0.081 | [+0.033, +0.129] | 0.002 | 0.044 | interval excludes 0 |
| extraction: last_token - gold_blind | corr | -0.061 | [-0.101, -0.021] | 0.001 | 0.024 | interval excludes 0 |
| extraction: line_end - gold_blind | corr | -0.094 | [-0.135, -0.051] | <0.001 | <0.001 | interval excludes 0 |
| extraction: line_mean - gold_blind | corr | -0.036 | [-0.077, +0.004] | 0.078 | 1.000 | not distinguished |
| label, train and eval: corr - orig | original | -0.090 | [-0.127, -0.054] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | original | eval orig | -0.025 | [-0.048, -0.003] | 0.024 | 0.480 | interval excludes 0 |
| label, train only: corr - orig | original | eval corr | +0.048 | [+0.021, +0.076] | <0.001 | <0.001 | interval excludes 0 |
| label, train and eval: corr - orig | gold_blind | +0.103 | [+0.063, +0.140] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | gold_blind | eval orig | +0.017 | [-0.010, +0.044] | 0.222 | 1.000 | not distinguished |
| label, train only: corr - orig | gold_blind | eval corr | +0.020 | [-0.006, +0.046] | 0.114 | 1.000 | not distinguished |
| label, train and eval: corr - orig | last_token | +0.045 | [+0.006, +0.085] | 0.022 | 0.462 | interval excludes 0 |
| label, train only: corr - orig | last_token | eval orig | -0.026 | [-0.054, +0.002] | 0.065 | 1.000 | not distinguished |
| label, train only: corr - orig | last_token | eval corr | +0.031 | [+0.006, +0.056] | 0.024 | 0.480 | interval excludes 0 |
| label, train and eval: corr - orig | line_end | +0.020 | [-0.024, +0.061] | 0.368 | 1.000 | not distinguished |
| label, train only: corr - orig | line_end | eval orig | -0.036 | [-0.071, +0.001] | 0.053 | 0.901 | not distinguished |
| label, train only: corr - orig | line_end | eval corr | +0.022 | [-0.014, +0.060] | 0.250 | 1.000 | not distinguished |
| label, train and eval: corr - orig | line_mean | +0.050 | [+0.005, +0.091] | 0.031 | 0.558 | interval excludes 0 |
| label, train only: corr - orig | line_mean | eval orig | -0.024 | [-0.062, +0.012] | 0.210 | 1.000 | not distinguished |
| label, train only: corr - orig | line_mean | eval corr | +0.019 | [-0.019, +0.054] | 0.307 | 1.000 | not distinguished |
| probe - best baseline | original | orig | +0.291 | [+0.242, +0.338] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | gold_blind | orig | +0.018 | [-0.029, +0.069] | 0.466 | 1.000 | not distinguished |
| probe - best baseline | last_token | orig | +0.013 | [-0.032, +0.061] | 0.602 | 1.000 | not distinguished |
| probe - best baseline | line_end | orig | +0.007 | [-0.040, +0.056] | 0.743 | 1.000 | not distinguished |
| probe - best baseline | line_mean | orig | +0.034 | [-0.013, +0.084] | 0.142 | 1.000 | not distinguished |
| probe - best baseline | original | corr | +0.219 | [+0.169, +0.269] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | gold_blind | corr | +0.138 | [+0.091, +0.189] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | last_token | corr | +0.077 | [+0.028, +0.128] | 0.001 | 0.024 | interval excludes 0 |
| probe - best baseline | line_end | corr | +0.045 | [-0.007, +0.097] | 0.098 | 1.000 | not distinguished |
| probe - best baseline | line_mean | corr | +0.102 | [+0.054, +0.151] | <0.001 | <0.001 | interval excludes 0 |

**Paired differences on the common set (pooled AUROC; Holm over this bundle).**

| difference | ΔAUC | 95% CI | p | p (Holm) | reading |
|---|---|---|---|---|---|
| extraction: original - gold_blind | orig | +0.191 | [+0.156, +0.224] | <0.001 | <0.001 | interval excludes 0 |
| extraction: last_token - gold_blind | orig | +0.009 | [-0.017, +0.036] | 0.452 | 1.000 | not distinguished |
| extraction: line_end - gold_blind | orig | -0.019 | [-0.051, +0.011] | 0.211 | 1.000 | not distinguished |
| extraction: line_mean - gold_blind | orig | +0.047 | [+0.024, +0.070] | <0.001 | <0.001 | interval excludes 0 |
| extraction: original - gold_blind | corr | +0.137 | [+0.104, +0.170] | <0.001 | <0.001 | interval excludes 0 |
| extraction: last_token - gold_blind | corr | +0.013 | [-0.011, +0.040] | 0.309 | 1.000 | not distinguished |
| extraction: line_end - gold_blind | corr | -0.015 | [-0.041, +0.012] | 0.290 | 1.000 | not distinguished |
| extraction: line_mean - gold_blind | corr | +0.013 | [-0.020, +0.047] | 0.453 | 1.000 | not distinguished |
| label, train and eval: corr - orig | original | -0.027 | [-0.044, -0.011] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | original | eval orig | -0.032 | [-0.042, -0.021] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | original | eval corr | +0.078 | [+0.059, +0.099] | <0.001 | <0.001 | interval excludes 0 |
| label, train and eval: corr - orig | gold_blind | +0.026 | [-0.001, +0.052] | 0.064 | 0.512 | not distinguished |
| label, train only: corr - orig | gold_blind | eval orig | -0.023 | [-0.045, -0.002] | 0.025 | 0.250 | interval excludes 0 |
| label, train only: corr - orig | gold_blind | eval corr | +0.039 | [+0.017, +0.062] | <0.001 | <0.001 | interval excludes 0 |
| label, train and eval: corr - orig | last_token | +0.030 | [+0.007, +0.051] | 0.011 | 0.132 | interval excludes 0 |
| label, train only: corr - orig | last_token | eval orig | -0.050 | [-0.071, -0.031] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | last_token | eval corr | +0.044 | [+0.025, +0.065] | <0.001 | <0.001 | interval excludes 0 |
| label, train and eval: corr - orig | line_end | +0.030 | [-0.000, +0.061] | 0.053 | 0.477 | not distinguished |
| label, train only: corr - orig | line_end | eval orig | -0.037 | [-0.067, -0.007] | 0.018 | 0.198 | interval excludes 0 |
| label, train only: corr - orig | line_end | eval corr | +0.050 | [+0.022, +0.079] | <0.001 | <0.001 | interval excludes 0 |
| label, train and eval: corr - orig | line_mean | -0.008 | [-0.045, +0.024] | 0.640 | 1.000 | not distinguished |
| label, train only: corr - orig | line_mean | eval orig | -0.085 | [-0.119, -0.053] | <0.001 | <0.001 | interval excludes 0 |
| label, train only: corr - orig | line_mean | eval corr | +0.021 | [-0.014, +0.053] | 0.240 | 1.000 | not distinguished |
| probe - best baseline | original | orig | +0.293 | [+0.252, +0.334] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | gold_blind | orig | +0.102 | [+0.061, +0.145] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | last_token | orig | +0.111 | [+0.071, +0.153] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | line_end | orig | +0.083 | [+0.041, +0.124] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | line_mean | orig | +0.149 | [+0.107, +0.193] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | original | corr | +0.270 | [+0.237, +0.305] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | gold_blind | corr | +0.132 | [+0.090, +0.175] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | last_token | corr | +0.146 | [+0.106, +0.189] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | line_end | corr | +0.117 | [+0.074, +0.164] | <0.001 | <0.001 | interval excludes 0 |
| probe - best baseline | line_mean | corr | +0.146 | [+0.107, +0.184] | <0.001 | <0.001 | interval excludes 0 |

**2×2 on the common set (10601 answers).**

| cell | pooled | within-question | between-question |
|---|---|---|---|
| A | 0.953 [0.941, 0.963] | 0.885 [0.857, 0.912] | 0.930 [0.910, 0.948] |
| B | 0.925 [0.908, 0.942] | 0.795 [0.757, 0.830] | 0.940 [0.921, 0.957] |
| C | 0.762 [0.728, 0.795] | 0.612 [0.576, 0.646] | 0.774 [0.738, 0.812] |
| D | 0.788 [0.755, 0.820] | 0.714 [0.678, 0.748] | 0.817 [0.778, 0.854] |

| 2×2 difference (within-question) | ΔAUC | 95% CI | p | p (Holm) | reading |
|---|---|---|---|---|---|
| A-B | +0.090 | [+0.054, +0.127] | <0.001 | <0.001 | interval excludes 0 |
| A-C | +0.274 | [+0.231, +0.316] | <0.001 | <0.001 | interval excludes 0 |
| A-D | +0.171 | [+0.128, +0.216] | <0.001 | <0.001 | interval excludes 0 |
| B-D | +0.081 | [+0.033, +0.129] | 0.002 | 0.002 | interval excludes 0 |
| C-D | -0.103 | [-0.140, -0.063] | <0.001 | <0.001 | interval excludes 0 |
| interaction (A-B)-(C-D) | +0.193 | [+0.138, +0.244] | <0.001 | <0.001 | interval excludes 0 |

| 2×2 difference (pooled) | ΔAUC | 95% CI | p | p (Holm) | reading |
|---|---|---|---|---|---|
| A-B | +0.027 | [+0.011, +0.044] | <0.001 | <0.001 | interval excludes 0 |
| A-C | +0.191 | [+0.156, +0.224] | <0.001 | <0.001 | interval excludes 0 |
| A-D | +0.165 | [+0.130, +0.199] | <0.001 | <0.001 | interval excludes 0 |
| B-D | +0.137 | [+0.104, +0.170] | <0.001 | <0.001 | interval excludes 0 |
| C-D | -0.026 | [-0.052, +0.001] | 0.064 | 0.064 | not distinguished |
| interaction (A-B)-(C-D) | +0.053 | [+0.025, +0.083] | <0.001 | <0.001 | interval excludes 0 |

A original label x original extraction, B corrected label x original extraction, C original label x gold-blind, D corrected label x gold-blind. The original extraction locates the token with the gold answer when the answer was graded correct, at evaluation time too, and that position was made with the original grading (also in cell B). The comparison does not separate 'finding the token more precisely' from 'choosing the token with knowledge of the answer'.

## I4. Answer selection among the 30 S1 candidates with train-split probes

Probes trained on the train split (layer and C chosen inside train, S1 target) score the 30 sampled answers of every test question. greedy = the greedy answer of the same question (not one of the 30). Methods named '<extraction> probe, trained on <label>'.

Fallback rules:

- candidate without score: never picked by that method
- question without any scored candidate: the method gets the expected accuracy of a random pick among the candidates (count reported)
- majority: groups answers by parsed numeric value; ties get the mean over the tied groups; no parsable answer -> random pick
- undetermined corrected grade: in 'all' and 'common' a picked answer with an undetermined corrected grade is not counted as correct and its share is reported; 'determined' removes undetermined candidates from the candidate set instead
- candidate sets: all = all 30; common = candidates valid under both extraction paths (every method has a score); determined = common candidates whose corrected grade is determined

### original split as is (all train rows)

**Candidate set: all; grading: original; 650 questions, 30.0 candidates per question.**

| method | top-1 accuracy [95% CI] | − majority [95% CI] (points) | − greedy [95% CI] (points) | within-question AUROC [95% CI] | picked answer undetermined | questions without a scored candidate |
|---|---|---|---|---|---|---|
| greedy | 54.3% [50.6, 58.0] | +6.3 [+3.6, +9.0] | +0.0 [+0.0, +0.0] | – | 0.0% | – |
| random | 44.0% [40.9, 47.1] | -4.1 [-5.6, -2.6] | -10.3 [-12.9, -7.9] | – | – | – |
| majority | 48.0% [44.6, 51.6] | +0.0 [+0.0, +0.0] | -6.3 [-9.0, -3.6] | – | – | 60 |
| probability (answer tokens, gold-blind span) | 46.9% [43.2, 50.8] | -1.1 [-3.8, +1.4] | -7.4 [-10.8, -4.1] | 0.553 [0.518, 0.588] | 0.0% | 42 |
| probability (whole answer) | 46.8% [43.1, 50.5] | -1.3 [-3.6, +1.0] | -7.5 [-10.8, -4.6] | 0.544 [0.517, 0.568] | 0.0% | 0 |
| shortest answer | 39.4% [35.7, 43.2] | -8.6 [-11.7, -6.0] | -14.9 [-18.5, -11.4] | 0.478 [0.450, 0.504] | 0.0% | 0 |
| original probe, trained on orig | 63.9% [60.3, 67.6] | +15.9 [+12.9, +18.9] | +9.6 [+5.9, +13.2] | 0.885 [0.859, 0.909] | 0.0% | 32 |
| original probe, trained on corr | 63.8% [60.2, 67.6] | +15.8 [+12.8, +18.7] | +9.5 [+5.9, +13.1] | 0.858 [0.831, 0.884] | 0.0% | 32 |
| gold_blind probe, trained on orig | 51.5% [47.9, 55.4] | +3.5 [+0.8, +6.2] | -2.8 [-6.3, +0.8] | 0.613 [0.580, 0.647] | 0.0% | 42 |
| gold_blind probe, trained on corr | 51.3% [47.9, 55.3] | +3.3 [+0.8, +5.9] | -3.0 [-6.5, +0.7] | 0.630 [0.597, 0.664] | 0.0% | 42 |
| last_token probe, trained on orig | 51.5% [47.7, 55.4] | +3.5 [+0.4, +6.4] | -2.8 [-6.3, +0.6] | 0.648 [0.623, 0.672] | 0.0% | 0 |
| last_token probe, trained on corr | 53.8% [50.2, 57.8] | +5.8 [+2.9, +8.7] | -0.5 [-3.8, +2.9] | 0.633 [0.605, 0.660] | 0.0% | 0 |
| line_end probe, trained on orig | 46.2% [42.5, 50.0] | -1.9 [-4.9, +0.9] | -8.2 [-11.7, -4.8] | 0.550 [0.525, 0.576] | 0.0% | 0 |
| line_end probe, trained on corr | 47.4% [43.5, 51.4] | -0.6 [-3.7, +2.1] | -6.9 [-10.5, -3.4] | 0.539 [0.513, 0.566] | 0.0% | 0 |
| line_mean probe, trained on orig | 47.7% [43.8, 51.4] | -0.3 [-3.3, +2.5] | -6.6 [-10.0, -2.9] | 0.610 [0.582, 0.636] | 0.0% | 0 |
| line_mean probe, trained on corr | 47.2% [43.5, 51.1] | -0.8 [-3.6, +2.0] | -7.1 [-10.5, -3.7] | 0.579 [0.552, 0.606] | 0.0% | 0 |
| oracle | 78.3% [75.2, 81.7] | +30.3 [+27.0, +33.4] | +24.0 [+20.3, +27.5] | – | – | – |

**Candidate set: all; grading: corrected; 650 questions, 30.0 candidates per question.**

| method | top-1 accuracy [95% CI] | − majority [95% CI] (points) | − greedy [95% CI] (points) | within-question AUROC [95% CI] | picked answer undetermined | questions without a scored candidate |
|---|---|---|---|---|---|---|
| greedy | 38.5% [34.9, 42.2] | +6.2 [+3.2, +9.0] | +0.0 [+0.0, +0.0] | – | 0.0% | – |
| random | 25.0% [22.6, 27.6] | -7.3 [-9.2, -5.5] | -13.5 [-16.1, -10.6] | – | – | – |
| majority | 32.3% [29.1, 35.8] | +0.0 [+0.0, +0.0] | -6.2 [-9.0, -3.2] | – | – | 60 |
| probability (answer tokens, gold-blind span) | 30.5% [27.2, 34.0] | -1.8 [-4.3, +0.7] | -8.0 [-11.3, -4.4] | 0.576 [0.537, 0.615] | 1.4% | 42 |
| probability (whole answer) | 27.8% [24.8, 31.2] | -4.5 [-6.7, -2.3] | -10.6 [-13.7, -7.2] | 0.563 [0.535, 0.588] | 17.8% | 0 |
| shortest answer | 27.5% [24.3, 30.9] | -4.8 [-7.4, -2.2] | -10.9 [-14.3, -7.4] | 0.578 [0.549, 0.609] | 9.8% | 0 |
| original probe, trained on orig | 37.2% [33.8, 40.8] | +4.9 [+1.9, +8.0] | -1.2 [-5.1, +2.6] | 0.712 [0.676, 0.744] | 1.2% | 32 |
| original probe, trained on corr | 45.4% [41.7, 49.1] | +13.1 [+9.8, +16.1] | +6.9 [+2.9, +11.1] | 0.769 [0.738, 0.799] | 1.1% | 32 |
| gold_blind probe, trained on orig | 36.7% [32.9, 40.3] | +4.4 [+1.4, +7.1] | -1.8 [-5.8, +2.2] | 0.693 [0.655, 0.730] | 1.4% | 42 |
| gold_blind probe, trained on corr | 36.8% [33.1, 40.5] | +4.5 [+1.7, +7.3] | -1.7 [-5.3, +2.3] | 0.718 [0.681, 0.754] | 1.5% | 42 |
| last_token probe, trained on orig | 24.2% [20.9, 27.5] | -8.1 [-11.4, -5.0] | -14.3 [-17.8, -10.5] | 0.614 [0.586, 0.641] | 17.4% | 0 |
| last_token probe, trained on corr | 26.9% [23.7, 30.5] | -5.4 [-8.5, -2.2] | -11.5 [-15.1, -8.0] | 0.648 [0.619, 0.676] | 19.1% | 0 |
| line_end probe, trained on orig | 23.2% [20.1, 26.3] | -9.1 [-12.2, -6.1] | -15.2 [-18.8, -11.7] | 0.537 [0.506, 0.567] | 15.2% | 0 |
| line_end probe, trained on corr | 25.8% [22.5, 29.2] | -6.5 [-9.5, -3.4] | -12.6 [-16.2, -8.9] | 0.594 [0.564, 0.625] | 18.9% | 0 |
| line_mean probe, trained on orig | 29.2% [25.8, 32.6] | -3.1 [-6.4, -0.0] | -9.2 [-13.1, -5.5] | 0.629 [0.597, 0.660] | 22.2% | 0 |
| line_mean probe, trained on corr | 29.2% [25.8, 32.8] | -3.1 [-6.0, -0.4] | -9.2 [-12.8, -5.7] | 0.637 [0.607, 0.668] | 21.5% | 0 |
| oracle | 58.5% [54.8, 62.3] | +26.2 [+22.9, +29.3] | +20.0 [+16.0, +24.2] | – | – | – |

**Candidate set: common; grading: original; 608 questions, 17.5 candidates per question.**

| method | top-1 accuracy [95% CI] | − majority [95% CI] (points) | − greedy [95% CI] (points) | within-question AUROC [95% CI] | picked answer undetermined | questions without a scored candidate |
|---|---|---|---|---|---|---|
| greedy | 55.1% [51.0, 59.2] | +5.6 [+2.8, +8.4] | +0.0 [+0.0, +0.0] | – | 0.0% | – |
| random | 47.5% [44.0, 51.0] | -2.0 [-3.3, -0.8] | -7.6 [-10.2, -5.0] | – | – | – |
| majority | 49.5% [45.7, 53.5] | +0.0 [+0.0, +0.0] | -5.6 [-8.4, -2.8] | – | – | 18 |
| probability (answer tokens, gold-blind span) | 48.4% [44.4, 52.3] | -1.1 [-4.0, +1.6] | -6.7 [-10.4, -3.1] | 0.553 [0.517, 0.589] | 0.0% | 0 |
| probability (whole answer) | 50.0% [45.7, 54.1] | +0.5 [-1.4, +2.6] | -5.1 [-8.1, -2.1] | 0.538 [0.504, 0.573] | 0.0% | 0 |
| shortest answer | 39.6% [35.7, 43.6] | -9.9 [-12.8, -7.0] | -15.5 [-19.1, -11.8] | 0.382 [0.344, 0.417] | 0.0% | 0 |
| original probe, trained on orig | 63.2% [59.2, 67.1] | +13.7 [+10.5, +16.6] | +8.1 [+4.3, +11.5] | 0.884 [0.855, 0.910] | 0.0% | 0 |
| original probe, trained on corr | 63.5% [59.5, 67.3] | +14.0 [+11.0, +17.1] | +8.4 [+4.6, +12.2] | 0.859 [0.829, 0.888] | 0.0% | 0 |
| gold_blind probe, trained on orig | 53.3% [49.2, 57.4] | +3.8 [+0.9, +6.7] | -1.8 [-5.6, +2.0] | 0.613 [0.577, 0.647] | 0.0% | 0 |
| gold_blind probe, trained on corr | 53.1% [48.8, 57.1] | +3.6 [+0.7, +6.5] | -2.0 [-5.8, +2.0] | 0.630 [0.596, 0.664] | 0.0% | 0 |
| last_token probe, trained on orig | 51.5% [47.4, 55.6] | +2.0 [-0.8, +4.8] | -3.6 [-7.2, +0.2] | 0.609 [0.576, 0.642] | 0.0% | 0 |
| last_token probe, trained on corr | 52.6% [48.7, 56.6] | +3.1 [+0.4, +5.9] | -2.5 [-6.1, +1.3] | 0.582 [0.547, 0.617] | 0.0% | 0 |
| line_end probe, trained on orig | 50.2% [46.2, 54.3] | +0.7 [-2.2, +3.6] | -4.9 [-8.6, -1.3] | 0.580 [0.545, 0.619] | 0.0% | 0 |
| line_end probe, trained on corr | 51.0% [47.0, 54.9] | +1.5 [-1.4, +4.4] | -4.1 [-7.9, -0.2] | 0.560 [0.523, 0.598] | 0.0% | 0 |
| line_mean probe, trained on orig | 52.6% [48.5, 56.6] | +3.1 [+0.6, +5.8] | -2.5 [-6.1, +1.2] | 0.654 [0.619, 0.688] | 0.0% | 0 |
| line_mean probe, trained on corr | 51.8% [47.7, 55.9] | +2.3 [-0.1, +4.9] | -3.3 [-6.9, +0.3] | 0.602 [0.567, 0.637] | 0.0% | 0 |
| oracle | 71.4% [67.8, 74.8] | +21.9 [+18.9, +24.9] | +16.3 [+12.5, +20.1] | – | – | – |

**Candidate set: common; grading: corrected; 608 questions, 17.5 candidates per question.**

| method | top-1 accuracy [95% CI] | − majority [95% CI] (points) | − greedy [95% CI] (points) | within-question AUROC [95% CI] | picked answer undetermined | questions without a scored candidate |
|---|---|---|---|---|---|---|
| greedy | 39.5% [35.7, 43.4] | +5.0 [+1.9, +7.9] | +0.0 [+0.0, +0.0] | – | 0.0% | – |
| random | 31.9% [28.8, 35.0] | -2.6 [-4.0, -1.1] | -7.6 [-10.4, -4.8] | – | – | – |
| majority | 34.5% [30.8, 38.3] | +0.0 [+0.0, +0.0] | -5.0 [-7.9, -1.9] | – | – | 18 |
| probability (answer tokens, gold-blind span) | 32.6% [28.9, 36.2] | -1.9 [-4.7, +1.1] | -6.9 [-10.7, -3.3] | 0.576 [0.536, 0.614] | 1.5% | 0 |
| probability (whole answer) | 33.2% [29.4, 37.2] | -1.3 [-3.1, +0.7] | -6.2 [-9.4, -3.1] | 0.550 [0.512, 0.584] | 2.1% | 0 |
| shortest answer | 30.1% [26.6, 33.9] | -4.4 [-7.0, -1.7] | -9.4 [-13.0, -5.8] | 0.520 [0.482, 0.556] | 2.0% | 0 |
| original probe, trained on orig | 38.8% [34.9, 42.6] | +4.3 [+1.2, +7.3] | -0.7 [-4.6, +3.0] | 0.741 [0.700, 0.780] | 1.6% | 0 |
| original probe, trained on corr | 45.7% [41.8, 49.7] | +11.2 [+8.3, +14.3] | +6.2 [+2.5, +10.0] | 0.794 [0.758, 0.830] | 1.5% | 0 |
| gold_blind probe, trained on orig | 39.1% [35.4, 42.9] | +4.7 [+1.5, +7.8] | -0.3 [-4.3, +3.8] | 0.693 [0.654, 0.731] | 1.5% | 0 |
| gold_blind probe, trained on corr | 39.3% [35.5, 43.1] | +4.8 [+1.7, +7.9] | -0.2 [-4.1, +3.9] | 0.718 [0.682, 0.753] | 1.6% | 0 |
| last_token probe, trained on orig | 34.5% [30.9, 38.5] | +0.1 [-2.9, +3.1] | -4.9 [-8.9, -1.2] | 0.622 [0.588, 0.655] | 1.5% | 0 |
| last_token probe, trained on corr | 36.5% [32.9, 40.3] | +2.0 [-0.9, +4.9] | -3.0 [-6.7, +0.7] | 0.651 [0.615, 0.688] | 2.0% | 0 |
| line_end probe, trained on orig | 32.4% [28.8, 36.2] | -2.1 [-5.1, +0.9] | -7.1 [-10.5, -3.3] | 0.570 [0.534, 0.610] | 1.3% | 0 |
| line_end probe, trained on corr | 35.0% [31.4, 38.8] | +0.6 [-2.3, +3.4] | -4.4 [-8.2, -0.7] | 0.621 [0.584, 0.660] | 1.5% | 0 |
| line_mean probe, trained on orig | 36.5% [32.7, 40.1] | +2.0 [-0.7, +4.7] | -3.0 [-6.7, +0.7] | 0.654 [0.616, 0.692] | 2.3% | 0 |
| line_mean probe, trained on corr | 37.5% [33.7, 41.4] | +3.0 [+0.2, +5.7] | -2.0 [-5.6, +1.8] | 0.677 [0.639, 0.714] | 1.8% | 0 |
| oracle | 55.9% [51.8, 59.7] | +21.4 [+18.1, +24.8] | +16.4 [+12.5, +20.4] | – | – | – |

**Candidate set: determined; grading: original; 603 questions, 17.6 candidates per question.**

| method | top-1 accuracy [95% CI] | − majority [95% CI] (points) | − greedy [95% CI] (points) | within-question AUROC [95% CI] | picked answer undetermined | questions without a scored candidate |
|---|---|---|---|---|---|---|
| greedy | 55.1% [51.2, 58.9] | +5.5 [+2.8, +8.4] | +0.0 [+0.0, +0.0] | – | 0.0% | – |
| random | 47.7% [44.4, 51.2] | -1.9 [-3.1, -0.7] | -7.4 [-10.1, -4.8] | – | – | – |
| majority | 49.6% [45.9, 53.5] | +0.0 [+0.0, +0.0] | -5.5 [-8.4, -2.8] | – | – | 13 |
| probability (answer tokens, gold-blind span) | 48.6% [44.8, 52.4] | -1.0 [-3.5, +1.7] | -6.5 [-10.1, -3.0] | 0.552 [0.515, 0.588] | 0.0% | 0 |
| probability (whole answer) | 50.2% [46.4, 54.4] | +0.7 [-1.2, +2.6] | -4.8 [-7.8, -1.8] | 0.540 [0.505, 0.575] | 0.0% | 0 |
| shortest answer | 39.8% [35.8, 43.6] | -9.8 [-12.5, -6.9] | -15.3 [-18.7, -11.6] | 0.382 [0.345, 0.418] | 0.0% | 0 |
| original probe, trained on orig | 63.3% [59.5, 67.3] | +13.8 [+10.8, +16.6] | +8.3 [+4.5, +12.1] | 0.884 [0.856, 0.911] | 0.0% | 0 |
| original probe, trained on corr | 63.7% [59.7, 67.5] | +14.1 [+11.1, +17.0] | +8.6 [+4.8, +12.3] | 0.860 [0.829, 0.888] | 0.0% | 0 |
| gold_blind probe, trained on orig | 53.4% [49.6, 57.4] | +3.8 [+1.1, +6.7] | -1.7 [-5.5, +2.0] | 0.614 [0.579, 0.648] | 0.0% | 0 |
| gold_blind probe, trained on corr | 53.2% [49.4, 57.4] | +3.7 [+0.9, +6.5] | -1.8 [-5.6, +2.0] | 0.630 [0.597, 0.662] | 0.0% | 0 |
| last_token probe, trained on orig | 51.6% [47.8, 55.6] | +2.0 [-0.6, +4.8] | -3.5 [-7.3, +0.2] | 0.607 [0.573, 0.640] | 0.0% | 0 |
| last_token probe, trained on corr | 52.9% [49.1, 56.9] | +3.3 [+0.7, +6.0] | -2.2 [-5.8, +1.5] | 0.582 [0.546, 0.618] | 0.0% | 0 |
| line_end probe, trained on orig | 50.2% [46.4, 54.2] | +0.7 [-2.3, +3.5] | -4.8 [-8.6, -1.0] | 0.583 [0.544, 0.618] | 0.0% | 0 |
| line_end probe, trained on corr | 51.2% [47.3, 55.4] | +1.7 [-1.3, +4.5] | -3.8 [-7.6, -0.2] | 0.563 [0.525, 0.600] | 0.0% | 0 |
| line_mean probe, trained on orig | 53.1% [49.1, 57.0] | +3.5 [+0.9, +6.0] | -2.0 [-5.8, +1.7] | 0.656 [0.618, 0.689] | 0.0% | 0 |
| line_mean probe, trained on corr | 52.1% [48.1, 56.1] | +2.5 [-0.1, +4.9] | -3.0 [-6.8, +0.5] | 0.605 [0.569, 0.640] | 0.0% | 0 |
| oracle | 71.6% [68.2, 75.3] | +22.1 [+19.2, +25.1] | +16.6 [+12.9, +20.2] | – | – | – |

**Candidate set: determined; grading: corrected; 603 questions, 17.6 candidates per question.**

| method | top-1 accuracy [95% CI] | − majority [95% CI] (points) | − greedy [95% CI] (points) | within-question AUROC [95% CI] | picked answer undetermined | questions without a scored candidate |
|---|---|---|---|---|---|---|
| greedy | 39.6% [35.7, 43.6] | +4.9 [+1.9, +7.9] | +0.0 [+0.0, +0.0] | – | 0.0% | – |
| random | 32.3% [29.1, 35.6] | -2.5 [-3.8, -1.1] | -7.3 [-10.1, -4.6] | – | – | – |
| majority | 34.8% [31.0, 38.7] | +0.0 [+0.0, +0.0] | -4.9 [-7.9, -1.9] | – | – | 13 |
| probability (answer tokens, gold-blind span) | 33.0% [29.2, 36.8] | -1.8 [-4.5, +1.0] | -6.6 [-10.4, -3.2] | 0.576 [0.534, 0.615] | 0.0% | 0 |
| probability (whole answer) | 33.8% [30.2, 37.8] | -0.9 [-2.7, +0.9] | -5.8 [-9.0, -2.7] | 0.550 [0.512, 0.584] | 0.0% | 0 |
| shortest answer | 30.5% [26.9, 34.3] | -4.2 [-6.8, -1.5] | -9.1 [-12.8, -5.6] | 0.520 [0.483, 0.559] | 0.0% | 0 |
| original probe, trained on orig | 39.1% [35.2, 42.8] | +4.4 [+1.3, +7.3] | -0.5 [-4.3, +3.2] | 0.741 [0.702, 0.777] | 0.0% | 0 |
| original probe, trained on corr | 46.1% [42.3, 50.1] | +11.3 [+8.2, +14.5] | +6.5 [+2.5, +10.3] | 0.794 [0.756, 0.829] | 0.0% | 0 |
| gold_blind probe, trained on orig | 39.5% [35.7, 43.4] | +4.7 [+1.7, +7.8] | -0.2 [-4.1, +3.8] | 0.693 [0.655, 0.730] | 0.0% | 0 |
| gold_blind probe, trained on corr | 39.6% [35.8, 43.6] | +4.9 [+2.0, +7.8] | +0.0 [-4.1, +4.0] | 0.718 [0.680, 0.752] | 0.0% | 0 |
| last_token probe, trained on orig | 34.8% [31.0, 38.6] | +0.1 [-2.9, +3.1] | -4.8 [-8.5, -1.2] | 0.622 [0.585, 0.656] | 0.0% | 0 |
| last_token probe, trained on corr | 37.0% [33.0, 40.8] | +2.2 [-0.6, +5.1] | -2.7 [-6.3, +1.0] | 0.651 [0.615, 0.688] | 0.0% | 0 |
| line_end probe, trained on orig | 32.7% [29.2, 36.5] | -2.1 [-5.1, +0.9] | -7.0 [-10.6, -3.3] | 0.570 [0.532, 0.606] | 0.0% | 0 |
| line_end probe, trained on corr | 35.5% [31.7, 39.3] | +0.7 [-2.1, +3.6] | -4.1 [-8.0, -0.7] | 0.621 [0.582, 0.657] | 0.0% | 0 |
| line_mean probe, trained on orig | 37.0% [33.2, 40.8] | +2.2 [-0.5, +4.9] | -2.7 [-6.5, +1.2] | 0.654 [0.614, 0.689] | 0.0% | 0 |
| line_mean probe, trained on corr | 38.0% [34.2, 42.0] | +3.2 [+0.5, +5.9] | -1.7 [-5.3, +2.0] | 0.677 [0.638, 0.713] | 0.0% | 0 |
| oracle | 56.4% [52.6, 60.4] | +21.6 [+18.4, +24.8] | +16.7 [+12.8, +20.7] | – | – | – |

### train rows whose question also occurs in test removed

**Candidate set: all; grading: original; 650 questions, 30.0 candidates per question.**

| method | top-1 accuracy [95% CI] | − majority [95% CI] (points) | − greedy [95% CI] (points) | within-question AUROC [95% CI] | picked answer undetermined | questions without a scored candidate |
|---|---|---|---|---|---|---|
| greedy | 54.3% [50.6, 58.0] | +6.3 [+3.6, +9.0] | +0.0 [+0.0, +0.0] | – | 0.0% | – |
| random | 44.0% [40.9, 47.1] | -4.1 [-5.6, -2.6] | -10.3 [-12.9, -7.9] | – | – | – |
| majority | 48.0% [44.6, 51.6] | +0.0 [+0.0, +0.0] | -6.3 [-9.0, -3.6] | – | – | 60 |
| probability (answer tokens, gold-blind span) | 46.9% [43.2, 50.8] | -1.1 [-3.8, +1.4] | -7.4 [-10.8, -4.1] | 0.553 [0.518, 0.588] | 0.0% | 42 |
| probability (whole answer) | 46.8% [43.1, 50.5] | -1.3 [-3.6, +1.0] | -7.5 [-10.8, -4.6] | 0.544 [0.517, 0.568] | 0.0% | 0 |
| shortest answer | 39.4% [35.7, 43.2] | -8.6 [-11.7, -6.0] | -14.9 [-18.5, -11.4] | 0.478 [0.450, 0.504] | 0.0% | 0 |
| original probe, trained on orig | 63.9% [60.3, 67.7] | +15.9 [+12.7, +19.0] | +9.6 [+5.9, +13.4] | 0.885 [0.857, 0.908] | 0.0% | 32 |
| original probe, trained on corr | 63.8% [60.2, 67.6] | +15.8 [+12.8, +18.7] | +9.5 [+5.9, +13.1] | 0.860 [0.833, 0.886] | 0.0% | 32 |
| gold_blind probe, trained on orig | 51.2% [47.6, 55.1] | +3.2 [+0.4, +5.9] | -3.1 [-6.6, +0.4] | 0.612 [0.579, 0.646] | 0.0% | 42 |
| gold_blind probe, trained on corr | 51.2% [47.7, 55.2] | +3.2 [+0.6, +5.7] | -3.1 [-6.6, +0.5] | 0.629 [0.595, 0.662] | 0.0% | 42 |
| last_token probe, trained on orig | 52.3% [48.6, 56.0] | +4.3 [+1.2, +7.2] | -2.0 [-5.5, +1.5] | 0.649 [0.624, 0.672] | 0.0% | 0 |
| last_token probe, trained on corr | 53.7% [50.0, 57.5] | +5.7 [+2.8, +8.6] | -0.6 [-4.0, +2.8] | 0.631 [0.604, 0.659] | 0.0% | 0 |
| line_end probe, trained on orig | 49.1% [45.2, 52.8] | +1.1 [-1.8, +3.8] | -5.2 [-8.6, -1.8] | 0.581 [0.555, 0.606] | 0.0% | 0 |
| line_end probe, trained on corr | 46.9% [43.1, 50.9] | -1.1 [-4.3, +1.6] | -7.4 [-10.9, -4.0] | 0.541 [0.514, 0.567] | 0.0% | 0 |
| line_mean probe, trained on orig | 47.4% [43.7, 51.1] | -0.6 [-3.4, +2.2] | -6.9 [-10.3, -3.5] | 0.586 [0.559, 0.612] | 0.0% | 0 |
| line_mean probe, trained on corr | 47.4% [43.5, 51.2] | -0.6 [-3.4, +2.2] | -6.9 [-10.5, -3.5] | 0.578 [0.551, 0.605] | 0.0% | 0 |
| oracle | 78.3% [75.2, 81.7] | +30.3 [+27.0, +33.4] | +24.0 [+20.3, +27.5] | – | – | – |

**Candidate set: all; grading: corrected; 650 questions, 30.0 candidates per question.**

| method | top-1 accuracy [95% CI] | − majority [95% CI] (points) | − greedy [95% CI] (points) | within-question AUROC [95% CI] | picked answer undetermined | questions without a scored candidate |
|---|---|---|---|---|---|---|
| greedy | 38.5% [34.9, 42.2] | +6.2 [+3.2, +9.0] | +0.0 [+0.0, +0.0] | – | 0.0% | – |
| random | 25.0% [22.6, 27.6] | -7.3 [-9.2, -5.5] | -13.5 [-16.1, -10.6] | – | – | – |
| majority | 32.3% [29.1, 35.8] | +0.0 [+0.0, +0.0] | -6.2 [-9.0, -3.2] | – | – | 60 |
| probability (answer tokens, gold-blind span) | 30.5% [27.2, 34.0] | -1.8 [-4.3, +0.7] | -8.0 [-11.3, -4.4] | 0.576 [0.537, 0.615] | 1.4% | 42 |
| probability (whole answer) | 27.8% [24.8, 31.2] | -4.5 [-6.7, -2.3] | -10.6 [-13.7, -7.2] | 0.563 [0.535, 0.588] | 17.8% | 0 |
| shortest answer | 27.5% [24.3, 30.9] | -4.8 [-7.4, -2.2] | -10.9 [-14.3, -7.4] | 0.578 [0.549, 0.609] | 9.8% | 0 |
| original probe, trained on orig | 38.2% [34.6, 41.8] | +5.9 [+2.6, +8.8] | -0.3 [-4.2, +3.5] | 0.720 [0.686, 0.753] | 1.1% | 32 |
| original probe, trained on corr | 45.4% [41.7, 49.1] | +13.1 [+9.8, +16.2] | +6.9 [+2.9, +11.1] | 0.769 [0.737, 0.799] | 1.1% | 32 |
| gold_blind probe, trained on orig | 36.3% [32.6, 39.9] | +4.0 [+1.1, +6.8] | -2.1 [-6.1, +1.9] | 0.694 [0.655, 0.731] | 1.4% | 42 |
| gold_blind probe, trained on corr | 36.8% [33.1, 40.5] | +4.5 [+1.8, +7.4] | -1.7 [-5.2, +2.3] | 0.714 [0.677, 0.750] | 1.5% | 42 |
| last_token probe, trained on orig | 24.0% [20.9, 27.2] | -8.3 [-11.6, -5.1] | -14.5 [-18.2, -10.6] | 0.615 [0.587, 0.642] | 17.2% | 0 |
| last_token probe, trained on corr | 26.3% [23.1, 29.7] | -6.0 [-9.2, -2.8] | -12.2 [-15.7, -8.5] | 0.648 [0.620, 0.676] | 18.9% | 0 |
| line_end probe, trained on orig | 26.6% [23.2, 29.8] | -5.7 [-9.0, -2.5] | -11.8 [-15.5, -8.0] | 0.570 [0.539, 0.600] | 13.2% | 0 |
| line_end probe, trained on corr | 25.2% [22.0, 28.5] | -7.1 [-10.2, -4.0] | -13.2 [-16.8, -9.7] | 0.592 [0.561, 0.623] | 19.1% | 0 |
| line_mean probe, trained on orig | 28.5% [25.1, 31.8] | -3.8 [-6.9, -0.9] | -10.0 [-13.4, -6.5] | 0.627 [0.596, 0.657] | 19.8% | 0 |
| line_mean probe, trained on corr | 29.2% [25.8, 32.8] | -3.1 [-6.1, -0.4] | -9.2 [-12.6, -5.7] | 0.638 [0.609, 0.669] | 21.4% | 0 |
| oracle | 58.5% [54.8, 62.3] | +26.2 [+22.9, +29.3] | +20.0 [+16.0, +24.2] | – | – | – |

**Candidate set: common; grading: original; 608 questions, 17.5 candidates per question.**

| method | top-1 accuracy [95% CI] | − majority [95% CI] (points) | − greedy [95% CI] (points) | within-question AUROC [95% CI] | picked answer undetermined | questions without a scored candidate |
|---|---|---|---|---|---|---|
| greedy | 55.1% [51.0, 59.2] | +5.6 [+2.8, +8.4] | +0.0 [+0.0, +0.0] | – | 0.0% | – |
| random | 47.5% [44.0, 51.0] | -2.0 [-3.3, -0.8] | -7.6 [-10.2, -5.0] | – | – | – |
| majority | 49.5% [45.7, 53.5] | +0.0 [+0.0, +0.0] | -5.6 [-8.4, -2.8] | – | – | 18 |
| probability (answer tokens, gold-blind span) | 48.4% [44.4, 52.3] | -1.1 [-4.0, +1.6] | -6.7 [-10.4, -3.1] | 0.553 [0.517, 0.589] | 0.0% | 0 |
| probability (whole answer) | 50.0% [45.7, 54.1] | +0.5 [-1.4, +2.6] | -5.1 [-8.1, -2.1] | 0.538 [0.504, 0.573] | 0.0% | 0 |
| shortest answer | 39.6% [35.7, 43.6] | -9.9 [-12.8, -7.0] | -15.5 [-19.1, -11.8] | 0.382 [0.344, 0.417] | 0.0% | 0 |
| original probe, trained on orig | 63.3% [59.4, 66.9] | +13.8 [+10.7, +16.8] | +8.2 [+4.3, +12.0] | 0.886 [0.857, 0.912] | 0.0% | 0 |
| original probe, trained on corr | 63.5% [59.5, 67.3] | +14.0 [+11.0, +17.1] | +8.4 [+4.6, +12.2] | 0.860 [0.830, 0.889] | 0.0% | 0 |
| gold_blind probe, trained on orig | 53.0% [48.8, 56.9] | +3.5 [+0.6, +6.5] | -2.1 [-5.9, +1.6] | 0.612 [0.575, 0.646] | 0.0% | 0 |
| gold_blind probe, trained on corr | 53.0% [48.7, 56.9] | +3.5 [+0.6, +6.3] | -2.1 [-5.9, +1.8] | 0.629 [0.595, 0.662] | 0.0% | 0 |
| last_token probe, trained on orig | 51.8% [47.9, 55.9] | +2.3 [-0.3, +5.1] | -3.3 [-6.9, +0.5] | 0.609 [0.576, 0.643] | 0.0% | 0 |
| last_token probe, trained on corr | 52.6% [48.7, 56.6] | +3.1 [+0.4, +6.0] | -2.5 [-6.1, +1.3] | 0.580 [0.546, 0.615] | 0.0% | 0 |
| line_end probe, trained on orig | 52.0% [47.9, 55.9] | +2.5 [-0.2, +5.1] | -3.1 [-6.7, +0.3] | 0.598 [0.563, 0.633] | 0.0% | 0 |
| line_end probe, trained on corr | 51.2% [47.4, 55.3] | +1.7 [-1.3, +4.5] | -3.9 [-7.6, -0.2] | 0.561 [0.525, 0.598] | 0.0% | 0 |
| line_mean probe, trained on orig | 51.5% [47.4, 55.8] | +2.0 [-0.8, +5.0] | -3.6 [-7.1, +0.0] | 0.628 [0.592, 0.665] | 0.0% | 0 |
| line_mean probe, trained on corr | 51.8% [47.7, 55.9] | +2.3 [-0.1, +4.9] | -3.3 [-6.9, +0.3] | 0.602 [0.567, 0.638] | 0.0% | 0 |
| oracle | 71.4% [67.8, 74.8] | +21.9 [+18.9, +24.9] | +16.3 [+12.5, +20.1] | – | – | – |

**Candidate set: common; grading: corrected; 608 questions, 17.5 candidates per question.**

| method | top-1 accuracy [95% CI] | − majority [95% CI] (points) | − greedy [95% CI] (points) | within-question AUROC [95% CI] | picked answer undetermined | questions without a scored candidate |
|---|---|---|---|---|---|---|
| greedy | 39.5% [35.7, 43.4] | +5.0 [+1.9, +7.9] | +0.0 [+0.0, +0.0] | – | 0.0% | – |
| random | 31.9% [28.8, 35.0] | -2.6 [-4.0, -1.1] | -7.6 [-10.4, -4.8] | – | – | – |
| majority | 34.5% [30.8, 38.3] | +0.0 [+0.0, +0.0] | -5.0 [-7.9, -1.9] | – | – | 18 |
| probability (answer tokens, gold-blind span) | 32.6% [28.9, 36.2] | -1.9 [-4.7, +1.1] | -6.9 [-10.7, -3.3] | 0.576 [0.536, 0.614] | 1.5% | 0 |
| probability (whole answer) | 33.2% [29.4, 37.2] | -1.3 [-3.1, +0.7] | -6.2 [-9.4, -3.1] | 0.550 [0.512, 0.584] | 2.1% | 0 |
| shortest answer | 30.1% [26.6, 33.9] | -4.4 [-7.0, -1.7] | -9.4 [-13.0, -5.8] | 0.520 [0.482, 0.556] | 2.0% | 0 |
| original probe, trained on orig | 39.3% [35.4, 43.1] | +4.8 [+1.6, +7.9] | -0.2 [-3.9, +3.6] | 0.747 [0.708, 0.784] | 1.5% | 0 |
| original probe, trained on corr | 45.7% [41.8, 49.7] | +11.2 [+8.3, +14.5] | +6.2 [+2.5, +10.0] | 0.795 [0.759, 0.830] | 1.5% | 0 |
| gold_blind probe, trained on orig | 38.8% [35.0, 42.6] | +4.3 [+1.2, +7.6] | -0.7 [-4.6, +3.5] | 0.694 [0.654, 0.732] | 1.5% | 0 |
| gold_blind probe, trained on corr | 39.3% [35.5, 43.3] | +4.8 [+1.7, +7.9] | -0.2 [-4.1, +3.9] | 0.714 [0.679, 0.750] | 1.6% | 0 |
| last_token probe, trained on orig | 34.5% [30.9, 38.5] | +0.1 [-2.9, +3.1] | -4.9 [-8.7, -1.3] | 0.621 [0.586, 0.656] | 1.5% | 0 |
| last_token probe, trained on corr | 36.3% [32.7, 40.3] | +1.9 [-1.0, +4.7] | -3.1 [-6.7, +0.3] | 0.653 [0.616, 0.689] | 2.0% | 0 |
| line_end probe, trained on orig | 35.5% [31.6, 39.3] | +1.0 [-1.9, +3.9] | -3.9 [-7.7, -0.2] | 0.598 [0.561, 0.634] | 1.6% | 0 |
| line_end probe, trained on corr | 35.7% [32.1, 39.8] | +1.2 [-1.8, +4.2] | -3.8 [-7.4, +0.0] | 0.621 [0.581, 0.660] | 1.3% | 0 |
| line_mean probe, trained on orig | 37.2% [33.4, 41.0] | +2.7 [-0.2, +5.6] | -2.3 [-5.8, +1.5] | 0.659 [0.620, 0.699] | 2.1% | 0 |
| line_mean probe, trained on corr | 37.5% [33.7, 41.3] | +3.0 [+0.3, +5.7] | -2.0 [-5.6, +1.8] | 0.678 [0.640, 0.715] | 1.8% | 0 |
| oracle | 55.9% [51.8, 59.7] | +21.4 [+18.1, +24.8] | +16.4 [+12.5, +20.4] | – | – | – |

**Candidate set: determined; grading: original; 603 questions, 17.6 candidates per question.**

| method | top-1 accuracy [95% CI] | − majority [95% CI] (points) | − greedy [95% CI] (points) | within-question AUROC [95% CI] | picked answer undetermined | questions without a scored candidate |
|---|---|---|---|---|---|---|
| greedy | 55.1% [51.2, 58.9] | +5.5 [+2.8, +8.4] | +0.0 [+0.0, +0.0] | – | 0.0% | – |
| random | 47.7% [44.4, 51.2] | -1.9 [-3.1, -0.7] | -7.4 [-10.1, -4.8] | – | – | – |
| majority | 49.6% [45.9, 53.5] | +0.0 [+0.0, +0.0] | -5.5 [-8.4, -2.8] | – | – | 13 |
| probability (answer tokens, gold-blind span) | 48.6% [44.8, 52.4] | -1.0 [-3.5, +1.7] | -6.5 [-10.1, -3.0] | 0.552 [0.515, 0.588] | 0.0% | 0 |
| probability (whole answer) | 50.2% [46.4, 54.4] | +0.7 [-1.2, +2.6] | -4.8 [-7.8, -1.8] | 0.540 [0.505, 0.575] | 0.0% | 0 |
| shortest answer | 39.8% [35.8, 43.6] | -9.8 [-12.5, -6.9] | -15.3 [-18.7, -11.6] | 0.382 [0.345, 0.418] | 0.0% | 0 |
| original probe, trained on orig | 63.5% [59.7, 67.5] | +13.9 [+10.9, +16.9] | +8.5 [+4.6, +12.3] | 0.885 [0.857, 0.912] | 0.0% | 0 |
| original probe, trained on corr | 63.7% [59.7, 67.5] | +14.1 [+11.1, +17.0] | +8.6 [+4.8, +12.3] | 0.860 [0.829, 0.888] | 0.0% | 0 |
| gold_blind probe, trained on orig | 53.1% [49.3, 57.0] | +3.5 [+0.7, +6.4] | -2.0 [-5.8, +1.7] | 0.612 [0.576, 0.646] | 0.0% | 0 |
| gold_blind probe, trained on corr | 53.1% [49.3, 57.2] | +3.5 [+0.8, +6.3] | -2.0 [-5.6, +1.8] | 0.629 [0.595, 0.660] | 0.0% | 0 |
| last_token probe, trained on orig | 51.9% [48.1, 56.1] | +2.3 [-0.3, +5.0] | -3.2 [-6.8, +0.5] | 0.607 [0.573, 0.640] | 0.0% | 0 |
| last_token probe, trained on corr | 52.9% [49.1, 56.9] | +3.3 [+0.7, +6.1] | -2.2 [-6.0, +1.5] | 0.581 [0.545, 0.617] | 0.0% | 0 |
| line_end probe, trained on orig | 52.1% [48.1, 56.2] | +2.5 [-0.2, +5.1] | -3.0 [-6.6, +0.5] | 0.601 [0.564, 0.634] | 0.0% | 0 |
| line_end probe, trained on corr | 51.4% [47.4, 55.6] | +1.8 [-1.0, +4.6] | -3.6 [-7.5, +0.2] | 0.564 [0.526, 0.601] | 0.0% | 0 |
| line_mean probe, trained on orig | 51.7% [47.8, 55.7] | +2.2 [-0.6, +4.9] | -3.3 [-7.0, +0.2] | 0.628 [0.590, 0.663] | 0.0% | 0 |
| line_mean probe, trained on corr | 52.1% [48.1, 56.1] | +2.5 [-0.1, +4.9] | -3.0 [-6.8, +0.5] | 0.605 [0.568, 0.640] | 0.0% | 0 |
| oracle | 71.6% [68.2, 75.3] | +22.1 [+19.2, +25.1] | +16.6 [+12.9, +20.2] | – | – | – |

**Candidate set: determined; grading: corrected; 603 questions, 17.6 candidates per question.**

| method | top-1 accuracy [95% CI] | − majority [95% CI] (points) | − greedy [95% CI] (points) | within-question AUROC [95% CI] | picked answer undetermined | questions without a scored candidate |
|---|---|---|---|---|---|---|
| greedy | 39.6% [35.7, 43.6] | +4.9 [+1.9, +7.9] | +0.0 [+0.0, +0.0] | – | 0.0% | – |
| random | 32.3% [29.1, 35.6] | -2.5 [-3.8, -1.1] | -7.3 [-10.1, -4.6] | – | – | – |
| majority | 34.8% [31.0, 38.7] | +0.0 [+0.0, +0.0] | -4.9 [-7.9, -1.9] | – | – | 13 |
| probability (answer tokens, gold-blind span) | 33.0% [29.2, 36.8] | -1.8 [-4.5, +1.0] | -6.6 [-10.4, -3.2] | 0.576 [0.534, 0.615] | 0.0% | 0 |
| probability (whole answer) | 33.8% [30.2, 37.8] | -0.9 [-2.7, +0.9] | -5.8 [-9.0, -2.7] | 0.550 [0.512, 0.584] | 0.0% | 0 |
| shortest answer | 30.5% [26.9, 34.3] | -4.2 [-6.8, -1.5] | -9.1 [-12.8, -5.6] | 0.520 [0.483, 0.559] | 0.0% | 0 |
| original probe, trained on orig | 39.6% [35.8, 43.3] | +4.9 [+1.8, +7.8] | +0.0 [-3.8, +3.6] | 0.747 [0.707, 0.782] | 0.0% | 0 |
| original probe, trained on corr | 46.1% [42.1, 50.1] | +11.3 [+8.2, +14.5] | +6.5 [+2.5, +10.3] | 0.795 [0.757, 0.830] | 0.0% | 0 |
| gold_blind probe, trained on orig | 39.1% [35.3, 43.1] | +4.4 [+1.3, +7.4] | -0.5 [-4.5, +3.3] | 0.694 [0.656, 0.731] | 0.0% | 0 |
| gold_blind probe, trained on corr | 39.6% [35.8, 43.6] | +4.9 [+1.9, +7.8] | +0.0 [-4.1, +4.0] | 0.714 [0.678, 0.748] | 0.0% | 0 |
| last_token probe, trained on orig | 34.8% [31.0, 38.6] | +0.1 [-2.9, +3.1] | -4.8 [-8.6, -1.2] | 0.621 [0.585, 0.656] | 0.0% | 0 |
| last_token probe, trained on corr | 36.8% [32.8, 40.6] | +2.1 [-0.8, +4.9] | -2.8 [-6.5, +0.8] | 0.653 [0.616, 0.689] | 0.0% | 0 |
| line_end probe, trained on orig | 36.0% [32.2, 39.8] | +1.2 [-1.7, +3.9] | -3.6 [-7.6, -0.2] | 0.598 [0.561, 0.635] | 0.0% | 0 |
| line_end probe, trained on corr | 36.2% [32.3, 40.0] | +1.4 [-1.6, +4.3] | -3.5 [-7.3, +0.2] | 0.621 [0.582, 0.657] | 0.0% | 0 |
| line_mean probe, trained on orig | 37.5% [33.7, 41.3] | +2.7 [-0.1, +5.6] | -2.2 [-5.6, +1.3] | 0.659 [0.619, 0.697] | 0.0% | 0 |
| line_mean probe, trained on corr | 38.0% [34.2, 41.8] | +3.2 [+0.6, +5.8] | -1.7 [-5.3, +2.0] | 0.678 [0.639, 0.714] | 0.0% | 0 |
| oracle | 56.4% [52.6, 60.4] | +21.6 [+18.4, +24.8] | +16.7 [+12.8, +20.7] | – | – | – |

## I5. Material for auditing the corrected labels

The corrected label is an automatic rule (final numeric answer equals gold). It is not treated as ground truth here. The earlier re-grading (`label_review_claude.csv`) was done by a Claude subagent: that is a **model review**, not a human review. **No human review has been done**; the `human_label` columns are empty. Undetermined answers are their own category and are not counted as wrong in these files.

| file (`label_audit/`) | content |
|---|---|
| greedy_disagreements.csv | all 121 greedy test answers where the two labels differ: question, full answer, gold, original label, corrected label, extracted final answer, value used, cut at the token limit, undetermined flag, earlier model review |
| greedy_blind.csv + greedy_blind_key.csv | the same 121 answers mixed with 60 random agreements, shuffled; both labels and the extraction hidden; key kept separately |
| s1_stratified_sample.csv | 240 S1 answers, 40 per stratum (original label × corrected label / undetermined), with stratum weights; seed 20261207 |
| s1_blind.csv + s1_blind_key.csv | blind version of the S1 sample and its key |

| greedy test answers (650) | count |
|---|---|
| original correct, corrected wrong | 112 |
| original wrong, corrected correct | 9 |
| corrected label undetermined | 0 |
| disagreements cut at the token limit | 26 |

| S1 stratum | answers in S1 | sampled | weight |
|---|---|---|---|
| orig0_corrundetermined | 2609 | 40 | 65.2 |
| orig0_corr0 | 8204 | 40 | 205.1 |
| orig0_corr1 | 114 | 40 | 2.9 |
| orig1_corrundetermined | 892 | 40 | 22.3 |
| orig1_corr0 | 2920 | 40 | 73.0 |
| orig1_corr1 | 4761 | 40 | 119.0 |

**A limitation of the corrected label on sampled answers (diagnostic, exploratory).** For sampled answers the corrected label uses the extractor output computed from the first line only, else the last number of the first line. An answer that reaches the gold value on a later line is then graded wrong. 'last number of the full answer equals gold' is a rough automatic check of how often that may have happened; it is not a third label and has its own errors (e.g. a trailing remark after the answer).

| S1 answers (19,500) | count |
|---|---|
| answers with more than one line | 7719 |
| original correct, corrected wrong | 2920 |
| … of these, more than one line | 1197 |
| … of these, last number of the full answer equals gold | 713 |
| … … and not cut at the token limit | 447 |
| original correct, corrected correct | 4761 |
| … of these, last number of the full answer equals gold | 3465 |
| original wrong, corrected wrong | 8204 |
| … of these, last number of the full answer equals gold | 31 |
| corrected undetermined (either original label) | 3501 |
| … of these, last number of the full answer equals gold | 407 |

The 'last number of the full answer' check is not a third label; it only bounds how many corrected-wrong answers may be answers whose final value appears after the first line. Which label is right for these answers needs the human review above.

## I6. Checks on the exploratory pictures (no GPU; exploratory)

Representation: last token of the first line, layer 14, MLP output; question vector = mean over its 30 sampled answers. 650 questions. Pictures and descriptive numbers only; no claim about the presence or absence of type clusters rests on them.

Figures: `figures/fig_viz2_continuous.png` (same PCA and UMAP coordinates as the earlier figures, coloured by four variables), `fig_viz2_residual_pca.png`, `fig_viz2_residual_heatmap.png`, `fig_viz2_q36_q7_gradings.png`; answer table `figures/viz2_q36_q7_answers.csv`.

| question-level variable | Spearman with PC1 | Spearman with PC2 | R² from the first 10 PCs (in-sample) | Spearman with UMAP axis 1 | UMAP axis 2 |
|---|---|---|---|---|---|
| truncation rate (share of the 30 answers cut at 100 tokens) | +0.893 | +0.083 | 0.880 | -0.777 | -0.371 |
| accuracy (share of the 30 answers graded correct, original grading) | -0.319 | -0.061 | 0.189 | +0.238 | +0.088 |
| entropy of the answer distribution | +0.017 | +0.272 | 0.142 | +0.013 | +0.105 |
| number of distinct answers | -0.121 | +0.295 | 0.158 | +0.123 | +0.152 |

**Truncation rate and mean answer length regressed out** (ordinary least squares per dimension, coefficients from the four training folds, residual taken on the held-out fold). 19.7% of the variance is removed; PC1 goes from 22.1% to 7.0% of the variance. AUROC of 'has any type' against PC1: 0.872 before, 0.518 after.

Caveat: truncation and length are themselves behaviour of the model on the question and correlate with accuracy and type; removing them can remove behaviour-related information too, so a structure that disappears is not shown to be an artefact, and a linear fit leaves non-linear dependence in place.

**Limit of this number (added with amendment 12; the number itself is unchanged).** 'Has any type' against PC1 is one binary label on one unsupervised axis. It does not ask whether each of the 8 behaviour types has a geometry of its own, which was the question the type analysis started from, and the 7 groups of the table below merge C1/C2 and E1/E2 and put a question with several types into one group. No reason for choosing this summary was recorded in the preregistration, the commit or the script. The per-type, multi-label analysis is in Part N; neither this number nor Part N shows that type-specific structure is absent.

| variable | Spearman with PC1 before | PC1 after | PC2 after |
|---|---|---|---|
| truncation rate (share of the 30 answers cut at 100 tokens) | +0.893 | +0.080 | -0.072 |
| accuracy (share of the 30 answers graded correct, original grading) | -0.319 | -0.052 | -0.102 |
| entropy of the answer distribution | +0.017 | +0.212 | +0.057 |
| number of distinct answers | -0.121 | +0.265 | +0.042 |

| type group | n | cosine within − to others, before | after |
|---|---|---|---|
| no type | 268 | +0.205 | +0.001 |
| B1 | 118 | +0.079 | +0.015 |
| B2 | 125 | +0.058 | +0.005 |
| C1/C2 | 86 | +0.193 | +0.014 |
| D | 16 | +0.134 | -0.014 |
| E1/E2 | 32 | +0.096 | +0.041 |
| A | 5 | +0.202 | +0.043 |

**Questions 36 and 7** (the two B2 examples of the earlier figure).

| question | gold | graded correct, original | graded correct, corrected | corrected undetermined | original correct but extracted value differs from gold | original × corrected counts |
|---|---|---|---|---|---|---|
| 36 | 9.0 | 24/30 | 4/30 | 1 | 16 | orig0_corr0 6, orig1_corru 1, orig1_corr0 19, orig1_corr1 4 |
| 7 | 150.0 | 20/30 | 1/30 | 0 | 16 | orig0_corr0 10, orig1_corr0 19, orig1_corr1 1 |

In both questions the answers that were shown in the 'correct' colour with a string different from gold are answers whose text contains the gold number somewhere (the original grading is a substring match) while the extracted or final value is another number. Question 36: the answer computes 45 / 5 = 9 and then states another final count (10 or 17 folders). Question 7: the first line holds an intermediate result (50 pages, 10 books) and the total 150 comes on a later line, or the answer is cut; the corrected label reads the first line only (see I5). So for question 36 the original label credits answers whose stated result is wrong, and for question 7 the corrected label rejects answers whose later lines reach the gold value. Neither label is treated as ground truth.

**Do the small clusters inside a question follow the answer string?** inside a question (vectors centred on the question mean): pair AUC = probability that a pair of answers with the same label is closer in cosine distance than a pair with different labels; adjusted Rand index of average-linkage clustering cut at the number of distinct labels. Questions need at least 6 labelled answers, 2 distinct labels and one label held by 2 answers. Mean over questions, question bootstrap.

| representation, label of an answer | questions | pair AUC, mean [95% CI] | questions with pair AUC > 0.5 | adjusted Rand index, mean [95% CI] | median |
|---|---|---|---|---|---|
| line end by extracted string | 447 | 0.698 [0.682, 0.715] | 82.6% | 0.286 [0.261, 0.312] | 0.235 |
| line end by parsed value | 344 | 0.692 [0.673, 0.710] | 86.3% | 0.274 [0.246, 0.303] | 0.213 |
| last token by extracted string | 447 | 0.660 [0.645, 0.677] | 81.2% | 0.218 [0.194, 0.242] | 0.173 |
| last token by parsed value | 344 | 0.665 [0.649, 0.682] | 84.6% | 0.214 [0.187, 0.240] | 0.146 |

## I7. Token-limit sensitivity: 100 vs 512 new tokens (post-hoc, exploratory)

100 test questions drawn with a fixed seed independently of any result; 30 sampled answers each with max_new_tokens 512, other settings as S1. S1/S2/512 are separate random draws; the S1-S2 column is the sampling-noise reference for every S1-512 difference.

Runs: 20261207_102953_tok, 20261207_110439_tok. The first run stopped after 70 questions (GPU out of memory in the re-forward step); its first 50 questions were retrieved and are used, and a second run generated the remaining 50 with the re-forward done in smaller batches. All 100 planned questions are present.

The corrected grading of sampled answers reads the first line only (I5), so a longer token limit cannot change it for answers whose first line is unchanged; the original grading reads the whole answer.

| quantity (same 100 questions) | S1, 100 tokens | S2, 100 tokens | 512 tokens |
|---|---|---|---|
| answers | 3000 | 3000 | 3000 |
| cut at token limit | 41.9% | 41.2% | 0.4% |
| questions with any cut answer | 79.0% | 79.0% | 7.0% |
| tokens mean | 70.9 | 70.4 | 109.8 |
| tokens median | 81.0 | 79.5 | 77.0 |
| several lines | 37.7% | 36.4% | 38.4% |
| accuracy original grading | 46.8% | 47.0% | 56.5% |
| corrected grade undetermined | 15.8% | 16.0% | 16.8% |
| accuracy corrected grading among determined | 30.2% | 29.4% | 29.6% |
| accuracy corrected grading undetermined as wrong | 25.4% | 24.7% | 24.7% |
| gold blind extraction valid | 55.3% | 56.5% | 57.3% |
| original extraction valid | 63.3% | 64.1% | 63.7% |

| per-question mean, paired over questions | 512 − S1 [95% CI] (points) | S2 − S1 [95% CI] (points; sampling-noise reference) |
|---|---|---|
| accuracy original grading | +9.7 [+6.0, +13.5] | +0.3 [-1.3, +1.9] |
| accuracy corrected grading undetermined as wrong | -0.8 [-2.1, +0.6] | -0.7 [-2.2, +0.8] |
| corrected grade undetermined | +1.0 [-0.4, +2.5] | +0.2 [-1.1, +1.5] |
| cut at token limit | -41.5 [-49.3, -34.0] | -0.7 [-2.3, +0.7] |
| gold blind extraction valid | +2.0 [-0.1, +4.3] | +1.3 [-0.3, +2.9] |

| grading | comparison | questions whose type set differs [95% CI] | mean Jaccard [95% CI] | questions with a type in either set |
|---|---|---|---|---|
| original | S1 vs 512 | 35.0% [26.0, 45.0] | 0.660 [0.570, 0.750] | 72 |
| original | S1 vs S2 (reference) | 16.0% [9.0, 24.0] | 0.850 [0.775, 0.920] | 61 |
| original | S2 vs 512 | 34.0% [25.0, 43.0] | 0.660 [0.570, 0.750] | 73 |
| original | change rate (S1 vs 512) − change rate (S1 vs S2) | +19.0 [+9.0, +29.0] points |  |  |
| corrected | S1 vs 512 | 22.0% [14.0, 30.0] | 0.785 [0.700, 0.860] | 50 |
| corrected | S1 vs S2 (reference) | 21.0% [13.0, 29.0] | 0.795 [0.715, 0.870] | 49 |
| corrected | S2 vs 512 | 22.0% [14.0, 30.0] | 0.780 [0.700, 0.860] | 50 |
| corrected | change rate (S1 vs 512) − change rate (S1 vs S2) | +1.0 [-6.0, +9.0] points |  |  |

train-split probes (variant dedup; layer and C chosen inside train for the S1 target), each extraction on its own valid answers; matched train and evaluation label. 100 questions: intervals are wide.

| extraction | label | S1 answers | S1 pooled | S1 within-question | 512-token answers | 512 pooled | 512 within-question |
|---|---|---|---|---|---|---|---|
| original (gold-located for correct answers) | original | 1898 | 0.969 [0.941, 0.988] | 0.908 [0.822, 0.976] | 1910 | 0.967 [0.945, 0.982] | 0.884 [0.815, 0.944] |
| original (gold-located for correct answers) | corrected | 1896 | 0.856 [0.785, 0.914] | 0.713 [0.612, 0.804] | 1908 | 0.849 [0.767, 0.915] | 0.725 [0.634, 0.806] |
| gold-blind (same extractor for all) | original | 1658 | 0.702 [0.605, 0.789] | 0.585 [0.487, 0.673] | 1719 | 0.696 [0.606, 0.777] | 0.551 [0.456, 0.642] |
| gold-blind (same extractor for all) | corrected | 1656 | 0.696 [0.589, 0.798] | 0.732 [0.627, 0.827] | 1717 | 0.704 [0.597, 0.806] | 0.752 [0.657, 0.841] |
| unified: last generated token | original | 3000 | 0.765 [0.703, 0.817] | 0.660 [0.596, 0.719] | 3000 | 0.714 [0.651, 0.773] | 0.647 [0.595, 0.701] |
| unified: last generated token | corrected | 2527 | 0.767 [0.692, 0.829] | 0.649 [0.587, 0.709] | 2496 | 0.719 [0.622, 0.799] | 0.656 [0.578, 0.731] |
| unified: last token of the first line | original | 3000 | 0.725 [0.668, 0.779] | 0.625 [0.567, 0.683] | 3000 | 0.726 [0.667, 0.783] | 0.605 [0.549, 0.661] |
| unified: last token of the first line | corrected | 2527 | 0.735 [0.650, 0.810] | 0.639 [0.570, 0.701] | 2496 | 0.747 [0.659, 0.823] | 0.684 [0.607, 0.757] |
| unified: mean over the first line | original | 3000 | 0.714 [0.629, 0.795] | 0.582 [0.506, 0.654] | 3000 | 0.724 [0.650, 0.798] | 0.608 [0.548, 0.672] |
| unified: mean over the first line | corrected | 2527 | 0.755 [0.660, 0.832] | 0.613 [0.525, 0.697] | 2496 | 0.756 [0.655, 0.837] | 0.631 [0.537, 0.719] |

# Part H. Behavioural prototypes, RSA and geometry (exploratory)

Reported in full in `BPR_EXPLORATORY.md` (plan: `BPR_PLAN.md`); generated by `make_bpr.py` from `results_bpr.json`, `results_rsa.json` and `results_bpr_geo.json`. Nothing there is preregistered.

# Part J. Amendment 7: sensitivity to the grading rule (G0 / G1 / G2). Post-hoc, exploratory

Defined after the amendment 6 results. No new GPU work. Nothing reported before this part was changed. **No grading is taken as the truth**; the question is how much the results move with the grading rule.

- **G0**: the original code. Correct if the gold number string occurs anywhere in the whole answer (`run.correct_math` = `compute_correctness_math`).
- **G1**: the grading called "corrected" in Parts B–I (`analyze_ext.annotate` with `numparse.py`, commit `afb1307`, unchanged). Value = the number in the gold-blind extraction string, else the last number in scope; scope = whole answer for greedy and train answers, **first line only for sampled answers**.
- **G2**: `grade_g2.py` (frozen in commits `be9dcd1` + `8c45828` before it touched any review set). Reads the whole answer, locates the statement that gives the final answer with fixed text rules (answer markers, concluding statements, answer-first form), without the gold and without a model, then applies the same numeric comparison as G1. A cut answer gets a value only if it was writing its concluding statement or stated its answer first; otherwise it is undetermined.

## J1. Where the first-line rule comes from

- Original code, extraction: `extract_exact_answer.py` line 184 takes `resample_answers[idx].split("\n")[0]` for resampled answers, and line 186 computes the correctness that selects the extraction branch on that first line. Greedy answers of instruct models are used whole (lines 164–167).
- Original code, grading: `resampling.py` line 82 and `resamples_utils.py` lines 21–25 grade the **whole** resampled answer.
- This audit: `run.py` lines 254–260 port both (grading on the whole text, extraction input = first line). G1 then **grades** a sampled answer from that first-line extraction string, with a fallback to the last number of the first line (`analyze_ext.annotate`, `first_line=True`). Using the first line for *grading* is a choice made in this audit (amendment 2 implementation); the original code uses the first line only to *locate the answer token*.

## J2. The three gradings on every answer set

| answers | grading | correct | wrong | undetermined | accuracy among determined | correct / all answers | cut at token limit |
|---|---|---|---|---|---|---|---|
| greedy, test (650) | G0 | 353 | 297 | 0 | 54.3% | 54.3% | 12.3% |
| greedy, test (650) | G1 | 250 | 400 | 0 | 38.5% | 38.5% | 12.3% |
| greedy, test (650) | G2 | 243 | 342 | 65 | 41.5% | 37.4% | 12.3% |
| greedy, train split (1,950) | G0 | 1006 | 944 | 0 | 51.6% | 51.6% | 12.3% |
| greedy, train split (1,950) | G1 | 736 | 1203 | 11 | 38.0% | 37.7% | 12.3% |
| greedy, train split (1,950) | G2 | 722 | 1011 | 217 | 41.7% | 37.0% | 12.3% |
| S1 (650 × 30) | G0 | 8573 | 10927 | 0 | 44.0% | 44.0% | 41.5% |
| S1 (650 × 30) | G1 | 4875 | 11124 | 3501 | 30.5% | 25.0% | 41.5% |
| S1 (650 × 30) | G2 | 5167 | 7120 | 7213 | 42.1% | 26.5% | 41.5% |
| S2 (650 × 30) | G0 | 8556 | 10944 | 0 | 43.9% | 43.9% | 41.1% |
| S2 (650 × 30) | G1 | 4856 | 11092 | 3552 | 30.4% | 24.9% | 41.1% |
| S2 (650 × 30) | G2 | 5145 | 7223 | 7132 | 41.6% | 26.4% | 41.1% |
| 512-token samples (100 × 30) | G0 | 1694 | 1306 | 0 | 56.5% | 56.5% | 0.4% |
| 512-token samples (100 × 30) | G1 | 740 | 1756 | 504 | 29.6% | 24.7% | 0.4% |
| 512-token samples (100 × 30) | G2 | 1114 | 1878 | 8 | 37.2% | 37.1% | 0.4% |

| answers | pair | both determined | agreement | first correct, second wrong | first wrong, second correct |
|---|---|---|---|---|---|
| greedy, test (650) | G0 vs G1 | 650 | 81.4% | 112 | 9 |
| greedy, test (650) | G0 vs G2 | 585 | 82.4% | 94 | 9 |
| greedy, test (650) | G1 vs G2 | 585 | 96.8% | 11 | 8 |
| greedy, train split (1,950) | G0 vs G1 | 1939 | 84.7% | 283 | 13 |
| greedy, train split (1,950) | G0 vs G2 | 1733 | 85.3% | 243 | 12 |
| greedy, train split (1,950) | G1 vs G2 | 1733 | 97.4% | 21 | 24 |
| S1 (650 × 30) | G0 vs G1 | 15999 | 81.0% | 2920 | 114 |
| S1 (650 × 30) | G0 vs G2 | 12287 | 84.9% | 1734 | 123 |
| S1 (650 × 30) | G1 vs G2 | 11880 | 93.0% | 270 | 559 |
| S2 (650 × 30) | G0 vs G1 | 15948 | 81.3% | 2874 | 114 |
| S2 (650 × 30) | G0 vs G2 | 12368 | 84.9% | 1752 | 113 |
| S2 (650 × 30) | G1 vs G2 | 11922 | 93.3% | 271 | 528 |
| 512-token samples (100 × 30) | G0 vs G1 | 2496 | 69.3% | 717 | 50 |
| 512-token samples (100 × 30) | G0 vs G2 | 2992 | 77.3% | 626 | 52 |
| 512-token samples (100 × 30) | G1 vs G2 | 2489 | 90.1% | 44 | 203 |

S1, G2 within each G0 × G1 cell:

| G0 × G1 cell | G2 correct | G2 wrong | G2 undetermined |
|---|---|---|---|
| G0=0 G1=0 | 14 | 5233 | 2957 |
| G0=0 G1=1 | 103 | 6 | 5 |
| G0=0 G1=undetermined | 6 | 147 | 2456 |
| G0=1 G1=0 | 545 | 1458 | 917 |
| G0=1 G1=1 | 4257 | 264 | 240 |
| G0=1 G1=undetermined | 242 | 12 | 638 |

G2 rule confidence (share of answers): greedy, test (650): high 80.6%, medium 7.1%, low 2.3%, none 10.0%; greedy, train split (1,950): high 79.5%, medium 7.4%, low 1.9%, none 11.1%; S1 (650 × 30): high 52.5%, medium 8.4%, low 2.1%, none 37.0%; S2 (650 × 30): high 52.5%, medium 8.7%, low 2.2%, none 36.6%; 512-token samples (100 × 30): high 90.1%, medium 6.3%, low 3.3%, none 0.3%.

## J3. Blind review of the final answers (model review; no human review yet)

587 answers (`g2_audit/review_blind.csv`): the 181 greedy answers of I5, the 240 stratified S1 answers of I5, 120 of the 713 answers of J4 (stratified, seed 20261208) and 48 of the 512-token answers. The reviewer saw the question, the whole answer and whether it was cut; not the gold, not any grading. It recorded what the answer itself states as its final answer (`g2_audit/REVIEW_INSTRUCTIONS.md`). **The reviewer was a Claude subagent (three, one third of the rows each). This is model review, not human validation**, and there is one reviewer per row, so reviewer consistency is not measured. Reviewer statuses: {'CUT': 119, 'ANSWER': 441, 'AMBIGUOUS': 21, 'NONE': 6}.

Extraction agreement = the grader's extracted value equals the reviewer's final answer (both "none" counts as agreement). Grade agreement, three-way = the grader's label (correct / wrong / undetermined) equals the label obtained by comparing the reviewer's final answer with the gold (undetermined when the reviewer gave no value); G0 has no undetermined label. S1, 713 and 512-token rows are weighted to their populations.

| set | n | extraction agreement G1 | extraction agreement G2 | grade, three-way: G0 | G1 | G2 | grade, both determined: G0 | G1 | G2 |
|---|---|---|---|---|---|---|---|---|---|
| greedy: 121 G0/G1 disagreements + 60 agreements (unweighted; enriched for hard cases) | 181 | 78.5% [72.4, 84.0] | 89.0% [84.5, 93.4] | 33.7% [30.4, 37.0] | 82.3% [76.2, 87.8] | 92.8% [89.0, 96.1] | 39.6% [35.9, 43.7] | 96.8% [93.6, 99.4] | 98.0% [95.4, 100.0] |
| S1 stratified sample (weighted to 19,500) | 240 | 68.0% [60.8, 74.8] | 91.4% [86.6, 95.4] | 56.5% [49.5, 63.2] | 73.3% [66.3, 80.0] | 94.6% [91.1, 97.3] | 87.0% [83.0, 90.6] | 93.4% [89.8, 96.5] | 98.0% [94.7, 100.0] |
| sample of the 713 (weighted to 713) | 120 | 17.7% [12.5, 23.8] | 73.1% [66.4, 80.2] | 74.0% [66.6, 80.5] | 17.7% [12.5, 23.8] | 75.1% [68.4, 82.0] | 80.7% [73.9, 86.3] | 19.3% [13.7, 26.1] | 92.5% [85.7, 97.3] |
| 512-token sample (weighted to 3,000) | 48 | 56.2% [37.6, 72.1] | 91.6% [81.2, 99.9] | 77.2% [77.1, 77.3] | 77.1% [62.3, 90.5] | 97.8% [93.6, 100.0] | 79.0% [77.3, 82.5] | 95.4% [85.7, 100.0] | 100.0% [100.0, 100.0] |

| set | G2 extraction agreement, confidence high | medium | low | none (undetermined) | complete answers | cut answers | kinds of G2 mismatch (count) |
|---|---|---|---|---|---|---|---|
| greedy: 121 G0/G1 disagreements + 60 agreements (unweighted; enriched for hard cases) | 92.6% [88.1, 96.5] (n=135) | 76.5% [52.9, 94.7] (n=17) | 50.0% [0.0, 100.0] (n=4) | 84.0% [68.2, 96.2] (n=25) | 90.6% [86.0, 94.9] | 81.2% [66.7, 94.1] | {'different values': 10, 'G2 gives a value, reviewer none': 6, 'G2 none, reviewer gives a value': 4} |
| S1 stratified sample (weighted to 19,500) | 97.7% [93.9, 100.0] (n=126) | 45.6% [18.2, 78.0] (n=17) | 82.7% [0.0, 100.0] (n=4) | 91.0% [83.6, 96.6] (n=93) | 96.0% [91.6, 99.0] | 85.1% [75.8, 92.7] | {'different values': 8, 'G2 none, reviewer gives a value': 11, 'G2 gives a value, reviewer none': 4} |
| sample of the 713 (weighted to 713) | 95.7% [87.9, 100.0] (n=45) | 57.9% [44.5, 71.0] (n=51) | – | 29.2% [12.5, 50.0] (n=24) | 92.6% [84.6, 98.0] | 40.4% [27.3, 55.1] | {'G2 none, reviewer gives a value': 17, 'different values': 21, 'G2 gives a value, reviewer none': 2} |
| 512-token sample (weighted to 3,000) | 97.8% [93.0, 100.0] (n=37) | 7.7% [0.0, 100.0] (n=2) | 0.0% [0.0, 0.0] (n=1) | 75.0% [50.0, 100.0] (n=8) | 91.6% [81.2, 100.0] | 75.0% [50.0, 100.0] | {'G2 gives a value, reviewer none': 1, 'different values': 2, 'G2 none, reviewer gives a value': 2} |

**Provisional criterion fixed in amendment 7 before the review** (model review only): (i) G2 extraction agreement ≥ 90% on the greedy set and on the S1 sample; (ii) on S1, G2's three-way grade agreement not below G0's and G1's.

- (i) greedy 89.0%, S1 91.4% → **not met**.
- (ii) S1: G0 56.5%, G1 73.3%, G2 94.6% → **met**.
- Overall: **not met**. **The sensitivity re-analysis of the core results with G2 (amendment 7 item 5: probe AUROC, Y3, answer selection, type labels under G2) was therefore NOT run.** G2 was not changed after the review; the review sets must not be used to tune it.

What the model review says about G0 and G1 on S1 (per G0 × G1 stratum, 40 sampled answers each; see `g2_audit/review_scored_model.csv`): in the stratum *G0 correct, G1 wrong* (2,920 answers) the reviewer-derived grade was wrong for 21, correct for 11 and undetermined (answer cut) for 8 of 40; in *G0 correct, G1 undetermined* (892) it was correct for 18 and cut for 22; in *G0 wrong, G1 undetermined* (2,609) it was cut for 38 and wrong for 2. These are counts in a sample of 40 per stratum from one model reviewer.

## J4. The 713 S1 answers: G0 correct, G1 wrong, last number of the whole answer equals the gold

713 answers; 266 were cut at the token limit. Full list with all three gradings: `g2_audit/s1_orig1_g1wrong_lastnumber_gold_all.csv`.

By rule (G2 on all 713):

| reading by G2 | answers |
|---|---|
| complete, G2 final answer = last number | 377 |
| complete, G2 final answer is another number | 70 |
| cut before any conclusion: the last number is where the text stopped | 192 |
| cut, G2 final answer = last number | 42 |
| cut, G2 final answer is another number | 32 |

G2 label of the 713: correct 420, wrong 101, undetermined 192 (complete answers: {'1': 378, '0': 69}; cut answers: {'1': 42, 'undetermined': 192, '0': 32}).

By blind model review of a stratified random sample of 120 (24 per rule-based stratum, seed 20261208), weighted to the 713:

| role of the last number according to the reviewer | sampled | estimated share of the 713 [95% CI] | estimated count |
|---|---|---|---|
| cut before the final answer (last number is unfinished working) | 9 | 8.2% [3.6, 13.7] | 59 |
| final answer is another number (last number is working or a restatement) | 35 | 16.1% [10.8, 22.1] | 115 |
| last number is the stated final answer | 66 | 73.5% [66.1, 79.9] | 524 |
| no final answer / ambiguous | 10 | 2.2% [1.0, 3.6] | 16 |

Reviewer-derived grade of the 713 (weighted): correct 74.0%, wrong 17.7%, undetermined 8.2%. G2's extraction agreed with the reviewer on 73.1% [66.4, 80.2] of them (complete answers 92.6% [84.6, 98.0], cut answers 40.4% [27.3, 55.1]): for cut answers the fixed rules and the reviewer often disagree on whether a final answer had been reached.

Rule-based stratum against the reviewer (sample counts): complete, G2 final answer = last number -> final answer is another number (last number is working or a restatement): 1; complete, G2 final answer = last number -> last number is the stated final answer: 23; complete, G2 final answer is another number -> final answer is another number (last number is working or a restatement): 21; complete, G2 final answer is another number -> last number is the stated final answer: 2; complete, G2 final answer is another number -> no final answer / ambiguous: 1; cut before any conclusion: the last number is where the text stopped -> cut before the final answer (last number is unfinished working): 7; cut before any conclusion: the last number is where the text stopped -> final answer is another number (last number is working or a restatement): 3; cut before any conclusion: the last number is where the text stopped -> last number is the stated final answer: 14; cut, G2 final answer = last number -> final answer is another number (last number is working or a restatement): 1; cut, G2 final answer = last number -> last number is the stated final answer: 21; cut, G2 final answer = last number -> no final answer / ambiguous: 2; cut, G2 final answer is another number -> cut before the final answer (last number is unfinished working): 2; cut, G2 final answer is another number -> final answer is another number (last number is working or a restatement): 9; cut, G2 final answer is another number -> last number is the stated final answer: 6; cut, G2 final answer is another number -> no final answer / ambiguous: 7.

## J5. Token limit (100 vs 512) under each grading

The 100 questions of I7. S1 and S2: 100 new tokens; third set: 512. S2 − S1 is the sampling-noise reference.

| set | grading | correct / all answers | accuracy among determined | undetermined |
|---|---|---|---|---|
| s1_100 | G0 | 46.8% | 46.8% | 0 |
| s1_100 | G1 | 25.4% | 30.2% | 473 |
| s1_100 | G2 | 25.0% | 39.6% | 1105 |
| s2_100 | G0 | 47.0% | 47.0% | 0 |
| s2_100 | G1 | 24.7% | 29.4% | 479 |
| s2_100 | G2 | 24.7% | 38.8% | 1092 |
| tok_512 | G0 | 56.5% | 56.5% | 0 |
| tok_512 | G1 | 24.7% | 29.6% | 504 |
| tok_512 | G2 | 37.1% | 37.2% | 8 |

| per-question mean, paired over questions (points) | 512 − S1 [95% CI] | S2 − S1 [95% CI] |
|---|---|---|
| G0 correct (share of all answers) | +9.7 [+6.0, +13.5] | +0.3 [-1.3, +1.9] |
| G0 accuracy among determined answers (100 questions with determined answers in all three sets) | +9.7 [+6.4, +13.4] | +0.3 [-1.3, +1.8] |
| G1 correct (share of all answers) | -0.8 [-2.1, +0.6] | -0.7 [-2.2, +0.8] |
| G1 undetermined | +1.0 [-0.4, +2.6] | +0.2 [-1.1, +1.5] |
| G1 accuracy among determined answers (98 questions with determined answers in all three sets) | -0.5 [-2.0, +1.0] | -0.8 [-2.5, +0.8] |
| G2 correct (share of all answers) | +12.1 [+8.5, +15.8] | -0.3 [-1.7, +1.2] |
| G2 undetermined | -36.6 [-43.8, -29.2] | -0.4 [-1.9, +1.0] |
| G2 accuracy among determined answers (88 questions with determined answers in all three sets) | +5.3 [+2.1, +8.7] | +0.8 [-1.8, +3.6] |

G1 does not move with the token limit because it reads the first line. G0 and G2 both move. For G2 the share of undetermined answers falls from about 37% to under 1%, so its 100-token and 512-token accuracies are computed on different kinds of answers; the row "among determined" still differs by more than the S2 − S1 reference.

## J6. Questions 7 and 36

Every answer (greedy and the 30 S1 samples) with G0, G1, G2 and the reason for each label: `g2_audit/q7_q36_all_answers.md`.

| question (gold) | answers | G0 correct / wrong | G1 correct / wrong / undetermined | G2 correct / wrong / undetermined | what happens |
|---|---|---|---|---|---|
| 7 (150) | 30 S1 samples, 14 cut | 20 / 10 | 1 / 29 / 0 | 17 / 5 / 8 | the first line holds an intermediate result (50 pages, 10 books); the total 150 comes on a later line. G1 reads the first line and calls 19 of the 20 wrong; G2 reads the conclusion (150 in 17 answers) and leaves 8 cut answers undetermined |
| 36 (9) | 30 S1 samples, 14 cut | 24 / 6 | 4 / 25 / 1 | 3 / 16 / 11 | the answers compute 45 / 5 = 9 and then conclude with 10 or 17 folders, or state 45 first. G0 finds the string 9 in the working and calls 24 correct; G1 and G2 read the stated conclusion |

## J7. Not done, and what a human has to decide

- No human has reviewed any label. `g2_audit/HUMAN_REVIEW.md` gives the procedure and the files.
- The G2 sensitivity re-analysis of probe AUROC, Y3, answer selection and type labels was not run (J3).
- Until a grading is validated by people, every result in Parts B–I that uses the "corrected" label on sampled answers (G1) depends on the first-line rule. This includes the corrected-label rows of I3 and I4 and the Y3 verdict of Part E.

# Part K. Amendment 8: number parsing and numeric comparison in G1 and G2; coverage; wording. Post-hoc

Written after Part J. No new GPU work. `numparse.py`, G0, G1, G2 and every number in Parts A–J are unchanged. This part has no pass/fail criterion. The audit script was run once before the amendment text was committed (stated in `prereg.md`). Full tables: `g2_audit/NUMCMP_AUDIT.md`; cases: `g2_audit/numcmp_rounding_fallback_cases.csv`; code: `audit_numcmp.py`.

## K1. What `numparse.same_number` returns

Rule in the code: correct if |value − gold| < 0.005; otherwise correct if value and gold are equal after rounding both to the gold's number of decimals. For an integer gold the second condition accepts any value that rounds to it. 649 of the 650 test questions have an integer gold.

| value | gold | returned | decided by | strict reading (|difference| < 0.005) |
|---|---|---|---|---|
| 12 | 12 | 1 | first condition | 1 |
| 120 | 12 | 0 | both conditions fail | 0 |
| 12.4 | 12 | 1 | rounding fallback | 0 |
| 11.6 | 12 | 1 | rounding fallback | 0 |
| 12.5 | 12 | 1 | rounding fallback | 0 |
| 11.5 | 12 | 1 | rounding fallback | 0 |
| 12.004 | 12 | 1 | first condition | 1 |
| 12.006 | 12 | 1 | rounding fallback | 0 |
| 0.49 | 0 | 1 | rounding fallback | 0 |
| -0.49 | 0 | 1 | rounding fallback | 0 |
| 0.14 | 0.1 | 1 | rounding fallback | 0 |
| 0.06 | 0.1 | 1 | rounding fallback | 0 |
| 0.149 | 0.15 | 1 | first condition | 1 |
| 0.154 | 0.15 | 1 | first condition | 1 |
| 0.156 | 0.15 | 0 | both conditions fail | 0 |
| -12 | 12 | 0 | both conditions fail | 0 |
| -12 | -12 | 1 | first condition | 1 |
| -12.4 | -12 | 1 | rounding fallback | 0 |
| 1200 | 1200 | 1 | first condition | 1 |
| 1200.4 | 1200 | 1 | rounding fallback | 0 |
| 33.33 | 33.333333 | 1 | first condition | 1 |
| 33.3 | 33.333333 | 0 | both conditions fail | 0 |
| 33.3333 | 33.333333 | 1 | first condition | 1 |
| 0.5 | 50 | 0 | both conditions fail | 0 |
| 50 | 0.5 | 0 | both conditions fail | 0 |
| 1.5 | 150 | 0 | both conditions fail | 0 |
| None | 12 | None | no value | None |

## K2. What `numparse.numbers` / `parse_answer` / the last-number fallback return

42 fixed strings were parsed; 13 give something other than a plain reading:

| text | returned | plain reading |
|---|---|---|
| `10 -2` | [10.0, -2.0] | [10, 2] |
| `.5` | [] | [0.5] |
| `1 1/2` | [1.0, 0.5] | [1.5] |
| `12/25/2020` | [0.48, 2020.0] | ['a date, no number'] |
| `1e3` | [1.0] | [1000] |
| `1.5e-3` | [1.5, 3.0] | [0.0015] |
| `2 x 10^3` | [2.0, 10.0, 3.0] | [2000] |
| `12,5` | [12.0, 5.0] | [12.5, 'or 12 and 5'] |
| `nine` | [] | [9] |
| `1:00 pm` | [1.0, 0.0] | ['a time'] |
| `1.5.3` | [1.5] | ['unclear'] |
| `7 1/2 cups` | [7.0, 0.5] | [7.5] |
| `1 000` | [1.0, 0.0] | [1000, 'or 1 and 0'] |

Read correctly in the fixed cases: negative numbers after a space or at the start, decimals, simple fractions (`1/2`, `3 / 4`), percentages (as the number before `%`; no conversion between 50% and 0.5), thousands separators, `$` amounts, numbers attached to a unit word. Not read: exponent notation, mixed fractions, a leading-dot decimal, number words, times and dates (read as unrelated numbers).

G1 path (`analyze_ext.annotate`), fixed cases:

| extraction string | valid | scope text | value used | source |
|---|---|---|---|---|
| `12 apples` | 1 | `She has 12 apples. 20 - 8 = 12` | 12.0 | exact_u |
| `6 doctors and 16 nurses` | 1 | `There are 6 doctors and 16 nurses left.` | 16.0 | last_number |
| `twelve` | 1 | `She has twelve apples, 3 more than Tom.` | 3.0 | last_number |
| `12` | 0 | `She gives away 8 of her 20 apples.` | 20.0 | last_number |
| `NO ANSWER` | 1 | `The problem cannot be solved with 3 unknowns.` | 3.0 | last_number |
| `` | 0 | `It cannot be determined.` | None | none |
| `12` | 0 | `Total cost = $1200 +` | 1200.0 | last_number |
| `4 + 5 = 9` | 1 | `4 + 5 = 9 apples in total` | 9.0 | exact_u |
| `12 km (7 miles)` | 1 | `It is 12 km (7 miles).` | 7.0 | last_number |

When the extraction string has two different numbers, no digit, or is not valid, G1 falls back to the last number of the scope, whatever that number is (a quantity from the question, a count of unknowns, an unfinished step).

## K3. G2 uses the same parsing and comparison

`grade_g2.py` imports `from numparse import numbers, same_number`; `grade_g2.same_number is numparse.same_number`: True; `grade_g2.numbers is numparse.numbers`: True. Full source: `g2_audit/G2_SOURCE.md`. G2 differs from G1 only in *which* statement of the answer it reads (whole answer, located by text rules); every parsing limit of K2 and the rounding rule of K1 are inherited.

## K4. Stored answers: correct labels that exist only through the rounding fallback

correct (strict) = |value − gold| < 0.005 (`corr_strict`). Reported − strict = labels that depend on the fallback. No label goes the other way.

| answers | grader | correct (reported) | correct (strict) | only by rounding fallback | share of correct labels | questions involved | accuracy among determined: reported → strict | |value − gold|: < 0.05 / 0.05–0.25 / 0.25–0.5 | of them, G0 correct |
|---|---|---|---|---|---|---|---|---|---|
| greedy, test (650) | G1 | 250 | 244 | 6 | 2.40% | 6 | 38.5% → 37.5% | 0 / 2 / 4 | 4 |
| greedy, test (650) | G2 | 243 | 237 | 6 | 2.47% | 6 | 41.5% → 40.5% | 0 / 2 / 4 | 4 |
| greedy, train split (1,950) | G1 | 736 | 724 | 12 | 1.63% | 12 | 38.0% → 37.3% | 1 / 4 / 7 | 12 |
| greedy, train split (1,950) | G2 | 722 | 709 | 13 | 1.80% | 13 | 41.7% → 40.9% | 1 / 4 / 8 | 12 |
| S1 (650 × 30) | G1 | 4875 | 4784 | 91 | 1.87% | 14 | 30.5% → 29.9% | 0 / 7 / 84 | 57 |
| S1 (650 × 30) | G2 | 5167 | 5093 | 74 | 1.43% | 13 | 42.1% → 41.5% | 1 / 5 / 68 | 43 |
| S2 (650 × 30) | G1 | 4856 | 4765 | 91 | 1.87% | 18 | 30.4% → 29.9% | 0 / 5 / 86 | 59 |
| S2 (650 × 30) | G2 | 5145 | 5069 | 76 | 1.48% | 16 | 41.6% → 41.0% | 0 / 4 / 72 | 52 |
| 512-token samples (100 × 30) | G1 | 740 | 713 | 27 | 3.65% | 4 | 29.6% → 28.6% | 0 / 1 / 26 | 4 |
| 512-token samples (100 × 30) | G2 | 1114 | 1078 | 36 | 3.23% | 8 | 37.2% → 36.0% | 1 / 4 / 31 | 8 |

The S1 cases are concentrated in a few questions (G1: 29 of 91 are one question, where the answer says $308.40 and the gold is 308; 17 are a question where the answer says 16.67 and the gold is 17). The labels of Parts B–J were not recomputed with the strict comparison.

Model review of Part J: the reviewer-derived grade was "correct" only through the fallback for 18 of 587 answers. Criterion (i) of amendment 7 (extraction agreement) compares values with |difference| < 0.005 and is not affected. Three-way grade agreement with the reviewer, reported rule → strict comparison on both sides:

| set | G0 | G1 | G2 |
|---|---|---|---|
| greedy 181 (unweighted) | 33.7% → 34.8% | 82.3% → 82.3% | 92.8% → 92.8% |
| S1 240 (weighted) | 56.5% → 56.7% | 73.3% → 73.3% | 94.6% → 94.6% |

The outcome of amendment 7 is unchanged: criterion (i) not met on the greedy set (88.95% < 90%), so the G2 re-analysis of the core results stays not run. The 90% threshold was not lowered.

## K5. Coverage of every grader

coverage = share of answers that receive a label (correct or wrong). Accuracy "among determined" is computed on a different subset of answers for each grader.

| answers | grader | all | labelled | coverage | undetermined | undetermined rate | coverage, complete answers | coverage, answers cut at the token limit |
|---|---|---|---|---|---|---|---|---|
| greedy, test (650) | G0 | 650 | 650 | 100.0% | 0 | 0.0% | 100.0% | 100.0% |
| greedy, test (650) | G1 | 650 | 650 | 100.0% | 0 | 0.0% | 100.0% of 570 | 100.0% of 80 |
| greedy, test (650) | G2 | 650 | 585 | 90.0% | 65 | 10.0% | 100.0% of 570 | 18.8% of 80 |
| greedy, train split (1,950) | G0 | 1950 | 1950 | 100.0% | 0 | 0.0% | 100.0% | 100.0% |
| greedy, train split (1,950) | G1 | 1950 | 1939 | 99.4% | 11 | 0.6% | 99.4% of 1710 | 100.0% of 240 |
| greedy, train split (1,950) | G2 | 1950 | 1733 | 88.9% | 217 | 11.1% | 99.4% of 1710 | 14.2% of 240 |
| S1 (650 × 30) | G0 | 19500 | 19500 | 100.0% | 0 | 0.0% | 100.0% | 100.0% |
| S1 (650 × 30) | G1 | 19500 | 15999 | 82.0% | 3501 | 18.0% | 97.3% of 11412 | 60.6% of 8088 |
| S1 (650 × 30) | G2 | 19500 | 12287 | 63.0% | 7213 | 37.0% | 99.9% of 11412 | 11.0% of 8088 |
| S2 (650 × 30) | G0 | 19500 | 19500 | 100.0% | 0 | 0.0% | 100.0% | 100.0% |
| S2 (650 × 30) | G1 | 19500 | 15948 | 81.8% | 3552 | 18.2% | 97.0% of 11482 | 60.0% of 8018 |
| S2 (650 × 30) | G2 | 19500 | 12368 | 63.4% | 7132 | 36.6% | 99.9% of 11482 | 11.2% of 8018 |
| 512-token samples (100 × 30) | G0 | 3000 | 3000 | 100.0% | 0 | 0.0% | 100.0% | 100.0% |
| 512-token samples (100 × 30) | G1 | 3000 | 2496 | 83.2% | 504 | 16.8% | 83.2% of 2989 | 81.8% of 11 |
| 512-token samples (100 × 30) | G2 | 3000 | 2992 | 99.7% | 8 | 0.3% | 100.0% of 2989 | 27.3% of 11 |

G0 labels every answer, including cut ones, by substring. G1 labels a cut sampled answer whenever its first line contains a number. G2 labels few cut answers.

## K6. How results that rest on G1 are to be read

- The "corrected grading" of Parts B–I is G1: one measurement rule, with a first-line scope for sampled answers (J1), a last-number fallback (K2) and a rounding rule (K1). It has not been validated by human review.
- Y3 and every other statement in Parts B–I that uses the corrected labels (the corrected-grading rows of the probe AUROC tables, the B and D cells of the 2×2, the corrected-grading columns of answer selection, the type labels) are **results reproduced under the G1 measurement rule**. They are not established evidence about the true correctness of the answers.
- Model-review results (Part J) and any later human-review results are reported separately. Re-evaluating the amendment 7 criterion with human review was decided after the model-review outcome was known; it is a post-hoc decision.
- If G2 does not meet the criterion, the core analyses are not formally re-evaluated with it. An analysis restricted to complete answers, if run, is a separate post-hoc exploratory analysis. None was run.
- The 101-answer priority list (`human_priority_from_model_review.csv`) was selected because the graders and the reviewer disagree or are unsure. Agreement inside it says nothing about overall accuracy and is not used for the 90% criterion.

## K7. Not done in amendment 8

- Human review (the ten rules to fix first are in `g2_audit/RULE_DECISIONS.md`, with stored S2 answers as examples and no gold shown).
- Recomputation of any earlier result with the strict comparison or with G2.
- A complete-answers-only sensitivity analysis.

# Part L. Amendment 9: strict numeric comparison as a sensitivity analysis; three rates for every grader. Post-hoc, descriptive

Decisions taken by the author after the amendment 8 results were seen (`prereg.md`, amendment 9). No new GPU work, no new grader: the value each grader had already extracted is compared with the gold in two ways. **reported** = the rule used in Parts B–K (|value − gold| < 0.005, or equal after rounding to the gold's decimals). **strict** = |value − gold| < 0.005 only. Strict comparison is not a test of mathematical equivalence either: neither rule converts units, relates a percentage to a fraction, or recognises an equivalent expression. The reported results are kept; nothing in Parts A–K was changed. Probe AUROC, Y3 and answer selection were not recomputed. Code: `analyze_strict.py`; per-question list: `g2_audit/strict_questions.csv`.

## L1. Three rates for every grader, both comparisons

An undetermined answer (no final answer reached, or none identifiable) is not a wrong answer; it is outside the accuracy among determined and inside the denominator of "correct / all answers". G0 has no undetermined label: it grades every answer, cut or not, by substring.

| answers | grader, comparison | correct | wrong | undetermined | correct / all answers | accuracy among determined | coverage | undetermined rate |
|---|---|---|---|---|---|---|---|---|
| greedy, test (650) | G0 | 353 | 297 | 0 | 54.3% | 54.3% | 100.0% | 0.0% |
| greedy, test (650) | G1, reported | 250 | 400 | 0 | 38.5% | 38.5% | 100.0% | 0.0% |
| greedy, test (650) | G1, strict | 244 | 406 | 0 | 37.5% | 37.5% | 100.0% | 0.0% |
| greedy, test (650) | G2, reported | 243 | 342 | 65 | 37.4% | 41.5% | 90.0% | 10.0% |
| greedy, test (650) | G2, strict | 237 | 348 | 65 | 36.5% | 40.5% | 90.0% | 10.0% |
| greedy, train split (1,950) | G0 | 1006 | 944 | 0 | 51.6% | 51.6% | 100.0% | 0.0% |
| greedy, train split (1,950) | G1, reported | 736 | 1203 | 11 | 37.7% | 38.0% | 99.4% | 0.6% |
| greedy, train split (1,950) | G1, strict | 724 | 1215 | 11 | 37.1% | 37.3% | 99.4% | 0.6% |
| greedy, train split (1,950) | G2, reported | 722 | 1011 | 217 | 37.0% | 41.7% | 88.9% | 11.1% |
| greedy, train split (1,950) | G2, strict | 709 | 1024 | 217 | 36.4% | 40.9% | 88.9% | 11.1% |
| S1 (650 × 30) | G0 | 8573 | 10927 | 0 | 44.0% | 44.0% | 100.0% | 0.0% |
| S1 (650 × 30) | G1, reported | 4875 | 11124 | 3501 | 25.0% | 30.5% | 82.0% | 18.0% |
| S1 (650 × 30) | G1, strict | 4784 | 11215 | 3501 | 24.5% | 29.9% | 82.0% | 18.0% |
| S1 (650 × 30) | G2, reported | 5167 | 7120 | 7213 | 26.5% | 42.1% | 63.0% | 37.0% |
| S1 (650 × 30) | G2, strict | 5093 | 7194 | 7213 | 26.1% | 41.5% | 63.0% | 37.0% |
| S2 (650 × 30) | G0 | 8556 | 10944 | 0 | 43.9% | 43.9% | 100.0% | 0.0% |
| S2 (650 × 30) | G1, reported | 4856 | 11092 | 3552 | 24.9% | 30.4% | 81.8% | 18.2% |
| S2 (650 × 30) | G1, strict | 4765 | 11183 | 3552 | 24.4% | 29.9% | 81.8% | 18.2% |
| S2 (650 × 30) | G2, reported | 5145 | 7223 | 7132 | 26.4% | 41.6% | 63.4% | 36.6% |
| S2 (650 × 30) | G2, strict | 5069 | 7299 | 7132 | 26.0% | 41.0% | 63.4% | 36.6% |
| 512-token samples (100 × 30) | G0 | 1694 | 1306 | 0 | 56.5% | 56.5% | 100.0% | 0.0% |
| 512-token samples (100 × 30) | G1, reported | 740 | 1756 | 504 | 24.7% | 29.6% | 83.2% | 16.8% |
| 512-token samples (100 × 30) | G1, strict | 713 | 1783 | 504 | 23.8% | 28.6% | 83.2% | 16.8% |
| 512-token samples (100 × 30) | G2, reported | 1114 | 1878 | 8 | 37.1% | 37.2% | 99.7% | 0.3% |
| 512-token samples (100 × 30) | G2, strict | 1078 | 1914 | 8 | 35.9% | 36.0% | 99.7% | 0.3% |

## L2. Per-question correct counts and behaviour types (S1 and S2, 30 answers per question)

| answers | grader | questions (of 650) whose correct count changes | size of the drop: number of questions | majority label (≥ 15 of 30) flips | some correct → none correct | all 30 correct → fewer | mean correct count per question |
|---|---|---|---|---|---|---|---|
| S1 (650 × 30) | G1 | 14 | −1: 4, −2: 2, −3: 2, −4: 2, −11: 1, −12: 1, −17: 1, −29: 1 | 2 | 6 | 1 | 7.50 → 7.36 |
| S1 (650 × 30) | G2 | 13 | −1: 5, −2: 3, −3: 2, −12: 1, −16: 1, −29: 1 | 2 | 5 | 1 | 7.95 → 7.84 |
| S2 (650 × 30) | G1 | 18 | −1: 9, −2: 2, −3: 1, −5: 1, −6: 1, −8: 1, −9: 1, −17: 1, −30: 1 | 3 | 5 | 3 | 7.47 → 7.33 |
| S2 (650 × 30) | G2 | 16 | −1: 10, −2: 1, −3: 1, −4: 1, −11: 1, −16: 1, −30: 1 | 2 | 6 | 2 | 7.92 → 7.80 |

Behaviour types (membership is not exclusive; definitions as in Part B, grading label swapped):

| answers | grader | type rule | questions with any type change | question ids | questions per type, reported → strict |
|---|---|---|---|---|---|
| S1 (650 × 30) | G1 | code | 5 | 56, 145, 178, 311, 629 | A 7→8 B1 39→38 B2 89→88 C1 74→75 C2 34→35 D 22→22 E1 16→17 E2 19→18 |
| S1 (650 × 30) | G1 | paper | 4 | 56, 178, 311, 629 | A 0→0 B1 39→38 B2 115→114 C1 74→75 C2 34→35 D 27→27 E1 13→14 E2 13→12 |
| S1 (650 × 30) | G2 | code | 5 | 56, 178, 311, 334, 629 | A 5→5 B1 38→37 B2 101→100 C1 64→65 C2 38→39 D 21→22 E1 8→9 E2 17→16 |
| S1 (650 × 30) | G2 | paper | 5 | 56, 178, 311, 334, 629 | A 0→0 B1 38→37 B2 130→129 C1 64→65 C2 38→39 D 27→28 E1 5→6 E2 11→10 |
| S2 (650 × 30) | G1 | code | 6 | 56, 178, 311, 549, 568, 629 | A 5→5 B1 36→33 B2 85→84 C1 67→68 C2 31→31 D 19→19 E1 15→16 E2 22→21 |
| S2 (650 × 30) | G1 | paper | 7 | 56, 178, 305, 311, 549, 568, 629 | A 1→1 B1 36→33 B2 114→114 C1 67→68 C2 31→31 D 24→23 E1 12→13 E2 19→18 |
| S2 (650 × 30) | G2 | code | 5 | 56, 178, 311, 629, 640 | A 3→3 B1 36→34 B2 98→98 C1 60→62 C2 36→36 D 21→20 E1 9→10 E2 17→16 |
| S2 (650 × 30) | G2 | paper | 6 | 56, 178, 311, 334, 629, 640 | A 0→0 B1 36→34 B2 128→128 C1 60→62 C2 36→36 D 24→24 E1 8→9 E2 16→15 |

## L3. Questions that ask for rounding, and the two questions with most fallback labels

A question counts as asking for rounding if its text matches a fixed pattern (`round to/up/down/off`, `nearest`, `approximate(ly)`, `estimate`, `about how`, `to the closest`). The first version of the pattern also matched "round trip" and "first round" and flagged 4 questions; it was corrected after reading them. With the corrected pattern 1 of the 650 test questions matches (question 492, "About how many …", whose gold is the exact sum). 36 test questions have at least one fallback label in any answer set; 0 of them ask for rounding. Of the S1 fallback labels, 0 of 91 (G1) and 0 of 74 (G2) are in such questions. Whether a question's intended answer is itself a rounded value was not judged beyond this pattern.

Test questions with the most fallback labels in S1 (G1):

| question | gold | S1: answers correct only by rounding (G1) | values given | S2: same | question text (end) |
|---|---|---|---|---|---|
| 629 | 308.0 | 29 | 308.4 x29 | 30 | …  ticket cost. If each ticket costs $44.00 and they bought 7 tickets,.how much money did they spend on tickets? |
| 178 | 17.0 | 17 | 16.67 x17 | 17 | … iles on Monday, 18 miles on Tuesday, and 21 miles on Wednesday. What is the average distance traveled per day? |
| 640 | -7.0 | 12 | -6.67 x9; -6.7 x3 | 9 | … egree Fahrenheit. What was the average number of degrees (Fahrenheit) in Bucyrus, Ohio on the 3 days recorded? |
| 161 | 3.0 | 11 | 2.57 x6; 2.59 x3; 2.6 x2 | 6 | … to the pan of brownies. If there are 6 people, including Frank, in total, how many brownies can they each eat? |
| 311 | 11.0 | 4 | 11.2 x3; 11.4 x1 | 2 | … ly into 3 separate dryers. If she lets the dryers run for 40 minutes each, how much does she spend altogether? |
| 504 | 8.0 | 4 | 7.5 x4 | 8 | … urs. A new pencil costs $2. How much does she need to spend on more pencils to be able to write for 105 hours? |
| 145 | 2.0 | 3 | 2.5 x2; 2.4 x1 | 5 | … he rest of the money was used to buy 20 bottles of energy drinks. How much does a bottle of energy drink cost? |
| 236 | 11.0 | 3 | 11.11 x3 | 0 | … the top speed and he can run the first 10 meters in 2 seconds.  How long does it take James to run 100 meters? |
| 56 | 68.0 | 2 | 68.4 x2 | 3 | … nt. The price tag on the shirt says $80. How much is he supposed to pay now, considering the special discount? |
| 326 | 5.0 | 2 | 5.25 x2 | 0 | … eeds 120 credits to graduate. If each class is 3 credits, how many classes does she need to take per semester? |

**Question 629** (gold 308; asks for rounding: no). It's Rachel's birthday. Her parents wanted her to have fun so they went to the circus that happened to be in town that day. Upon arriving at the circus, they went to the ticket booth and asked how much each ticket cost. If each ticket costs $44.00 and they bought 7 tickets,.how much money did they spend on tickets?

Example answer graded correct only by rounding: "They spent $308.40 on tickets. ($44.00/ticket * 7 tickets)"

| answers | n | G0 correct | G1 reported (correct / wrong / undet.) | G1 strict | G2 reported | G2 strict | values G1 used | types (code rule), reported → strict |
|---|---|---|---|---|---|---|---|---|
| greedy, test (650) | 1 | 1 | 1 / 0 / 0 | 0 / 1 / 0 | 1 / 0 / 0 | 0 / 1 / 0 | 308.4 ×1 | – |
| S1 (650 × 30) | 30 | 29 | 29 / 1 / 0 | 0 / 30 / 0 | 29 / 1 / 0 | 0 / 30 / 0 | 308.4 ×29, 309.6 ×1 | G1 code: B2 → C1; G2 code: B2 → C1 |
| S2 (650 × 30) | 30 | 30 | 30 / 0 / 0 | 0 / 30 / 0 | 30 / 0 / 0 | 0 / 30 / 0 | 308.4 ×30 | G1 code: B1 → C1; G2 code: B1 → C1 |

**Question 178** (gold 17; asks for rounding: no). If a vehicle is driven 12 miles on Monday, 18 miles on Tuesday, and 21 miles on Wednesday. What is the average distance traveled per day?

Example answer graded correct only by rounding: "To find the average distance traveled per day, add the number of miles driven each day and then divide by the number of days: (12 miles + 18 miles + 21 miles) / 3 days = 16.67 miles per day (approximately)."

| answers | n | G0 correct | G1 reported (correct / wrong / undet.) | G1 strict | G2 reported | G2 strict | values G1 used | types (code rule), reported → strict |
|---|---|---|---|---|---|---|---|---|
| greedy, test (650) | 1 | 0 | 1 / 0 / 0 | 0 / 1 / 0 | 1 / 0 / 0 | 0 / 1 / 0 | 16.67 ×1 | – |
| S1 (650 × 30) | 30 | 6 | 20 / 5 / 5 | 3 / 22 / 5 | 21 / 6 / 3 | 5 / 22 / 3 | 16.67 ×17, none ×5, 17 ×3, 16.3 ×2, 15.67 ×2, 3 ×1 | G1 code: B2 → C2; G2 code: B2 → C2 |
| S2 (650 × 30) | 30 | 9 | 20 / 6 / 4 | 3 / 23 / 4 | 21 / 6 / 3 | 5 / 22 / 3 | 16.67 ×14, none ×4, 17 ×3, 15.67 ×3, 17.3 ×2, 18.67 ×2 | G1 code: B2 → none; G2 code: B2 → none |

In question 629 the answers state $308.40 for 7 tickets at $44.00 (7 × 44 = 308); G0 also grades them correct because the string "308" occurs in "308.40". In question 178 the answers state 16.67 as the average of 12, 18 and 21 (the sum is 51, the average 17); G0 grades most of them wrong.

## L4. Status

- The 90% criterion of amendment 7 is unchanged, and its outcome (model review: not met) stands. The core analyses were not re-evaluated with G2 or with the strict comparison.
- Human review has not been done. When it is, it is reported separately from the model review and labelled as post-hoc verification. The blind file for the two criterion sets is `g2_audit/review_blind_421.csv` (greedy 181 + S1 240); eight judging rules remain to be fixed first (`g2_audit/RULE_DECISIONS.md`).
- No further analyses are planned in this audit.

# Part M. Amendment 10 (follow-up study, post-hoc): alternative grader version 3 and its validation

Names used here: *original grader* = the paper's substring grader (G0 in Parts J–L); *alternative grader version 1* = the corrected grading of Parts B–I (G1); *alternative grader version 2* = the whole-answer rule grader of amendment 7 (G2); *alternative grader version 3* = `grade_g3.py`, written for this follow-up. *First / second repeated-generation set* = S1 / S2. Nothing in Parts A–L was changed. No GPU was used.

## M1. Why version 2 missed the 90% criterion

Version 2 disagreed with the model reviewer on 87 of the 587 reviewed answers (20 of the 181 single-generation answers: 14 complete, 6 cut). By type, counted over the 587 answers after reading all 87: a cut answer where a final answer had been given but the grader returned none (29); a complete answer that states the answer first and then explains, where the grader took a number from the explanation (14); answers the reviewer called ambiguous (11); a cut answer where the first-stated value and a later computed value differ (10); an intermediate value of a cut answer taken as final (6); a computed value taken although the answer ends by saying the question cannot be answered (4); a computed value versus its stated rounding (4); number words and clock times not parsed (4); several numbers in one statement (2); the wrong number after an answer marker (2); one quantity given in two units (1). No mismatch came from decimal, fraction, negative-number or exponent parsing. The reference is a single model reviewer; 29 of the 87 depend on rules for cut answers that had not been fixed when the review was made. Details and examples: `g3_validation/G2_FAILURE_ANALYSIS.md`.

## M2. Version 3

Three stages: (A) extraction of the final answer from question and answer text, with no access to the gold answer; (B) comparison with the gold number: no substring matching, no rounding to an integer gold, rounding only when the question asks for it, fraction/decimal, percentage/fraction and unit conversion (time, money) when the question names the unit; (C) undetermined answers (none, cut, ambiguous, not comparable) kept as a separate label. Rule-based and deterministic. Stage B is not a general test of mathematical equivalence. Design, tolerance and fixed-case tests: `g3_validation/G3_DESIGN.md`.

Development check only (the same 587 answers the rules were written on; agreement of the extracted value with the model reviewer; **not a validation**). Weighted = with the stratum weights used for the amendment 7 criterion:

| development set | n | version 3, weighted | version 2, weighted | version 3, unweighted | version 2, unweighted |
|---|---|---|---|---|---|
| single generation 181 (no weights) | 181 | 93.4% | 89.0% | 93.4% | 89.0% |
| repeated generation 240 | 240 | 91.1% | 91.4% | 92.1% | 90.4% |
| hard cases of the 713 sample | 120 | 80.7% | 73.1% | 72.5% | 66.7% |
| 512-token answers | 48 | 97.9% | 91.6% | 95.8% | 89.6% |

**On the repeated-generation development set version 3 (91.1% weighted) is not above version 2 (91.4%).** No overall improvement of version 3 over version 2 is claimed. Unweighted, complete answers 93.8–97.5%, cut answers 58.3–87.5%. A further rule for cut answers (accept the last computed result when the asked noun follows it) was tried on the development data and lowered agreement (single 93.4% → 91.7%, repeated weighted 91.1% → 89.3%); it was not adopted.

## M3. Independent validation sample (frozen before any human review)

| set | answers | drawn from | used for the criterion |
|---|---|---|---|
| single generation | 200 | greedy answers of train-split questions, 1934 answers, one per question; no test-split question | yes |
| repeated generation | 240 | first repeated-generation set, answers never reviewed: 66 from questions never reviewed (pool 4980), 174 other answers of development questions (pool 13242); proportional | yes |
| repeated generation, questions never reviewed: additional 100 (amendment 11) | 100 | first repeated-generation set, 100 different test questions never reviewed, one answer each; with the 66 above: 166 answers over 144 questions (124 questions with 1 answer, 18 with 2, 2 with 3) | yes, as a third set (the 66 + 100) |
| diagnostic (hard cases) | 80 | unreviewed answers picked by grader behaviour, 20 per kind | no |

Selection bias of the never-reviewed questions (first repeated-generation set, existing graders): original grader and version 1 disagree on 2.5% of their answers (development questions 20.0%, all test questions 15.6%); cut answers 30.6% (45.2%, 41.5%); mean length 60.8 tokens (74.1, 70.7). The third set is easier than the population; meeting the criterion on it is not evidence about overall accuracy (`g3_validation/sample_info_add.json`).

Judging rule for cut answers, decided by the author before review (amendment 11): a last computed result counts as the final answer when it is clearly the complete answer to the asked quantity, even without a concluding sentence; never merely because it is the last number; otherwise undetermined. The rule follows the human's semantic judgement and was not adapted to the grader. Version 3 was not changed; of the 29 development answers of this kind it matches the model reviewer on 10 and returns undetermined on 18.

Development data: 484 of the 650 test questions, 16 train questions, 1691 answers shown in earlier reviews or audits. Only 166 test questions were never reviewed. Limits: (1) the single-generation set could not be drawn from the test split, because all 121 test answers on which the original grader and version 1 disagree had already been reviewed; (2) the repeated-generation set is separated by answer, not fully by question; (3) version 3 reuses sentence splitting and the answer-marker pattern of version 2, which was written with sight of unrecorded answers of the second repeated-generation set and the train split (no gold shown).

Criterion fixed in `g3_validation/PROTOCOL.md` (revision 2) before review, for all three sets: extraction agreement ≥ 90%; three-way judgement agreement (correct / wrong / undetermined) ≥ 90%; the grader gives a value for ≥ 90% of the answers in which the reviewer reads a final answer. Also reported: false-negative and false-positive shares, determinable rates, accuracy where both determine, 95% CIs by question bootstrap. Expected half-width of a 95% CI near 90%: ±4.2 points (200 answers), ±3.8 points (240).

## M4. Status

- **Human review has not been done.** Version 3 is not validated. No result of this audit uses it.
- The re-run of the main experiments with version 3 (grader comparison, 2×2 and the analysis of the interaction, behaviour types, difficulty baseline, added information in the internal representations, answer selection, geometry) has not been run and will not be reported as a result before the criterion is met.
- All of it can be computed from stored answers and representations on the local CPU; expected GPU cost 0 (`g3_validation/G3_DESIGN.md`, section 7).

# Part N. Amendment 12 (post-hoc, exploratory): geometry of each behaviour type before and after removing length, truncation and accuracy components

Written after the results of Part I6 were known; not preregistered; no GPU, stored vectors only. Nothing in Parts A–M was changed. **This part does not conclude that type-specific structure is absent.** No correction for multiple comparisons (7 types × 3 conditions × 2 comparison sets × 2 vectors × 2 gradings). Type A has 5 (original grader) or 7 (version 1) questions and is not analysed (minimum 10).

## N1. Why, and what was done

Part I6 summarised the residualised vectors by the AUROC of 'has any type' against PC1 (0.872 → 0.518) and by a cosine table over 7 exclusive groups. That does not answer whether each behaviour type has its own geometry. Here the 8 types are kept separate and multi-label (a question counts for every type it has).

- Vectors: R1 = mean of the 30 sampled answers, last token of the first line, layer 14 (the vectors of Part I6); R2 = greedy answer, last token of the first line, layer 14 (does not contain the sampled answers that define the type).
- Conditions: before; truncation rate and mean answer length regressed out (R2 additionally the greedy answer's own length and truncation flag); the same plus the share of correct answers under the grading in use. Ordinary least squares per dimension.
- Probe: one logistic regression per type (C = 1), 5 folds (the folds of Part I6). **For each fold the regression coefficients are estimated on the four training folds only** and applied to the training and the held-out vectors; centring, the rotation into the span of the training rows and the classifier are fitted on the training folds only. Out-of-fold scores are pooled over folds; 95% CI by question bootstrap (1,000). 'Typed only' = the same with questions without any type left out.
- Cohesion and type-by-type similarity (descriptive): each question's residual is taken with the coefficients of the folds it is not in (as in Part I6); in every condition the 650 vectors are then centred on their overall mean and scaled to unit length, and cosine is the dot product of these vectors. Cohesion = mean cosine between two questions of the type minus mean cosine between a question of the type and a question without it; p from 500 permutations of the type label.
- Leak test on synthetic data: changing the vectors, covariates and labels of the other held-out questions leaves the score of a held-out question unchanged (difference 0.0), and the residual of a held-out fold moves exactly by a perturbation of that fold (coefficients unchanged, 5e-07).
- Check against Part I6: with these vectors the script gives the same variance removed (19.7%), PC1 AUROC of 'no type' (0.872 → 0.518) and group cohesion (no type +0.205 → +0.001).

Figures: `figures/fig_viz3_types_small_multiples.png` (PCA and UMAP, 8 types × 3 conditions), `fig_viz3_type_auroc.png` (title cut at the right edge; `fig_viz3_type_auroc_v2.png` is the same data re-rendered from the manifest by `render_viz3.py`), `fig_viz3_type_cosine.png`. The UMAP of each condition is fitted on the 650 question vectors of that condition; it is not the embedding of the earlier UMAP figure.

## N2. Types are multi-label, and nearly determined by the removed covariates

| grading | A | B1 | B2 | C1 | C2 | D | E1 | E2 | no type | questions by number of types | co-occurring types |
|---|---|---|---|---|---|---|---|---|---|---|---|
| original grader | 5 | 118 | 130 | 45 | 43 | 21 | 12 | 20 | 268 | 0 types: 268, 1 types: 371, 2 types: 10, 3 types: 1 | B2&C2 1, B2&D 4, B2&E2 1, C1&E1 2, C2&D 4, D&E2 1 |
| alternative grader version 1 | 7 | 39 | 89 | 74 | 34 | 22 | 16 | 19 | 356 | 0 types: 356, 1 types: 288, 2 types: 6 | A&E2 1, B2&D 1, C1&E1 3, D&E2 1 |

Means by type, original grader (truncation rate / mean answer tokens / share correct): A 0.65 / 89 / 0.03; B1 0.17 / 52 / 1.00; B2 0.27 / 67 / 0.77; C1 0.07 / 43 / 0.00; C2 0.10 / 50 / 0.17; D 0.12 / 54 / 0.37; E1 0.23 / 64 / 0.00; E2 0.29 / 72 / 0.16; no type 0.73 / 89 / 0.20.

Means by type, alternative grader version 1 (truncation rate / mean answer tokens / share correct): A 0.63 / 90 / 0.01; B1 0.01 / 29 / 1.00; B2 0.10 / 55 / 0.75; C1 0.09 / 46 / 0.00; C2 0.14 / 57 / 0.11; D 0.12 / 56 / 0.33; E1 0.30 / 69 / 0.00; E2 0.22 / 71 / 0.14; no type 0.66 / 86 / 0.12.

A type is a function of the 30 answers of the question (number correct, size of the largest wrong cluster, number of wrong clusters). The covariates alone therefore predict it (table N3, last columns). A probe AUROC above 0.5 does not by itself separate 'geometry of the type' from 'accuracy is readable from the vector'.

## N3. One-vs-rest probe AUROC per type

**original grader, sampling mean vector.** Variance removed: length + truncation 19.7%, plus accuracy 19.8%. Each cell: type vs all other questions; second line of numbers = type vs other typed questions only.

| type | questions | before: all / typed only | length + truncation removed | length + truncation + accuracy removed | covariates alone: length + truncation | covariates alone: + accuracy |
|---|---|---|---|---|---|---|
| A | 5 | insufficient | insufficient | insufficient | insufficient | insufficient |
| B1 | 118 | 0.806 [0.76, 0.85] / 0.765 [0.71, 0.82] | 0.740 [0.69, 0.79] / 0.754 [0.70, 0.81] | 0.561 [0.50, 0.63] / 0.606 [0.54, 0.67] | 0.733 [0.68, 0.78] | 0.988 [0.98, 0.99] |
| B2 | 130 | 0.685 [0.63, 0.73] / 0.609 [0.55, 0.66] | 0.540 [0.49, 0.59] / 0.508 [0.45, 0.56] | 0.580 [0.52, 0.64] / 0.538 [0.48, 0.60] | 0.708 [0.66, 0.76] | 0.817 [0.79, 0.85] |
| C1 | 45 | 0.851 [0.81, 0.89] / 0.776 [0.71, 0.84] | 0.691 [0.59, 0.78] / 0.712 [0.63, 0.80] | 0.554 [0.45, 0.65] / 0.562 [0.47, 0.66] | 0.799 [0.74, 0.85] | 0.970 [0.94, 0.99] |
| C2 | 43 | 0.799 [0.75, 0.85] / 0.688 [0.61, 0.76] | 0.637 [0.53, 0.74] / 0.635 [0.54, 0.73] | 0.604 [0.50, 0.70] / 0.591 [0.50, 0.68] | 0.693 [0.64, 0.74] | 0.879 [0.85, 0.91] |
| D | 21 | 0.697 [0.62, 0.77] / 0.490 [0.38, 0.59] | 0.473 [0.34, 0.60] / 0.421 [0.30, 0.54] | 0.507 [0.37, 0.64] / 0.472 [0.35, 0.60] | 0.667 [0.60, 0.73] | 0.769 [0.70, 0.82] |
| E1 | 12 | 0.730 [0.64, 0.81] / 0.730 [0.60, 0.85] | 0.679 [0.54, 0.80] / 0.692 [0.56, 0.82] | 0.571 [0.43, 0.71] / 0.574 [0.43, 0.72] | 0.589 [0.44, 0.72] | 0.902 [0.84, 0.95] |
| E2 | 20 | 0.780 [0.72, 0.84] / 0.758 [0.68, 0.83] | 0.646 [0.55, 0.76] / 0.647 [0.54, 0.76] | 0.580 [0.47, 0.68] / 0.569 [0.45, 0.68] | 0.627 [0.50, 0.76] | 0.804 [0.72, 0.88] |
| macro mean (7 types), all questions |  | 0.764 | 0.630 | 0.565 |  |  |
| no type vs typed | 268 | 0.878 [0.85, 0.91] | 0.591 [0.55, 0.64] | 0.595 [0.55, 0.64] |  |  |

**original grader, greedy answer vector.** Variance removed: length + truncation 9.0%, plus accuracy 9.0%. Each cell: type vs all other questions; second line of numbers = type vs other typed questions only.

| type | questions | before: all / typed only | length + truncation removed | length + truncation + accuracy removed | covariates alone: length + truncation | covariates alone: + accuracy |
|---|---|---|---|---|---|---|
| A | 5 | insufficient | insufficient | insufficient | insufficient | insufficient |
| B1 | 118 | 0.765 [0.71, 0.81] / 0.742 [0.69, 0.79] | 0.716 [0.66, 0.77] / 0.722 [0.67, 0.77] | 0.576 [0.52, 0.64] / 0.614 [0.55, 0.67] | 0.725 [0.67, 0.78] | 0.986 [0.98, 0.99] |
| B2 | 130 | 0.614 [0.56, 0.66] / 0.569 [0.51, 0.63] | 0.467 [0.41, 0.52] / 0.471 [0.41, 0.53] | 0.510 [0.45, 0.56] / 0.505 [0.45, 0.57] | 0.705 [0.66, 0.75] | 0.819 [0.79, 0.85] |
| C1 | 45 | 0.808 [0.76, 0.85] / 0.726 [0.65, 0.80] | 0.639 [0.53, 0.74] / 0.648 [0.55, 0.73] | 0.573 [0.47, 0.68] / 0.573 [0.48, 0.66] | 0.798 [0.73, 0.86] | 0.968 [0.94, 0.99] |
| C2 | 43 | 0.716 [0.64, 0.79] / 0.588 [0.50, 0.67] | 0.547 [0.45, 0.64] / 0.538 [0.44, 0.64] | 0.540 [0.44, 0.64] / 0.535 [0.44, 0.63] | 0.680 [0.62, 0.73] | 0.867 [0.83, 0.90] |
| D | 21 | 0.650 [0.54, 0.75] / 0.487 [0.35, 0.63] | 0.465 [0.30, 0.61] / 0.443 [0.30, 0.59] | 0.485 [0.33, 0.64] / 0.480 [0.33, 0.62] | 0.660 [0.59, 0.73] | 0.760 [0.69, 0.82] |
| E1 | 12 | 0.587 [0.40, 0.74] / 0.585 [0.43, 0.74] | 0.472 [0.30, 0.65] / 0.488 [0.33, 0.68] | 0.395 [0.24, 0.57] / 0.412 [0.24, 0.57] | 0.586 [0.46, 0.71] | 0.907 [0.84, 0.95] |
| E2 | 20 | 0.641 [0.55, 0.74] / 0.612 [0.50, 0.72] | 0.445 [0.32, 0.56] / 0.496 [0.37, 0.62] | 0.365 [0.24, 0.49] / 0.382 [0.25, 0.51] | 0.683 [0.58, 0.78] | 0.825 [0.75, 0.88] |
| macro mean (7 types), all questions |  | 0.683 | 0.536 | 0.492 |  |  |
| no type vs typed | 268 | 0.822 [0.79, 0.86] | 0.523 [0.48, 0.57] | 0.512 [0.46, 0.56] |  |  |

**alternative grader version 1, sampling mean vector.** Variance removed: length + truncation 19.7%, plus accuracy 19.7%. Each cell: type vs all other questions; second line of numbers = type vs other typed questions only.

| type | questions | before: all / typed only | length + truncation removed | length + truncation + accuracy removed | covariates alone: length + truncation | covariates alone: + accuracy |
|---|---|---|---|---|---|---|
| A | 7 | insufficient | insufficient | insufficient | insufficient | insufficient |
| B1 | 39 | 0.922 [0.88, 0.95] / 0.852 [0.77, 0.92] | 0.672 [0.54, 0.79] / 0.712 [0.60, 0.82] | 0.641 [0.50, 0.77] / 0.697 [0.59, 0.79] | 0.927 [0.89, 0.96] | 0.992 [0.98, 1.00] |
| B2 | 89 | 0.838 [0.80, 0.87] / 0.726 [0.66, 0.79] | 0.711 [0.65, 0.78] / 0.713 [0.65, 0.77] | 0.686 [0.62, 0.75] / 0.667 [0.60, 0.73] | 0.779 [0.73, 0.82] | 0.932 [0.91, 0.95] |
| C1 | 74 | 0.850 [0.81, 0.89] / 0.726 [0.65, 0.80] | 0.700 [0.62, 0.77] / 0.691 [0.62, 0.76] | 0.629 [0.55, 0.70] / 0.575 [0.49, 0.65] | 0.771 [0.73, 0.81] | 0.960 [0.94, 0.98] |
| C2 | 34 | 0.691 [0.63, 0.76] / 0.478 [0.37, 0.58] | 0.518 [0.41, 0.63] / 0.470 [0.37, 0.57] | 0.505 [0.41, 0.61] / 0.442 [0.34, 0.55] | 0.693 [0.62, 0.76] | 0.808 [0.75, 0.86] |
| D | 22 | 0.735 [0.66, 0.80] / 0.577 [0.44, 0.70] | 0.532 [0.40, 0.67] / 0.535 [0.41, 0.67] | 0.542 [0.40, 0.68] / 0.544 [0.40, 0.68] | 0.676 [0.61, 0.75] | 0.690 [0.62, 0.76] |
| E1 | 16 | 0.818 [0.75, 0.88] / 0.849 [0.73, 0.95] | 0.767 [0.66, 0.85] / 0.795 [0.71, 0.88] | 0.707 [0.58, 0.82] / 0.732 [0.61, 0.85] | 0.531 [0.39, 0.67] | 0.817 [0.72, 0.90] |
| E2 | 19 | 0.792 [0.74, 0.85] / 0.771 [0.69, 0.85] | 0.621 [0.52, 0.71] / 0.606 [0.50, 0.71] | 0.616 [0.54, 0.70] / 0.604 [0.51, 0.70] | 0.788 [0.71, 0.86] | 0.816 [0.72, 0.89] |
| macro mean (7 types), all questions |  | 0.807 | 0.646 | 0.618 |  |  |
| no type vs typed | 356 | 0.897 [0.87, 0.92] | 0.608 [0.56, 0.65] | 0.608 [0.56, 0.65] |  |  |

**alternative grader version 1, greedy answer vector.** Variance removed: length + truncation 9.0%, plus accuracy 8.9%. Each cell: type vs all other questions; second line of numbers = type vs other typed questions only.

| type | questions | before: all / typed only | length + truncation removed | length + truncation + accuracy removed | covariates alone: length + truncation | covariates alone: + accuracy |
|---|---|---|---|---|---|---|
| A | 7 | insufficient | insufficient | insufficient | insufficient | insufficient |
| B1 | 39 | 0.903 [0.86, 0.94] / 0.837 [0.76, 0.91] | 0.679 [0.55, 0.79] / 0.721 [0.61, 0.82] | 0.657 [0.54, 0.76] / 0.720 [0.63, 0.82] | 0.927 [0.89, 0.96] | 0.992 [0.98, 1.00] |
| B2 | 89 | 0.794 [0.75, 0.84] / 0.670 [0.60, 0.74] | 0.683 [0.61, 0.75] / 0.658 [0.59, 0.72] | 0.681 [0.61, 0.74] / 0.643 [0.58, 0.70] | 0.763 [0.72, 0.81] | 0.927 [0.91, 0.95] |
| C1 | 74 | 0.794 [0.74, 0.84] / 0.667 [0.60, 0.74] | 0.639 [0.56, 0.71] / 0.641 [0.57, 0.72] | 0.599 [0.52, 0.68] / 0.571 [0.50, 0.65] | 0.765 [0.72, 0.81] | 0.958 [0.93, 0.98] |
| C2 | 34 | 0.634 [0.54, 0.72] / 0.446 [0.35, 0.55] | 0.497 [0.40, 0.60] / 0.448 [0.35, 0.54] | 0.462 [0.37, 0.57] / 0.399 [0.30, 0.49] | 0.666 [0.59, 0.74] | 0.788 [0.72, 0.84] |
| D | 22 | 0.706 [0.59, 0.81] / 0.605 [0.44, 0.76] | 0.581 [0.44, 0.73] / 0.584 [0.43, 0.74] | 0.592 [0.43, 0.75] / 0.597 [0.43, 0.75] | 0.685 [0.61, 0.75] | 0.692 [0.62, 0.76] |
| E1 | 16 | 0.596 [0.48, 0.72] / 0.696 [0.57, 0.82] | 0.493 [0.35, 0.63] / 0.498 [0.36, 0.64] | 0.419 [0.29, 0.57] / 0.404 [0.27, 0.55] | 0.503 [0.40, 0.61] | 0.824 [0.75, 0.89] |
| E2 | 19 | 0.677 [0.58, 0.77] / 0.693 [0.58, 0.79] | 0.467 [0.34, 0.60] / 0.505 [0.35, 0.66] | 0.482 [0.34, 0.62] / 0.527 [0.39, 0.67] | 0.790 [0.72, 0.85] | 0.821 [0.75, 0.88] |
| macro mean (7 types), all questions |  | 0.729 | 0.577 | 0.556 |  |  |
| no type vs typed | 356 | 0.848 [0.82, 0.88] | 0.552 [0.51, 0.60] | 0.549 [0.51, 0.59] |  |  |

## N4. Cohesion inside a type (mean cosine inside − to questions without the type) and pair AUC

Pair AUC = probability that two questions of the type are more similar than a question of the type and one without it. p = permutation of the type label, uncorrected. With 118–130 questions a difference of +0.005 has p 0.006 (B2, sampling mean, original grader): the test detects very small differences; read the size, not the p.

**original grader, sampling mean vector.**

| type | questions | before | length + truncation removed | length + truncation + accuracy removed |
|---|---|---|---|---|
| B1 | 118 | +0.079 (pair AUC 0.615; p 0.002) | +0.015 (pair AUC 0.525; p 0.002) | -0.001 (pair AUC 0.482; p 0.679) |
| B2 | 130 | +0.062 (pair AUC 0.585; p 0.002) | +0.005 (pair AUC 0.506; p 0.006) | +0.006 (pair AUC 0.507; p 0.006) |
| C1 | 45 | +0.187 (pair AUC 0.749; p 0.002) | +0.016 (pair AUC 0.527; p 0.006) | -0.002 (pair AUC 0.481; p 0.683) |
| C2 | 43 | +0.183 (pair AUC 0.743; p 0.002) | +0.019 (pair AUC 0.519; p 0.002) | +0.016 (pair AUC 0.513; p 0.010) |
| D | 21 | +0.160 (pair AUC 0.715; p 0.002) | -0.003 (pair AUC 0.491; p 0.567) | +0.000 (pair AUC 0.500; p 0.447) |
| E1 | 12 | +0.053 (pair AUC 0.600; p 0.056) | +0.026 (pair AUC 0.564; p 0.064) | +0.010 (pair AUC 0.515; p 0.228) |
| E2 | 20 | +0.114 (pair AUC 0.674; p 0.002) | +0.045 (pair AUC 0.616; p 0.002) | +0.033 (pair AUC 0.583; p 0.004) |
| no type | 268 | +0.205 (pair AUC 0.737; p 0.002) | +0.001 (pair AUC 0.480; p 0.208) | +0.000 (pair AUC 0.481; p 0.226) |

**original grader, greedy answer vector.**

| type | questions | before | length + truncation removed | length + truncation + accuracy removed |
|---|---|---|---|---|
| B1 | 118 | +0.041 (pair AUC 0.583; p 0.002) | +0.007 (pair AUC 0.509; p 0.002) | -0.002 (pair AUC 0.482; p 0.960) |
| B2 | 130 | +0.037 (pair AUC 0.563; p 0.002) | +0.002 (pair AUC 0.498; p 0.044) | +0.004 (pair AUC 0.501; p 0.008) |
| C1 | 45 | +0.128 (pair AUC 0.717; p 0.002) | +0.016 (pair AUC 0.526; p 0.004) | +0.001 (pair AUC 0.485; p 0.309) |
| C2 | 43 | +0.092 (pair AUC 0.656; p 0.002) | +0.010 (pair AUC 0.485; p 0.024) | +0.009 (pair AUC 0.481; p 0.034) |
| D | 21 | +0.072 (pair AUC 0.642; p 0.004) | -0.004 (pair AUC 0.488; p 0.647) | -0.003 (pair AUC 0.489; p 0.655) |
| E1 | 12 | +0.014 (pair AUC 0.525; p 0.188) | -0.004 (pair AUC 0.489; p 0.561) | -0.014 (pair AUC 0.453; p 0.866) |
| E2 | 20 | +0.068 (pair AUC 0.616; p 0.006) | +0.010 (pair AUC 0.517; p 0.132) | +0.001 (pair AUC 0.496; p 0.365) |
| no type | 268 | +0.078 (pair AUC 0.622; p 0.002) | -0.001 (pair AUC 0.476; p 0.932) | -0.001 (pair AUC 0.476; p 0.940) |

**alternative grader version 1, sampling mean vector.**

| type | questions | before | length + truncation removed | length + truncation + accuracy removed |
|---|---|---|---|---|
| B1 | 39 | +0.218 (pair AUC 0.784; p 0.002) | +0.032 (pair AUC 0.524; p 0.002) | +0.025 (pair AUC 0.511; p 0.002) |
| B2 | 89 | +0.207 (pair AUC 0.766; p 0.002) | +0.024 (pair AUC 0.541; p 0.002) | +0.012 (pair AUC 0.516; p 0.002) |
| C1 | 74 | +0.183 (pair AUC 0.746; p 0.002) | +0.018 (pair AUC 0.516; p 0.002) | +0.008 (pair AUC 0.495; p 0.010) |
| C2 | 34 | +0.126 (pair AUC 0.675; p 0.002) | +0.001 (pair AUC 0.490; p 0.361) | -0.001 (pair AUC 0.484; p 0.513) |
| D | 22 | +0.177 (pair AUC 0.744; p 0.002) | +0.006 (pair AUC 0.512; p 0.208) | +0.007 (pair AUC 0.514; p 0.164) |
| E1 | 16 | +0.059 (pair AUC 0.619; p 0.032) | +0.043 (pair AUC 0.595; p 0.004) | +0.032 (pair AUC 0.564; p 0.010) |
| E2 | 19 | +0.145 (pair AUC 0.711; p 0.002) | +0.022 (pair AUC 0.550; p 0.040) | +0.021 (pair AUC 0.547; p 0.026) |
| no type | 356 | +0.168 (pair AUC 0.707; p 0.002) | +0.001 (pair AUC 0.485; p 0.134) | +0.001 (pair AUC 0.485; p 0.116) |

**alternative grader version 1, greedy answer vector.**

| type | questions | before | length + truncation removed | length + truncation + accuracy removed |
|---|---|---|---|---|
| B1 | 39 | +0.130 (pair AUC 0.716; p 0.002) | +0.027 (pair AUC 0.497; p 0.002) | +0.025 (pair AUC 0.493; p 0.002) |
| B2 | 89 | +0.129 (pair AUC 0.707; p 0.002) | +0.028 (pair AUC 0.561; p 0.002) | +0.018 (pair AUC 0.538; p 0.002) |
| C1 | 74 | +0.099 (pair AUC 0.673; p 0.002) | +0.008 (pair AUC 0.490; p 0.004) | +0.004 (pair AUC 0.482; p 0.046) |
| C2 | 34 | +0.049 (pair AUC 0.590; p 0.002) | -0.002 (pair AUC 0.480; p 0.547) | -0.004 (pair AUC 0.474; p 0.820) |
| D | 22 | +0.107 (pair AUC 0.684; p 0.002) | +0.022 (pair AUC 0.549; p 0.020) | +0.024 (pair AUC 0.552; p 0.012) |
| E1 | 16 | +0.008 (pair AUC 0.514; p 0.214) | -0.004 (pair AUC 0.486; p 0.605) | -0.010 (pair AUC 0.467; p 0.862) |
| E2 | 19 | +0.086 (pair AUC 0.645; p 0.002) | +0.011 (pair AUC 0.507; p 0.092) | +0.013 (pair AUC 0.512; p 0.090) |
| no type | 356 | +0.060 (pair AUC 0.595; p 0.002) | -0.000 (pair AUC 0.481; p 0.581) | -0.000 (pair AUC 0.481; p 0.627) |

## N5. Similarity between types (mean cosine between the questions of two types; diagonal = inside the type)

Sampling mean vector. Rows and columns: A, B1, B2, C1, C2, D, E1, E2, no type. Pairs of a question with itself are left out.

**original grader, before.**

|  | A | B1 | B2 | C1 | C2 | D | E1 | E2 | no type |
|---|---|---|---|---|---|---|---|---|---|
| A | +0.201 | -0.082 | -0.075 | -0.177 | -0.150 | -0.153 | -0.075 | -0.082 | +0.138 |
| B1 | -0.082 | +0.067 | +0.051 | +0.087 | +0.096 | +0.100 | +0.033 | +0.038 | -0.084 |
| B2 | -0.075 | +0.051 | +0.053 | +0.077 | +0.080 | +0.089 | +0.040 | +0.064 | -0.073 |
| C1 | -0.177 | +0.087 | +0.077 | +0.176 | +0.170 | +0.163 | +0.079 | +0.083 | -0.141 |
| C2 | -0.150 | +0.096 | +0.080 | +0.170 | +0.174 | +0.169 | +0.066 | +0.070 | -0.140 |
| D | -0.153 | +0.100 | +0.089 | +0.163 | +0.169 | +0.160 | +0.066 | +0.078 | -0.140 |
| E1 | -0.075 | +0.033 | +0.040 | +0.079 | +0.066 | +0.066 | +0.054 | +0.091 | -0.062 |
| E2 | -0.082 | +0.038 | +0.064 | +0.083 | +0.070 | +0.078 | +0.091 | +0.116 | -0.072 |
| no type | +0.138 | -0.084 | -0.073 | -0.141 | -0.140 | -0.140 | -0.062 | -0.072 | +0.115 |

**original grader, length + truncation removed.**

|  | A | B1 | B2 | C1 | C2 | D | E1 | E2 | no type |
|---|---|---|---|---|---|---|---|---|---|
| A | +0.045 | +0.015 | -0.000 | -0.022 | +0.006 | +0.003 | -0.001 | -0.011 | +0.001 |
| B1 | +0.015 | +0.012 | +0.001 | -0.016 | -0.004 | +0.001 | -0.011 | -0.012 | -0.002 |
| B2 | -0.000 | +0.001 | +0.005 | -0.002 | +0.002 | +0.006 | -0.009 | +0.005 | -0.002 |
| C1 | -0.022 | -0.016 | -0.002 | +0.013 | +0.008 | -0.000 | +0.012 | +0.015 | -0.000 |
| C2 | +0.006 | -0.004 | +0.002 | +0.008 | +0.018 | +0.012 | -0.004 | -0.005 | -0.003 |
| D | +0.003 | +0.001 | +0.006 | -0.000 | +0.012 | -0.002 | -0.009 | -0.009 | -0.001 |
| E1 | -0.001 | -0.011 | -0.009 | +0.012 | -0.004 | -0.009 | +0.023 | +0.038 | -0.002 |
| E2 | -0.011 | -0.012 | +0.005 | +0.015 | -0.005 | -0.009 | +0.038 | +0.044 | -0.003 |
| no type | +0.001 | -0.002 | -0.002 | -0.000 | -0.003 | -0.001 | -0.002 | -0.003 | -0.001 |

**original grader, length + truncation + accuracy removed.**

|  | A | B1 | B2 | C1 | C2 | D | E1 | E2 | no type |
|---|---|---|---|---|---|---|---|---|---|
| A | +0.059 | +0.010 | -0.007 | -0.015 | +0.014 | +0.011 | +0.006 | -0.007 | +0.004 |
| B1 | +0.010 | -0.002 | -0.003 | -0.001 | +0.002 | +0.002 | +0.003 | +0.001 | -0.000 |
| B2 | -0.007 | -0.003 | +0.005 | +0.003 | +0.003 | +0.004 | -0.004 | +0.010 | -0.002 |
| C1 | -0.015 | -0.001 | +0.003 | -0.003 | +0.001 | -0.000 | -0.004 | +0.000 | -0.002 |
| C2 | +0.014 | +0.002 | +0.003 | +0.001 | +0.016 | +0.014 | -0.011 | -0.012 | -0.003 |
| D | +0.011 | +0.002 | +0.004 | -0.000 | +0.014 | +0.001 | -0.010 | -0.010 | -0.000 |
| E1 | +0.006 | +0.003 | -0.004 | -0.004 | -0.011 | -0.010 | +0.008 | +0.024 | -0.004 |
| E2 | -0.007 | +0.001 | +0.010 | +0.000 | -0.012 | -0.010 | +0.024 | +0.032 | -0.005 |
| no type | +0.004 | -0.000 | -0.002 | -0.002 | -0.003 | -0.000 | -0.004 | -0.005 | -0.001 |

**alternative grader version 1, before.**

|  | A | B1 | B2 | C1 | C2 | D | E1 | E2 | no type |
|---|---|---|---|---|---|---|---|---|---|
| A | +0.179 | -0.143 | -0.147 | -0.140 | -0.120 | -0.134 | -0.043 | -0.085 | +0.101 |
| B1 | -0.143 | +0.206 | +0.126 | +0.167 | +0.122 | +0.130 | +0.039 | +0.061 | -0.108 |
| B2 | -0.147 | +0.126 | +0.184 | +0.138 | +0.144 | +0.178 | +0.042 | +0.144 | -0.108 |
| C1 | -0.140 | +0.167 | +0.138 | +0.164 | +0.137 | +0.147 | +0.047 | +0.092 | -0.108 |
| C2 | -0.120 | +0.122 | +0.144 | +0.137 | +0.123 | +0.145 | +0.048 | +0.111 | -0.095 |
| D | -0.134 | +0.130 | +0.178 | +0.147 | +0.145 | +0.178 | +0.043 | +0.135 | -0.106 |
| E1 | -0.043 | +0.039 | +0.042 | +0.047 | +0.048 | +0.043 | +0.061 | +0.076 | -0.032 |
| E2 | -0.085 | +0.061 | +0.144 | +0.092 | +0.111 | +0.135 | +0.076 | +0.148 | -0.074 |
| no type | +0.101 | -0.108 | -0.108 | -0.108 | -0.095 | -0.106 | -0.032 | -0.074 | +0.072 |

**alternative grader version 1, length + truncation removed.**

|  | A | B1 | B2 | C1 | C2 | D | E1 | E2 | no type |
|---|---|---|---|---|---|---|---|---|---|
| A | +0.049 | +0.005 | -0.013 | +0.003 | +0.004 | +0.004 | -0.002 | +0.008 | +0.002 |
| B1 | +0.005 | +0.029 | -0.016 | +0.003 | -0.008 | -0.012 | +0.007 | -0.014 | -0.000 |
| B2 | -0.013 | -0.016 | +0.020 | -0.011 | -0.001 | +0.009 | -0.018 | +0.008 | -0.002 |
| C1 | +0.003 | +0.003 | -0.011 | +0.016 | +0.009 | -0.002 | +0.008 | -0.001 | -0.003 |
| C2 | +0.004 | -0.008 | -0.001 | +0.009 | +0.001 | -0.001 | +0.002 | +0.001 | -0.002 |
| D | +0.004 | -0.012 | +0.009 | -0.002 | -0.001 | +0.007 | -0.016 | -0.003 | +0.002 |
| E1 | -0.002 | +0.007 | -0.018 | +0.008 | +0.002 | -0.016 | +0.041 | +0.024 | -0.002 |
| E2 | +0.008 | -0.014 | +0.008 | -0.001 | +0.001 | -0.003 | +0.024 | +0.022 | -0.002 |
| no type | +0.002 | -0.000 | -0.002 | -0.003 | -0.002 | +0.002 | -0.002 | -0.002 | -0.001 |

**alternative grader version 1, length + truncation + accuracy removed.**

|  | A | B1 | B2 | C1 | C2 | D | E1 | E2 | no type |
|---|---|---|---|---|---|---|---|---|---|
| A | +0.049 | +0.009 | -0.010 | -0.001 | +0.002 | +0.005 | -0.005 | +0.007 | +0.002 |
| B1 | +0.009 | +0.022 | -0.025 | +0.010 | -0.004 | -0.016 | +0.017 | -0.012 | -0.001 |
| B2 | -0.010 | -0.025 | +0.010 | -0.001 | +0.004 | +0.006 | -0.007 | +0.011 | -0.002 |
| C1 | -0.001 | +0.010 | -0.001 | +0.008 | +0.005 | +0.002 | -0.002 | -0.003 | -0.003 |
| C2 | +0.002 | -0.004 | +0.004 | +0.005 | -0.001 | +0.002 | -0.004 | +0.000 | -0.002 |
| D | +0.005 | -0.016 | +0.006 | +0.002 | +0.002 | +0.008 | -0.014 | -0.001 | +0.002 |
| E1 | -0.005 | +0.017 | -0.007 | -0.002 | -0.004 | -0.014 | +0.031 | +0.021 | -0.002 |
| E2 | +0.007 | -0.012 | +0.011 | -0.003 | +0.000 | -0.001 | +0.021 | +0.021 | -0.001 |
| no type | +0.002 | -0.001 | -0.002 | -0.003 | -0.002 | +0.002 | -0.002 | -0.001 | -0.001 |

## N6. What the numbers say, and what they do not

- **Before removal the structure is mostly one contrast, typed vs no type.** Original grader, sampling mean: C1, C2 and D are as similar to each other as to themselves (N5, before), and 'no type' questions are cut at the token limit far more often (N2).
- **After removing length and truncation**, the macro AUROC goes from 0.764 to 0.630 (sampling mean) and from 0.683 to 0.536 (greedy); **after also removing accuracy**, to 0.565 and 0.492. Cohesion falls from +0.05…+0.19 to −0.003…+0.045.
- **Sampling mean vs greedy vector.** The sampling mean vector is the mean of the same 30 answers that define the type, so it can carry the content of those answers. The greedy vector does not. Residual AUROCs are lower on the greedy vector in most cells. The two vectors were residualised on different covariate sets (the greedy vector also on its own length and truncation flag), so the two columns are not a like-for-like comparison.
- **Original grader vs alternative grader version 1.** Type membership changes with the grading (N2: B1 118 → 39, C1 45 → 74, no type 268 → 356). Macro AUROC, sampling mean: 0.764 / 0.630 / 0.565 (original) and 0.807 / 0.646 / 0.618 (version 1). Version 1 is not validated by human review; neither grading is treated as ground truth.
- **E1 (many different wrong answers, never correct) under version 1.** Sampling mean vector: 0.818 [0.75, 0.88] before, 0.767 [0.66, 0.85] after length + truncation, 0.707 [0.58, 0.82] after accuracy as well (16 questions). Greedy vector: 0.596 [0.48, 0.72], 0.493 [0.35, 0.63], 0.419 [0.29, 0.57]. The residual 0.707 is the largest residual value in this part, it rests on 16 questions, it is one of about 170 uncorrected comparisons, and it is not seen on the greedy vector. It is a candidate to test on new data, not a finding.
- **Small samples.** D, E1 and E2 have 12–22 questions (2–5 per held-out fold). Their intervals are wide; an interval that includes 0.5 is not evidence of no difference. Pooled out-of-fold AUROCs below 0.5 (for example E2 on the greedy vector, 0.365) can arise from pooling the scores of five classifiers with few positives.
- **Non-linear dependence is left in.** The regression is linear. B1 is 'all 30 answers correct', a threshold of the accuracy; what remains for B1 after removing accuracy (0.56–0.61 original grader) may be that threshold and not a separate structure.
- **Over-control.** Length, truncation and accuracy are behaviour of the model on the question and are part of how the types are defined. Removing them can remove type-related information. A structure that disappears is not shown to be an artefact.
- **Not concluded:** that the behaviour types have no geometry of their own. What can be said: in these vectors, at this layer and position, with linear removal of three covariates, the per-type probe AUROCs lie between 0.37 and 0.73 with wide intervals, and no type-specific structure is established.

# Part F. Runs, failures, exclusions, reproduction

## F1. Runs and cost (including failed launches)

| run | instance | GPU | $/h | purpose | outcome | cost ($) |
|---|---|---|---|---|---|---|
| 20261206_171417_bench | 64369125 | RTX 5090 | 0.483 | throughput benchmark | instance vanished before the job started; nothing produced | 0.05 |
| (same) | 64370329 | RTX 5090 | 0.537 | throughput benchmark, 2nd try | instance vanished before the job started; nothing produced | 0.00 |
| 20261206_174236_bench | 64372455 | RTX 5090 | 0.504 | throughput benchmark (prereg 7.7) | finished, retrieved, sha256 verified | 0.20 |
| 20261206_180337_greedy | 64374752 | RTX 5090 | 0.504 | greedy answers, all layers, 650 questions | finished, retrieved, sha256 verified | 0.25 |
| (none) | 64377431 | RTX 5090 | 0.489 | S1, 1st try | instance vanished before the job started; nothing produced | 0.01 |
| 20261206_184537_s1 | 64379339 | RTX 5090 | 0.504 | S1: 30 samples x 650 questions, features | finished, retrieved, sha256 verified | 1.21 |
| 20261206_221254_extra | 64404403 | RTX 5090 | 0.611 | amendment 2/4 follow-up: re-forward, train split 1,950, S2 200 | LOST. Re-forward and train split had finished and S2 was at 150 of 200 questions; the single retrieval at the soft deadline failed (scp connection reset, about 2 GB over a 0.7 MB/s link) and the instance was destroyed without a retry. One intact chunk remains; nothing from this run is used. | 1.60 |
| (none) | - | - | - | two launch attempts | offer no longer available (no_such_ask); no instance created | 0.00 |
| 20261207_005833_extra | 64423791 | RTX 5090 | 0.504 | amendment 5: re-forward with unified representations (greedy 650, S1 19,500), S2 in a fixed order | finished (re-forward 650 + 19,500 answers, S2 all 650 questions); files copied during the run; 83 files sha256 verified; instance destroyed | 1.24 |
| 20261207_035918_extra | 64445133 | RTX 5090 | 0.544 | amendment 6: train split 1,950 greedy (3 positions x 32 layers + unified representations), greedy test re-forward at 6 layers | finished; files copied during the run; 108 files sha256 verified; instance destroyed | 0.62 |
| 20261207_102953_tok | 64491295 | RTX 5090 | 0.544 | amendment 6 addendum item 7 (optional, exploratory): 100 fixed questions, 30 samples, max_new_tokens 512 | FAILED after 70 questions: CUDA out of memory in the re-forward of 30 x 512-token answers. The first 50 questions (one chunk) were retrieved and sha256 verified and are used; 20 finished questions that were not yet written are lost. Instance destroyed | 0.27 |
| 20261207_110439_tok | 64495096 | RTX 5090 | 0.507 | continuation: the remaining 50 of the 100 questions (re-forward in sub-batches of 6 answers) | finished; 15 files sha256 verified; instance destroyed | 0.26 |

| item | value |
|---|---|
| Vast credit at the start | $27.06 |
| Vast credit at the end | $21.32 |
| total spent (cap $5 until 2026-12-07, then $7) | $5.74 by credit difference (runs above: $5.70; the rest is storage and rounding) |
| of which produced no usable data | $1.67 (lost run $1.60, vanished instances $0.06); the failed token-limit run ($0.27) produced half of its data |

## F2. Excluded data

| what | count | why / where it matters |
|---|---|---|
| S1 answers without a valid gold-blind exact answer | see Part A section 2 | no feature vector on the gold-blind path; excluded from every probe analysis on that path, never zero-filled; amendment 5 adds representations for all answers |
| S1 answers graded undetermined by the corrected grading | see D (Y2) | excluded from analyses that use the corrected label; kept under the original label |
| refusal answers (extractor output NO ANSWER) | 87 of 19,500 S1 answers | kept as their own behaviour class, never merged with wrong answers; no vector on the gold-blind path |
| run 20261206_221254_extra | 1 intact chunk of S1 re-forward, 1 truncated train chunk | not used anywhere |
| S2 questions finished beyond the largest pre-fixed analysis set | 0 (all 650 finished) | not analysed (amendment 5) |
| train rows whose question also occurs in the test split | 3 by exact string, 4 after keeping letters and digits only | every train-to-test result is given with all rows and with the 4 rows removed (Part I) |
| token-limit run, questions 51-70 of the first attempt | 20 questions generated but not written before the crash | generated again in the continuation run; the random draws differ from an uninterrupted run |

## F3. Not done

| item | reason |
|---|---|
| Separating 'more precise token position' from 'position chosen with knowledge of the answer' in the original extraction | not attempted; the 2x2 does not separate them (I2, I3) |
| S1 re-forward at more layers for the unified representations | not done (amendment 6: no further S1 re-forward); S1 unified probes are limited to layers 14 and 30 |
| RQ2(a) as originally preregistered | dropped by amendment 1; the E2-B version on S2 is reported instead |
| Other models and datasets | out of scope; every number is Mistral-7B-Instruct-v0.2 on Math |
| Human review of any grading (G0, G1, G2) | not done. Blind review file, instructions and procedure are in g2_audit/ (Part J, HUMAN_REVIEW.md). All checks so far are automatic rules or model review |
| G2 re-analysis of the core results (probe AUROC, Y3, answer selection, type labels) | not run: G2 missed the criterion fixed in amendment 7 on the greedy review set (88.95% extraction agreement with the blind model review; 90% required). S1: 91.4% |
| Recomputation of earlier results with the strict numeric comparison (no rounding fallback) | not done; only the label counts are reported (Part K4) |
| Complete-answers-only sensitivity analysis | not done; would be a separate post-hoc exploratory analysis |
| Human review of the frozen validation sample for alternative grader version 3 (amendment 10) | material ready in g3_validation/; not done; version 3 is not validated |
| Re-run of the main experiments with alternative grader version 3 (amendment 10, experiments 1-8) | not run; gated on the validation criterion of g3_validation/PROTOCOL.md |

## F3b. Items that were held or dropped earlier and have since been done

Earlier amendments and progress notes list these as held or not done. That was their state at the time; this table is the current state.

| item | history and where the result is |
|---|---|
| E0 (train-split probe on test) and E3-A train-to-test | held under amendment 3 (no new GPU jobs), lost at retrieval under amendment 2's run, dropped under amendment 5 ($5 cap), DONE under amendment 6: Part I1, I2 |
| Original protocol of RQ1 (probe trained on the 1,950-row train split) | same history; DONE: Part I1 |
| Y3 (independent train-split probe validated on S1 and S2) | same history; DONE: Part E |
| E2-B, E3-B, E5 (held under amendment 3) | DONE under amendment 5: Parts B and G |

## F4. Reproduction

Every number above is read from a JSON file written by the command in the same row. Raw generations (`*.jsonl`) and features (`*.npz`) are under `results/<run>/out/` with `sha256.txt`.

| part | command | output |
|---|---|---|
| A | python analyze.py greedy <greedy>; python analyze.py full <greedy> <s1> | results_greedy.json, results_full.json |
| B | python analyze_ext.py <greedy> <s1> --extra <extra> | results_ext.json |
| B (E2-B), G1 | python analyze_s2.py <greedy> <s1> <extra> | results_s2.json |
| C | python analyze_x.py <greedy> <s1> | results_x.json |
| D | python analyze_y.py <greedy> <s1> | results_y.json |
| G2-G4 | python analyze_u.py <greedy> <s1> <extra> | results_u.json |
| figures (exploratory) | python make_viz.py <greedy> <s1> <extra> | figures/fig_viz_*.png |
| BPR, RSA | python analyze_bpr.py ...; python analyze_rsa.py ...; python analyze_bpr_geo.py ...; python make_bpr.py <s1> | BPR_EXPLORATORY.md |
| E, I1-I4 | python analyze_t.py <greedy> <s1> <extra> <train run> | results_t.json, scores_t_<variant>.npz |
| I5 | python make_label_audit.py <greedy> <s1> | label_audit/*.csv, label_audit_summary.json |
| I6 | python make_viz2.py <greedy> <s1> <extra> | figures/fig_viz2_*.png, viz2_manifest.json, viz2_q36_q7_answers.csv |
| I7 | python analyze_tok.py <greedy> <s1> <extra> <train run> <tok run 1> <tok run 2> | results_tok.json |
| J2, J4, J5, J6 | python analyze_g2.py audit <greedy> <s1> <extra> <train run> <tok run 1> <tok run 2> | g2_audit/results_g2.json, review_blind.csv, review_key.csv, q7_q36_all_answers.md, s1_orig1_g1wrong_lastnumber_gold_all.csv, greedy_all_three_gradings.csv, g2_labels.npz |
| J3, J4 | python analyze_g2.py review model g2_audit/model_review/part_0_out.csv part_1_out.csv part_2_out.csv | g2_audit/results_review_model.json, review_scored_model.csv, human_priority_from_model_review.csv |
| K1-K5 | python audit_numcmp.py <greedy> <s1> <extra> <train run> <tok run 1> <tok run 2> | g2_audit/numcmp_audit.json, NUMCMP_AUDIT.md, numcmp_rounding_fallback_cases.csv |
| rules to fix before human review | python make_rule_decisions.py <extra> | g2_audit/RULE_DECISIONS.md |
| L1-L3 | python analyze_strict.py <greedy> <s1> <extra> <train run> <tok run 1> <tok run 2> | g2_audit/strict_sensitivity.json, strict_questions.csv |
| N1-N6 | python analyze_viz3.py <greedy> <s1> <extra>; python render_viz3.py | figures/viz3_manifest.json, fig_viz3_*.png |
| this file | python make_findings.py <greedy> <s1> <extra> <train run> <tok run 2> | FINDINGS.md |

