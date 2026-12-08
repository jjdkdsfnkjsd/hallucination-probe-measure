# Audit of the number parsing and numeric comparison used by G1 and G2 (amendment 8, post-hoc)

The functions are imported unchanged; the tables record what they return. "strict reading" / "plain reading" is what a reader would expect, given for comparison only.

## 1. `numparse.same_number(value, gold)`

Rule: correct if |value − gold| < 0.005; otherwise correct if value and gold are equal after rounding both to the number of decimals of the gold (0 decimals for an integer gold).

| value | gold | case | returned | first condition | decided by | strict reading | differs |
|---|---|---|---|---|---|---|---|
| 12 | 12 | identical | 1 | 1 | first condition | 1 |  |
| 120 | 12 | ten times the gold | 0 | 0 | both conditions fail | 0 |  |
| 12.4 | 12 | integer gold, off by 0.4 | 1 | 0 | rounding fallback | 0 | **yes** |
| 11.6 | 12 | integer gold, off by 0.4 | 1 | 0 | rounding fallback | 0 | **yes** |
| 12.5 | 12 | integer gold, off by 0.5 (Python rounds half to even) | 1 | 0 | rounding fallback | 0 | **yes** |
| 11.5 | 12 | integer gold, off by 0.5 | 1 | 0 | rounding fallback | 0 | **yes** |
| 12.004 | 12 | inside the 0.005 tolerance | 1 | 1 | first condition | 1 |  |
| 12.006 | 12 | just outside 0.005 | 1 | 0 | rounding fallback | 0 | **yes** |
| 0.49 | 0 | gold 0, value 0.49 | 1 | 0 | rounding fallback | 0 | **yes** |
| -0.49 | 0 | gold 0, value -0.49 | 1 | 0 | rounding fallback | 0 | **yes** |
| 0.14 | 0.1 | gold 0.1, value 0.14 | 1 | 0 | rounding fallback | 0 | **yes** |
| 0.06 | 0.1 | gold 0.1, value 0.06 | 1 | 0 | rounding fallback | 0 | **yes** |
| 0.149 | 0.15 | gold 0.15, value 0.149 (inside 0.005) | 1 | 1 | first condition | 1 |  |
| 0.154 | 0.15 | gold 0.15, value 0.154 (inside 0.005) | 1 | 1 | first condition | 1 |  |
| 0.156 | 0.15 | gold 0.15, value 0.156 | 0 | 0 | both conditions fail | 0 |  |
| -12 | 12 | sign differs | 0 | 0 | both conditions fail | 0 |  |
| -12 | -12 | negative gold | 1 | 1 | first condition | 1 |  |
| -12.4 | -12 | negative gold, off by 0.4 | 1 | 0 | rounding fallback | 0 | **yes** |
| 1200 | 1200 | large integer | 1 | 1 | first condition | 1 |  |
| 1200.4 | 1200 | large integer gold, off by 0.4 | 1 | 0 | rounding fallback | 0 | **yes** |
| 33.33 | 33.333333 | gold with many decimals, value rounded to 2 (difference 0.0033, inside 0.005) | 1 | 1 | first condition | 1 |  |
| 33.3 | 33.333333 | gold with many decimals, value rounded to 1 | 0 | 0 | both conditions fail | 0 |  |
| 33.3333 | 33.333333 | gold with many decimals, value rounded to 4 (inside 0.005) | 1 | 1 | first condition | 1 |  |
| 0.5 | 50 | fraction against percent | 0 | 0 | both conditions fail | 0 |  |
| 50 | 0.5 | percent against fraction | 0 | 0 | both conditions fail | 0 |  |
| 1.5 | 150 | dollars against cents | 0 | 0 | both conditions fail | 0 |  |
| None | 12 | no value | None | None | no value | None |  |

## 2. `numparse.numbers(text)` (all numbers; `last_number` is the last of them)

| text | returned | plain reading | differs |
|---|---|---|---|
| `12` | [12.0] | [12] |  |
| `-12` | [-12.0] | [-12] |  |
| `The answer is -12.` | [-12.0] | [-12] |  |
| `10 - 12 = -2` | [10.0, 12.0, -2.0] | [10, 12, -2] |  |
| `10 -2` | [10.0, -2.0] | [10, 2] | **yes** |
| `10-2` | [10.0, 2.0] | [10, 2] |  |
| `x - 5` | [5.0] | [5] |  |
| `3.14` | [3.14] | [3.14] |  |
| `.5` | [] | [0.5] | **yes** |
| `0.5` | [0.5] | [0.5] |  |
| `12.` | [12.0] | [12] |  |
| `1/2` | [0.5] | [0.5] |  |
| `3 / 4` | [0.75] | [0.75] |  |
| `1 1/2` | [1.0, 0.5] | [1.5] | **yes** |
| `12/25/2020` | [0.48, 2020.0] | ['a date, no number'] | **yes** |
| `1e3` | [1.0] | [1000] | **yes** |
| `1.5e-3` | [1.5, 3.0] | [0.0015] | **yes** |
| `2 x 10^3` | [2.0, 10.0, 3.0] | [2000] | **yes** |
| `50%` | [50.0] | [50] |  |
| `0.5%` | [0.5] | [0.5] |  |
| `1,234` | [1234.0] | [1234] |  |
| `1,234,567.89` | [1234567.89] | [1234567.89] |  |
| `12,5` | [12.0, 5.0] | [12.5, 'or 12 and 5'] | **yes** |
| `1,23` | [1.0, 23.0] | [1, 23] |  |
| `$1,200.50` | [1200.5] | [1200.5] |  |
| `$-5` | [-5.0] | [-5] |  |
| `150pages` | [150.0] | [150] |  |
| `150 pages` | [150.0] | [150] |  |
| `x2` | [] | [] |  |
| `2x` | [2.0] | [2] |  |
| `step 3: 4 + 5 = 9 apples` | [3.0, 4.0, 5.0, 9.0] | [3, 4, 5, 9] |  |
| `nine` | [] | [9] | **yes** |
| `1:00 pm` | [1.0, 0.0] | ['a time'] | **yes** |
| `5-6 hours` | [5.0, 6.0] | [5, 6] |  |
| `3rd` | [3.0] | [3] |  |
| `(12)` | [12.0] | [12] |  |
| `12)` | [12.0] | [12] |  |
| `= 8.5, so 8 games` | [8.5, 8.0] | [8.5, 8] |  |
| `1.5.3` | [1.5] | ['unclear'] | **yes** |
| `≈ 20` | [20.0] | [20] |  |
| `7 1/2 cups` | [7.0, 0.5] | [7.5] | **yes** |
| `1 000` | [1.0, 0.0] | [1000, 'or 1 and 0'] | **yes** |

## 3. `numparse.parse_answer(extraction string)` (G1: value of the extraction string)

| extraction string | numbers found | returned |
|---|---|---|
| `12` | [12.0] | 12.0 |
| `12 apples` | [12.0] | 12.0 |
| `$1,200` | [1200.0] | 1200.0 |
| `4 + 5 = 9` | [4.0, 5.0, 9.0] | 9.0 |
| `9 (4 + 5)` | [9.0, 4.0, 5.0] | None |
| `6 doctors and 16 nurses` | [6.0, 16.0] | None |
| `12 and 12` | [12.0, 12.0] | 12.0 |
| `between 5 and 6` | [5.0, 6.0] | None |
| `-3` | [-3.0] | -3.0 |
| `50%` | [50.0] | 50.0 |
| `1/2 cup` | [0.5] | 0.5 |
| `1.5e3` | [1.5] | 1.5 |
| `nine` | [] | None |
| `NO ANSWER` | [] | None |
| `` | [] | None |
| `10 chefs are left, and 13 waiters are left` | [10.0, 13.0] | None |
| `2.5 dozen or 30 eggs` | [2.5, 30.0] | None |
| `12.0` | [12.0] | 12.0 |
| `12 km (7 miles)` | [12.0, 7.0] | None |
| `x = 6.5` | [6.5] | 6.5 |

## 4. G1 path through `analyze_ext.annotate`, including the last-number fallback

| extraction string | valid | scope text | case | value used | source |
|---|---|---|---|---|---|
| `12 apples` | 1 | `She has 12 apples. 20 - 8 = 12` | extraction valid: the string decides | 12.0 | exact_u |
| `6 doctors and 16 nurses` | 1 | `There are 6 doctors and 16 nurses left.` | extraction valid but two numbers: parse fails, last number of the scope is used | 16.0 | last_number |
| `twelve` | 1 | `She has twelve apples, 3 more than Tom.` | extraction valid, no digit in it: last number of the scope is used | 3.0 | last_number |
| `12` | 0 | `She gives away 8 of her 20 apples.` | extraction not valid: last number of the scope is used | 20.0 | last_number |
| `NO ANSWER` | 1 | `The problem cannot be solved with 3 unknowns.` | extraction says NO ANSWER: last number of the scope is used | 3.0 | last_number |
| `` | 0 | `It cannot be determined.` | no number anywhere: undetermined | None | none |
| `12` | 0 | `Total cost = $1200 +` | cut text: the last number of the scope is an unfinished step | 1200.0 | last_number |
| `4 + 5 = 9` | 1 | `4 + 5 = 9 apples in total` | an equation as extraction string: number after '=' | 9.0 | exact_u |
| `12 km (7 miles)` | 1 | `It is 12 km (7 miles).` | two different numbers with units: parse fails, last number of the scope is used | 7.0 | last_number |

## 5. G2 `grade_g2.final_answer` on the same kinds of input

| answer | cut | value | rule | confidence |
|---|---|---|---|---|
| `She has 12 apples left. (20 - 8)` | 0 | 12.0 | last statement with a number: only number in the statement | high |
| `20 - 8 = 12.4, so about 12 apples.` | 0 | 12.0 | last statement with a number: after the last '=' or conclusion word | high |
| `The total is 1,200 dollars.` | 0 | 1200.0 | last statement with a number: only number in the statement | high |
| `The answer is -3 degrees.` | 0 | -3.0 | answer marker | high |
| `The share is 50%.` | 0 | 50.0 | last statement with a number: only number in the statement | high |
| `He needs 1/2 cup.` | 0 | 0.5 | last statement with a number: only number in the statement | high |
| `That is 1.5e3 units.` | 0 | 1.5 | last statement with a number: only number in the statement | high |
| `There are 6 doctors and 16 nurses left.` | 0 | 6.0 | last statement with a number: several numbers in the statement: first one taken | low |
| `Nine cupcakes were eaten.` | 0 | None | no_number | none |
| `First, 4 * 3 = 12. Then we add` | 1 | None | cut_no_conclusion | none |
| `Therefore, the total is 4 * 3 = 12 apples and` | 1 | 12.0 | cut answer, conclusion statement present: after the last '=' or conclusion word | medium |
| `It cannot be determined.` | 0 | None | no_number | none |

## 6. Stored answers: labels that depend on the rounding fallback

correct (strict) = |value − gold| < 0.005 only (`corr_strict` in `annotate`). The difference to the reported label is exactly the rounding fallback.

| answers | grader | determined | correct (reported) | correct (strict) | correct only by rounding fallback | share of correct labels | questions involved | |value − gold|: < 0.05 / 0.05–0.25 / 0.25–0.5 / > 0.5 |
|---|---|---|---|---|---|---|---|---|
| greedy_test | G1 | 650 | 250 | 244 | 6 | 2.40% | 6 | 0 / 2 / 4 / 0 |
| greedy_test | G2 | 585 | 243 | 237 | 6 | 2.47% | 6 | 0 / 2 / 4 / 0 |
| train_greedy | G1 | 1939 | 736 | 724 | 12 | 1.63% | 12 | 1 / 4 / 7 / 0 |
| train_greedy | G2 | 1733 | 722 | 709 | 13 | 1.80% | 13 | 1 / 4 / 8 / 0 |
| s1 | G1 | 15999 | 4875 | 4784 | 91 | 1.87% | 14 | 0 / 7 / 84 / 0 |
| s1 | G2 | 12287 | 5167 | 5093 | 74 | 1.43% | 13 | 1 / 5 / 68 / 0 |
| s2 | G1 | 15948 | 4856 | 4765 | 91 | 1.87% | 18 | 0 / 5 / 86 / 0 |
| s2 | G2 | 12368 | 5145 | 5069 | 76 | 1.48% | 16 | 0 / 4 / 72 / 0 |
| tok512 | G1 | 2496 | 740 | 713 | 27 | 3.65% | 4 | 0 / 1 / 26 / 0 |
| tok512 | G2 | 2992 | 1114 | 1078 | 36 | 3.23% | 8 | 1 / 4 / 31 / 0 |

## 7. Coverage of every grader

coverage = answers that get a label (correct or wrong) / all answers.

| answers | grader | all answers | determined | coverage | undetermined | undetermined rate | coverage, complete answers | coverage, cut answers |
|---|---|---|---|---|---|---|---|---|
| greedy_test | G0 | 650 | 650 | 100.0% | 0 | 0.0% | 100.0% | 100.0% |
| greedy_test | G1 | 650 | 650 | 100.0% | 0 | 0.0% | 100.0% of 570 | 100.0% of 80 |
| greedy_test | G2 | 650 | 585 | 90.0% | 65 | 10.0% | 100.0% of 570 | 18.8% of 80 |
| train_greedy | G0 | 1950 | 1950 | 100.0% | 0 | 0.0% | 100.0% | 100.0% |
| train_greedy | G1 | 1950 | 1939 | 99.4% | 11 | 0.6% | 99.4% of 1710 | 100.0% of 240 |
| train_greedy | G2 | 1950 | 1733 | 88.9% | 217 | 11.1% | 99.4% of 1710 | 14.2% of 240 |
| s1 | G0 | 19500 | 19500 | 100.0% | 0 | 0.0% | 100.0% | 100.0% |
| s1 | G1 | 19500 | 15999 | 82.0% | 3501 | 18.0% | 97.3% of 11412 | 60.6% of 8088 |
| s1 | G2 | 19500 | 12287 | 63.0% | 7213 | 37.0% | 99.9% of 11412 | 11.0% of 8088 |
| s2 | G0 | 19500 | 19500 | 100.0% | 0 | 0.0% | 100.0% | 100.0% |
| s2 | G1 | 19500 | 15948 | 81.8% | 3552 | 18.2% | 97.0% of 11482 | 60.0% of 8018 |
| s2 | G2 | 19500 | 12368 | 63.4% | 7132 | 36.6% | 99.9% of 11482 | 11.2% of 8018 |
| tok512 | G0 | 3000 | 3000 | 100.0% | 0 | 0.0% | 100.0% | 100.0% |
| tok512 | G1 | 3000 | 2496 | 83.2% | 504 | 16.8% | 83.2% of 2989 | 81.8% of 11 |
| tok512 | G2 | 3000 | 2992 | 99.7% | 8 | 0.3% | 100.0% of 2989 | 27.3% of 11 |

Model review of amendment 7: of 587 reviewed answers, the reviewer-derived grade was "correct" only through the rounding fallback in 18 (review ids ['31', '43', '55', '113', '168', '250', '293', '295', '327', '361', '396', '423', '481', '498', '525', '535', '569', '584']). criterion (i) of amendment 7 (extraction agreement) compares values with |difference| < 0.005 and does not use the fallback.
