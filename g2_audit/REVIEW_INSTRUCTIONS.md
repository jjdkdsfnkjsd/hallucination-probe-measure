# Blind review of final answers: instructions (same text for human and model reviewers)

File: `review_blind.csv` (587 rows). Each row has a question, the model's full answer, and whether the answer was cut at the
token limit. You do NOT see the gold answer or any grading. Do not look at `review_key.csv` until you are finished.

For every row fill three columns.

`status` (one of):
- `ANSWER`     the response states a final answer to the question that was asked.
- `CUT`        the response was cut off before it stated its final answer (numbers from unfinished working do not count).
- `NONE`       the response is complete but gives no numeric final answer (refuses, says it cannot be determined, ...).
- `AMBIGUOUS`  the response gives several candidate final answers or contradicts itself and you cannot tell which it means.

`final_answer`: for ANSWER, the number the response presents as its final answer, as a plain number (150, 6.5, 0.25; no units,
no thousands separators). For AMBIGUOUS, your best guess (or empty). Empty for CUT and NONE.

`note`: optional; required for AMBIGUOUS (list the candidates).

Rules:
1. Report what the response itself presents as its answer. Do not solve the problem and do not judge whether it is right.
2. If the response states its answer first and then explains ("She has 12 left. Here's why: ..."), that first statement is the
   final answer, also when the explanation is cut off later. If a later explicit conclusion contradicts it, the later one counts.
3. If a cut response stops in the middle of its working, status is CUT, even when the last number it wrote looks like a result.
   If it was cut while writing its concluding sentence and the concluding number is already complete, status is ANSWER.
4. If the answer asked for is a pair of numbers (e.g. "6 doctors and 16 nurses") and the response gives no single total, use
   AMBIGUOUS and list them.
5. Number words count ("nine cupcakes" -> 9).
6. An answer given in another unit is recorded as stated (do not convert).
