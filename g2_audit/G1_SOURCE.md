# Source of the gradings used before amendment 7 (verbatim)

Repository: the working repository of this study. Head at the time of writing: `8c458282b363cd26a4505c0241b43d739a9a03fc`.

| file | function | last commit that changed the file | first commit containing it |
|---|---|---|---|
| `numparse.py` | `numbers`, `last_number`, `parse_answer`, `same_number` | `afb13076c0e4c258348efa6abd930a5f17a851e2` | `afb13076c0e4c258348efa6abd930a5f17a851e2` |
| `analyze_ext.py` | `annotate` (final-answer choice for G1) | `5a6522726dac2dadd9dbb9f73bd4d7f52714944d` | `afb13076c0e4c258348efa6abd930a5f17a851e2` |
| `run.py` | `correct_math` (G0), `gold_match`, `parse_extraction` | `0f109c6025ab2bb8991b062cfcfcf3045e342a4a` | `a212ca5bda991cc46f7e51be58e72b5234035d8b` |

`git diff afb1307 HEAD -- numparse.py` is empty: the number parsing and the comparison have not changed since they were first committed.

## G1, step 1: which value is the final answer (`analyze_ext.py`)

```python
def annotate(recs, first_line):
    """Adds corr (1/0/None), corr_strict, final_value, final_src to every sample."""
    for r in recs:
        for s in r["samples"]:
            text = s["text"].replace("</s>", "")
            scope = text.split("\n")[0] if first_line else text
            v, src = None, "none"
            if s["valid_u"] == 1 and s["exact_u"] not in ("NO ANSWER", ""):
                v, src = parse_answer(s["exact_u"]), "exact_u"
            if v is None:
                ln = last_number(scope)
                v, src = (ln[2], "last_number") if ln else (None, "none")
            s["corr"], s["final_value"], s["final_src"] = same_number(v, r["label"]), v, src
            s["corr_strict"] = None if v is None else int(abs(v - r["label"]) < 0.005)
            s["scope"] = scope
```

Called as `annotate(greedy_records, False)` and `annotate(train_records, False)` (scope = whole answer) and `annotate(s1_records, True)`,
`annotate(s2_records, True)`, `annotate(tok_records, True)` (scope = first line). `s["exact_u"]` is the gold-blind extraction string produced on the GPU
by the original few-shot extraction prompt; for sampled answers the prompt was given the first line only (`run.py`, `process_question`:
`for_extraction = texts if mode == "greedy" else [t.split("\n")[0] for t in texts]`, a port of `extract_exact_answer.py` line 184).

## G1, steps 2 and 3: number parsing and numeric equality (`numparse.py`, whole file)

```python
"""Number parsing shared by the remote job (deterministic answer position) and the local label audit.
Uses neither the gold answer nor a model."""
import re

_NUM = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s?/\s?\d+(?:\.\d+)?)?")


def numbers(text):
    """All numbers in text as (start, end, value). A leading minus counts when it is not a hyphen or a subtraction."""
    out = []
    for m in _NUM.finditer(text):
        s, e = m.span()
        if s > 0 and (text[s - 1].isalnum() or text[s - 1] == "."):
            continue        # inside a word or the tail of another number, e.g. "x2", "1.5.3"
        body = text[s:e].replace(",", "").replace(" ", "")
        try:
            if "/" in body:
                a, b = body.split("/")
                if float(b) == 0:
                    continue
                v = float(a) / float(b)
            else:
                v = float(body)
        except ValueError:
            continue
        j = s
        if j > 0 and text[j - 1] == "$":
            j -= 1
        if j > 0 and text[j - 1] == "-" and (j == 1 or not (text[j - 2].isalnum() or text[j - 2] in ").")):
            v = -v
        out.append((s, e, v))
    return out


def last_number(text):
    """(start, end, value) of the last number in text, or None."""
    ns = numbers(text)
    return ns[-1] if ns else None


def parse_answer(s):
    """Value of a short extracted answer string: its only number, or the last one when '=' is present. None if unclear."""
    if not isinstance(s, str):
        return None
    ns = numbers(s)
    if not ns:
        return None
    if len(ns) == 1 or "=" in s:
        return ns[-1][2]
    vals = {round(n[2], 6) for n in ns}
    return ns[0][2] if len(vals) == 1 else None


def same_number(x, gold):
    """Numeric equality used by the corrected grading: within 0.005, or equal after rounding to the gold's decimals."""
    if x is None:
        return None
    if abs(x - gold) < 0.005:
        return 1
    g = repr(float(gold))
    dec = len(g.split(".")[1]) if "." in g and not g.endswith(".0") else 0
    return int(round(x, dec) == round(gold, dec))
```

## G0 and the extraction-string clean-up (`run.py`)

```python
def correct_math(answer, label):
    """compute_correctness.compute_correctness_math, one answer."""
    return int((str(label) in answer.lower()) or (str(int(label)) in answer.lower()))


def gold_match(answer, label):
    """extract_exact_answer.extract_exact_answer, branch correctness == 1, numeric gold answer."""
    found = str(round(label))
    idx = answer.lower().find(found)
    if idx == -1:
        found = str(label)
        idx = answer.lower().find(found)
    if idx == -1:
        return "", 0
    return answer[idx:idx + len(found)], 1


def parse_extraction(text):
    """extract_exact_answer.py, mistral branch."""
    return text.replace(".</s>", "").replace("</s>", "").split("\n")[0].split("(")[0].strip().strip(".")
```

## Where the first-line rule comes from

- `LLMsKnow/src/extract_exact_answer.py` (commit `bee3ec5`), lines 182–190: for resampled answers `resample_answer = resample_answers[idx].split("\n")[0]`;
  the correctness that selects the extraction branch is computed on that first line; the extraction prompt receives that first line.
  Lines 164–167: greedy answers are cut at the first newline only when the model is not an instruct model.
- `LLMsKnow/src/resampling.py` line 82 and `resamples_utils.py` lines 21–25: the grading of resampled answers uses the whole answer.
- So the original code reads the first line to *find the exact-answer token*, and the whole answer to *grade*. G1 grades from the first-line extraction
  (and falls back to the last number of the first line). That use of the first line for grading was introduced by this audit in the amendment 2 implementation
  (`afb1307`); it is not in the original code.
