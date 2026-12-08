# G2 소스 전문과 수치 비교 함수 (개정 8)

이 문서는 저장소의 파일을 그대로 옮긴 것이다. 고정본은 바꾸지 않았다.

## `grade_g2.py` 커밋 이력

```
8c45828 2026-12-07 grade_g2: remove a stray control character that disabled the cut-answer conclusion rule
be9dcd1 2026-12-07 Amendment 7: grading sensitivity G0/G1/G2; G2 rules frozen before use on review sets
```

## `numparse.py` 커밋 이력

```
afb1307 2026-12-06 Amendment 2 implementation: follow-up GPU job and E0-E6 analysis code
```

## G2가 G1과 같은 함수를 쓰는가

- `grade_g2.py`의 import: `from numparse import numbers, same_number`
- `grade_g2.same_number is numparse.same_number`: True
- `grade_g2.numbers is numparse.numbers`: True
- `analyze_ext.same_number is numparse.same_number` (G1): True
- G2는 `numparse.parse_answer`와 `last_number`를 쓰지 않는다(추출 문자열과 last-number fallback이 없다). 숫자 인식(`numbers`)과 수치 비교(`same_number`)는 G1과 같은 객체다.
- 따라서 G2는 첫 줄 제한은 없지만 반올림 fallback과 숫자 인식의 한계(지수 표기, 대분수, 숫자 단어, 시각 등)를 그대로 물려받는다. 실제 반환값은 `NUMCMP_AUDIT.md`.

## `grade_g2.py` 전문

```python
"""ORGAD-AUDIT, amendment 7: G2, a third grading rule. POST-HOC, EXPLORATORY grading-sensitivity analysis.

G2 reads the WHOLE answer, picks the final answer the text itself states, and only then compares it with the gold number.
The extraction uses neither the gold answer nor a model. It is a fixed list of text rules, written while looking only at
S2 and train-split answers (no gold shown); the review sets (121 greedy disagreements, 240 S1 answers) were not used to write it.

    final_answer(text, question, cut) -> dict(value, rule, confidence, sentence)

value is None when the text gives no final answer that the rules can identify:
    rule "cut_no_conclusion"  the answer stopped at the token limit before stating a conclusion
    rule "no_number"          the answer contains no number
G2 is NOT "the last number": it locates the concluding statement and takes the number that statement asserts.
"""
import re

from numparse import numbers, same_number

MARKER = re.compile(r"(?i)\b(?:final answer|answer)\b\s*(?:is|are|would be|will be|was|:|=)|\bthe answer\b[^.\n]{0,40}?\b(?:is|are)\b")
CUE = re.compile(r"(?i)\b(?:therefore|thus|hence|consequently|as a result|in total|in all|altogether|overall|which means|this means|"
                 r"that means|meaning|resulting in|leaving|leaves|so)\b")
EXPLAIN = re.compile(r"(?i)^\s*(?:here'?s|here is|here are|explanation|reasoning|calculation|this is because|that is because|because|since|"
                     r"to find|to calculate|we can|let'?s|step[- ]by[- ]step|the calculation|the reasoning|\()")
LIST_MARK = re.compile(r"(?m)^\s*(?:\d{1,2}[.)]|step\s*\d+\s*[:.)]|[-*•])\s+", re.I)
NOT_ANSWER = re.compile(r"(?i)^\s*(?:to |first|let|if |since |given |we |in order|with |after |when |assuming|step|by |subtracting|adding|"
                        r"multiplying|dividing|using|based on|from )")
STRONG_START = re.compile(r"(?i)^\s*(?:therefore|thus|hence|so|in total|altogether|consequently|as a result|overall|in conclusion|in all)\b")
SENT_SPLIT = re.compile(r"\n+|(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[$A-Z0-9])")


def clean(text):
    t = text.replace("</s>", "")
    t = re.sub(r"<<[^<>\n]*>>", "", t)                 # calculator annotations: "<<12+24=36>>36" -> "36"
    t = re.sub(r"</?[a-zA-Z][^<>\n]{0,20}>", "", t)    # html tags such as <b>
    t = t.replace("**", "").replace("`", "").replace("\\*", "*").replace("\\$", "$")
    t = LIST_MARK.sub("", t)
    return t


def sentences(t):
    out = []
    for s in SENT_SPLIT.split(t):
        if not s or not s.strip():
            continue
        s = s.strip()
        if out and s.startswith("(") and not strip_parens(s).strip(" ."):
            out[-1] += " " + s                          # a statement that is only a bracket explains the previous one
        else:
            out.append(s)
    return out


def strip_parens(s):
    prev = None
    while prev != s:
        prev, s = s, re.sub(r"\([^()]*\)", " ", s)
    return re.sub(r"\([^()]*$", " ", s)                 # an unclosed bracket (cut answers)


def qvals(question):
    return {round(v, 6) for _, _, v in numbers(question)}


def complete_number(sent, end):
    """False when the number is the very end of the text piece and could still be growing (cut answers)."""
    return bool(re.search(r"[A-Za-z%.)]", sent[end:end + 12]))


def distinct(nums):
    vals = []
    for n in nums:
        if all(abs(n[2] - v) > 1e-6 for v in vals):
            vals.append(n[2])
    return vals


def pick_in_sentence(sent, question):
    """The number a statement asserts: (value, how, confidence, has_anchor, introduces_new_number) or None."""
    main = strip_parens(sent)
    nums = numbers(main)
    q = qvals(question)
    if not nums:                                         # the statement is inside the bracket
        main = sent
        nums = numbers(sent)
    if not nums:
        return None
    new = [v for v in distinct(nums) if round(v, 6) not in q]
    if "=" not in main and not CUE.search(main) and not MARKER.search(main) and len(distinct(nums)) > 1:
        inner = " ".join(re.findall(r"\(([^()]*)\)", sent))
        cues = list(CUE.finditer(inner))
        if cues:                                         # "(... = 8.5, so he could buy 8 games)": the conclusion is in the bracket
            after = [n for n in numbers(inner) if n[0] >= cues[-1].end()]
            if after:
                return after[0][2], "after the conclusion word inside the bracket", "medium", True, True
    anchors = [m.end() for m in CUE.finditer(main)] + [m.end() for m in MARKER.finditer(main)] + [i + 1 for i, c in enumerate(main) if c == "="]
    anchors = [a for a in anchors if any(n[0] >= a for n in nums)]
    if anchors:
        after = [n for n in nums if n[0] >= max(anchors)]
        return after[0][2], "after the last '=' or conclusion word", "high", True, bool(new)
    vals = distinct(nums)
    if len(vals) == 1:
        return vals[0], "only number in the statement", "high", False, bool(new)
    if len(new) == 1:
        return new[0], "only number in the statement that is not given in the question", "medium", False, True
    pool = new or vals
    if NOT_ANSWER.search(main):
        return pool[-1], "several numbers, statement opens with a condition: last one taken", "low", False, bool(new)
    return pool[0], "several numbers in the statement: first one taken", "low", False, bool(new)


def final_answer(text, question, cut):
    raw = text.replace("</s>", "")
    S = sentences(clean(text))
    num_idx = [i for i, s in enumerate(S) if numbers(s)]
    if not num_idx:
        return dict(value=None, rule="cut_no_conclusion" if cut else "no_number", confidence="none", sentence="")

    def out(i, p, rule, conf=None):
        return dict(value=p[0], rule=f"{rule}: {p[1]}", confidence=conf or p[2], sentence=S[i])

    # 1. an explicit answer marker anywhere ("Answer: 68 lives", "the answer is still 12 minutes"): the last one
    for i in reversed(num_idx):
        ms = list(MARKER.finditer(S[i]))
        if ms:
            tail = strip_parens(S[i][ms[-1].end():])
            ns = [n for n in numbers(tail) if not cut or i < len(S) - 1 or complete_number(tail, n[1])]
            eq = tail.rfind("=")
            after = [n for n in ns if n[0] > eq]
            if after:
                return dict(value=after[0][2], rule="answer marker", confidence="high", sentence=S[i])
    first = num_idx[0]
    answer_first = (first == 0 and len(S) > 1 and EXPLAIN.search(S[1]) is not None and "=" not in strip_parens(S[0])
                    and not NOT_ANSWER.search(S[0]) and len(distinct(numbers(strip_parens(S[0])))) == 1)
    if cut:
        # 2. the answer stopped at the token limit: accept only the statement being written if it opens as a conclusion
        tail_i = len(S) - 1
        main = strip_parens(S[tail_i])
        if tail_i in num_idx and STRONG_START.search(main) and not raw.endswith("\n"):
            a = max(STRONG_START.search(main).end(), main.rfind("=") + 1)
            after = [n for n in numbers(main) if n[0] >= a and complete_number(main, n[1])]
            if after:
                return dict(value=after[0][2], rule="cut answer, conclusion statement present: after the last '=' or conclusion word",
                            confidence="medium", sentence=S[tail_i])
        if answer_first:
            return out(0, pick_in_sentence(S[0], question), "answer stated first, then explanation (answer cut later)", "medium")
        return dict(value=None, rule="cut_no_conclusion", confidence="none", sentence=S[-1])
    # 3. complete answer: going back from the end, the first statement that concludes, computes, or states a number not given in the question
    for i in reversed(num_idx):
        p = pick_in_sentence(S[i], question)
        if p[3] or p[4] or i == first:
            if i == num_idx[-1]:
                return out(i, p, "last statement with a number")
            return out(i, p, "an earlier statement (later ones only repeat numbers given in the question)", "low" if p[2] == "low" else "medium")


def grade(text, question, gold, cut):
    """G2: (label 1/0/None, extraction dict)."""
    r = final_answer(text, question, bool(cut))
    return same_number(r["value"], gold), r
```

## `numparse.py` 전문 (G1·G2 공용)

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
