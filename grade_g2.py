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
