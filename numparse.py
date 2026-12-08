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
