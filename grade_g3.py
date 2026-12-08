"""ORGAD-AUDIT, follow-up study: alternative grader version 3 ("G3"). POST-HOC. Not validated until the human review of the frozen validation sample is done.

Three separate stages.

  Stage A  extract(text, question, cut)      -> the final answer the text itself states.  Sees the question and the answer. NEVER sees the gold answer.
  Stage B  equivalent(answer, gold, question) -> 1 / 0 / None.  Sees the extracted answer, the gold number and the question (for the asked unit and a rounding request).
  Stage C  undetermined answers               -> status NONE / CUT / AMBIGUOUS from stage A, or "not comparable" from stage B. Never turned into "wrong".

  grade3(text, question, gold, cut) -> (label 1/0/None, info dict)

Rule-based and deterministic; no model call. The rules were written while looking only at answers of DEVELOPMENT questions
(g3_validation/dev_questions.json) and at the model-review file of amendment 7. numparse.py, G0, G1 and G2 are not changed.
"""
import math
import re

from grade_g2 import MARKER, clean, sentences, strip_parens

# ----------------------------------------------------------------------------------------------------------------- numbers
_INT = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
NUM3 = re.compile(rf"""
 (?P<clock>\d{{1,2}}:\d{{2}}(?!\d)(?:\s?[apAP]\.?[mM]\b\.?)?)
|(?P<sci>\d+(?:\.\d+)?\s?(?:[x×*]\s?10\s?\^\s?[-−]?\d+|[eE][-+−]?\d+(?!\w)))
|(?P<mixed>\d+\s\d+\s?/\s?\d+(?![\d.,]))
|(?P<frac>{_INT}(?:\.\d+)?\s?/\s?\d+(?:\.\d+)?)
|(?P<dec>{_INT}(?:\.\d+)?|\.\d+)
""", re.X)
UNIT_WORDS = [(r"cents?\b|¢", "cent"), (r"dollars?\b|bucks?\b", "usd"), (r"hours?\b|hrs?\b", "h"), (r"minutes?\b|mins?\b", "min"), (r"seconds?\b|secs?\b", "s"),
              (r"days?\b", "day"), (r"weeks?\b", "week")]
FAMILY = dict(cent=("money", 0.01), usd=("money", 1.0), s=("time", 1 / 60), min=("time", 1.0), h=("time", 60.0), day=("time", 1440.0), week=("time", 10080.0))
SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9}
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = dict(twenty=20, thirty=30, forty=40, fifty=50, sixty=60, seventy=70, eighty=80, ninety=90)
WORDNUM = re.compile(r"(?i)\b(?:(" + "|".join(TENS) + r")(?:[- ](one|two|three|four|five|six|seven|eight|nine))?|(" + "|".join(ONES) + r"))\b(?:\s(hundred|thousand|million)\b)?")


def _unit_after(text, e):
    m = re.match(r"\s?-?\s?(?:(%|percent\b)|(" + "|".join(SCALE) + r")\b)", text[e:])
    return m


def nums3(text, words=False, allow_one=False):
    """Numbers in text: dicts(start, end, value, kind, pct, unit, attr). attr = number used as an attribute ("50-cm", "1-hour").
    kind: dec / frac / mixed / sci / clock / word / duration. With words=True, number words are read too (only "one" needs allow_one)."""
    out = []
    for m in NUM3.finditer(text):
        s, e = m.span()
        if s > 0 and (text[s - 1].isalnum() or (text[s - 1] == "." and m.lastgroup != "dec") or (text[s - 1] == "." and s > 1 and text[s - 2].isdigit())):
            continue
        if re.match(r"(?:st|nd|rd|th)\b", text[e:]):                      # ordinals
            continue
        kind = m.lastgroup
        body = m.group().replace(",", "").replace("−", "-")
        try:
            if kind == "clock":
                h, mi = re.match(r"(\d+):(\d+)", body).groups()
                v = float(h) + float(mi) / 60
            elif kind == "sci":
                mm = re.match(r"(\d+(?:\.\d+)?)\s?(?:[x×*]\s?10\s?\^\s?(-?\d+)|[eE]([-+]?\d+))", body)
                v = float(mm.group(1)) * 10 ** int(mm.group(2) or mm.group(3))
            elif kind == "mixed":
                a, b, c = re.match(r"(\d+)\s(\d+)\s?/\s?(\d+)", body).groups()
                if float(c) == 0 or float(b) >= float(c):
                    continue
                v = float(a) + float(b) / float(c)
            elif kind == "frac":
                a, b = [float(x) for x in re.split(r"\s?/\s?", body)]
                if b == 0:
                    continue
                v = a / b
            else:
                v = float(body)
        except (ValueError, AttributeError):
            continue
        j = s
        unit = None
        if j > 0 and text[j - 1] in "$€£":
            unit = "usd" if text[j - 1] == "$" else "cur"
            j -= 1
        if j > 0 and text[j - 1] in "-−" and (j == 1 or not (text[j - 2].isalnum() or text[j - 2] in ").")):
            v = -v
        pct, scale = False, 1.0
        um = _unit_after(text, e)
        if um and um.group(1):
            pct, e = True, e + um.end()
        elif um and um.group(2):
            scale = SCALE[um.group(2).lower()]
            v, e = v * scale, e + um.end()
        attr = bool(re.match(r"-[A-Za-z]", text[e:]))
        if unit is None and not pct:
            for pat, u in UNIT_WORDS:
                if re.match(r"\s?(?:" + pat + ")", text[e:], re.I):
                    unit = u
                    break
        out.append(dict(start=s, end=e, value=v, kind=kind, pct=pct, unit=unit, attr=attr, scale=scale))
    if words:
        for m in WORDNUM.finditer(text):
            if any(t["start"] <= m.start() < t["end"] for t in out):
                continue
            tens, one, single, scale = m.groups()
            v = TENS[tens.lower()] + (ONES.index(one.lower()) if one else 0) if tens else ONES.index(single.lower())
            if single and single.lower() == "one" and not scale:
                if not allow_one or re.match(r"\s(?:of|another|more|thing|way|day|time)\b", text[m.end():]):
                    continue
                if re.search(r"(?i)\b(?:no|any|some|every|each|which|the|this|that)\s$", text[:m.start()]):
                    continue
            if scale:
                v *= dict(hundred=100, thousand=1000, million=1e6)[scale.lower()]
            e = m.end()
            unit = None
            for pat, u in UNIT_WORDS:
                if re.match(r"\s?(?:" + pat + ")", text[e:], re.I):
                    unit = u
                    break
            out.append(dict(start=m.start(), end=e, value=float(v), kind="word", pct=False, unit=unit, attr=bool(re.match(r"-[A-Za-z]", text[e:]))))
        out.sort(key=lambda t: t["start"])
    # "1 hour and 55 minutes" -> one duration, in minutes
    merged, i = [], 0
    while i < len(out):
        a = out[i]
        if i + 1 < len(out) and a["unit"] == "h" and out[i + 1]["unit"] == "min" and re.fullmatch(r"\s?(?:hours?|hrs?)\s?(?:,|and|,\s?and)?\s?", text[a["end"]:out[i + 1]["start"]], re.I):
            b = out[i + 1]
            merged.append(dict(start=a["start"], end=b["end"], value=a["value"] * 60 + b["value"], kind="duration", pct=False, unit="min", attr=False))
            i += 2
        else:
            merged.append(a)
            i += 1
    return merged


# ----------------------------------------------------------------------------------------------------------------- question
STOP = set("how many much what which is are was were did does do will would the a an of in to for and or if he she they it his her their them that this there be been have has had with on at "
           "from by than then can could should all its as so many number total calculate find determine i you we my your our s t".split())
IRREG = dict(paid="pay", bought="buy", sold="sell", spent="spend", made="make", got="get", ate="eat", gave="give", took="take", children="child", people="person", went="go", ran="run")
AUX = set("did does do would will can could are is were was of should must has have had".split())
ROUND_ASK = re.compile(r"(?i)\bround(ed|ing)?\s+(to|up|down|off|your|the answer)\b|\bnearest\b|\bapproximate(ly)?\b|\bestimate\b|\babout how\b|\bto the closest\b")


def stem(w):
    w = w.lower()
    if w in IRREG:
        return IRREG[w]
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[:-len(suf)]
    return w


def stems(text):
    return {stem(w) for w in re.findall(r"[A-Za-z]+", text)} - STOP


def asked_segment(question):
    parts = [p for p in re.split(r"(?<=[.!?])\s+|\.\.", question.strip()) if p.strip()]
    last = parts[-1] if parts else question
    ms = list(re.finditer(r"(?i)\b(how|what|find|calculate|determine)\b", last))
    return last[ms[-1].start():] if ms else last


def asked_noun(question):
    m = re.search(r"(?i)how many (?:more |fewer |additional |total |different |extra |whole |full )*([a-z]+)", asked_segment(question))
    if m and m.group(1).lower() not in AUX:
        return stem(m.group(1))
    m = re.search(r"(?i)how many ([^?]*?)\s(?:could|can|did|does|would|will|are|is|were|was|do|should|must|has|have)\b", asked_segment(question))
    w = re.findall(r"[A-Za-z]+", m.group(1)) if m else []
    return stem(w[-1]) if w else None


def asked_unit(question):
    seg = asked_segment(question)
    if re.search(r"(?i)percent|%", seg):
        return "%"
    m = re.search(r"(?i)(?:how many|in|how much in)\s+(cents|dollars|hours|minutes|seconds|days|weeks)\b", seg)
    return None if not m else dict(cents="cent", dollars="usd", hours="h", minutes="min", seconds="s", days="day", weeks="week")[m.group(1).lower()]


def question_values(question):
    return {round(t["value"], 6) for t in nums3(question, words=True, allow_one=True)}


# ----------------------------------------------------------------------------------------------------------------- stage A
STRONG = re.compile(r"(?i)^\s*(?:therefore|thus|hence|so|in total|altogether|consequently|as a result|overall|in conclusion|in all|in summary|total\b|finally|answer\b|final answer)\b")
TOTAL = re.compile(r"(?i)\b(?:(?:a|for a|the|in|grand) total(?: of)?|altogether|in all)\b")
CUE3 = re.compile(r"(?i)\b(?:therefore|thus|hence|consequently|as a result|which means|this means|that means|meaning|resulting in|leaving|leaves|so)\b")
SUBORD = re.compile(r"(?i)^\s*(?:since|because|if|as|when|after|with|given|once|while)\b")
NOT_ANSWER3 = re.compile(r"(?i)^\s*(?:to |first|let|if |we |in order|assuming|step|by |subtracting|adding|multiplying|dividing|using|based on|from |next|now|then)")
EXPL3 = re.compile(r"(?i)^\s*(?:here'?s|here is|here are|explanation|reasoning|calculation|this is because|that is because|\()")
ROUNDED = re.compile(r"(?i)\bround(?:ed|ing|s)?(?:\s\w+){0,2}?\sto\b")
CONTRAST = re.compile(r"(?i)\b(?:however|but|although|though|except|unless)\b")
REFUSE = re.compile(r"(?i)\b(?:can(?:no|')t|could ?n[o']t|unable to|impossible to|not possible to)\s(?:be\s)?(?:determine|solve|answer|calculate|find|provide|give)|"
                    r"not enough information|insufficient information|no (?:valid |correct )?(?:answer|solution)\b")
STRONG_W = re.compile(r"(?i)^\s*(?:therefore|thus|hence|so|in total|altogether|consequently|as a result|overall|in conclusion|in all|in summary|finally)\b")


def _distinct(toks):
    vals = []
    for t in toks:
        if all(abs(t["value"] - v) > 1e-9 for v in vals):
            vals.append(t["value"])
    return vals


def _noun_follows(text, tok, noun):
    if not noun:
        return False
    words = re.findall(r"[A-Za-z]+", text[tok["end"]:tok["end"] + 40])[:3]
    return any(stem(w) == noun for w in words)


def _complete(text, tok, open_end):
    """False when the number is the very end of a cut text and could still be growing."""
    return not open_end or bool(re.search(r"[A-Za-z%.)]", text[tok["end"]:tok["end"] + 12])) or tok["pct"]


def asserted(stmt, question, first=False, open_end=False):
    """The number a statement asserts. dict(tok, how, multi, anchor, new, noun) or None. multi = several quantities, no single one identifiable."""
    main = strip_parens(stmt)
    toks = [t for t in nums3(main) if not t["attr"]]
    if not toks:
        main = stmt
        toks = [t for t in nums3(main) if not t["attr"]]
    if not toks:
        main = strip_parens(stmt)
        toks = [t for t in nums3(main, words=True, allow_one=first) if not t["attr"]]
    toks = [t for t in toks if _complete(main, t, open_end)]
    if not toks:
        return None
    q = question_values(question)
    noun = asked_noun(question)
    new = [t for t in toks if round(t["value"], 6) not in q]

    def res(tok, how, anchor=False, multi=False):
        return dict(tok=tok, how=how, multi=multi, anchor=anchor, new=round(tok["value"], 6) not in q, noun=_noun_follows(main, tok, noun), main=main)

    def listed(ts):
        return len(_distinct(ts)) >= 3 and "=" not in main and len(re.findall(r",\s", main)) >= 2
    m = ROUNDED.search(main)
    if m and any(t["start"] >= m.end() for t in toks):
        return res(next(t for t in toks if t["start"] >= m.end()), "after 'rounded to'", True)
    ms = list(MARKER.finditer(main))
    if ms:
        a = ms[-1].end()
        seg_end = a + len(re.split(r",\s|;|\sbut\s", main[a:])[0])
        seg = [t for t in toks if a <= t["start"] < seg_end] or [t for t in toks if t["start"] >= a]
        if seg:
            eq = main.rfind("=", a, seg_end)
            after = [t for t in seg if t["start"] > eq]
            rest = [t for t in toks if t["start"] >= a]
            nouny = _distinct([t for t in rest if _noun_follows(main, t, noun)])
            return res((after or seg)[0], "after the answer marker", True, multi=(len(nouny) >= 2 and "=" not in main[a:]) or listed(rest))
    if SUBORD.search(main) and ", " in main:
        cut_at = main.rfind(", ") + 2
        tail = [t for t in toks if t["start"] >= cut_at]
        if tail:
            sub = asserted(main[cut_at:], question, False, open_end)
            if sub:
                sub["how"] = "main clause after the subordinate clause: " + sub["how"]
                return sub
    eq = max(main.rfind("="), main.rfind("≈"))
    if eq >= 0 and any(t["start"] > eq for t in toks):
        return res(next(t for t in toks if t["start"] > eq), "after the last '='", True)
    ms = list(TOTAL.finditer(main))
    if ms:
        after = [t for t in toks if t["start"] >= ms[-1].end()]
        before = [t for t in toks if t["end"] <= ms[-1].start()]
        if after or before:
            return res(after[0] if after else before[-1], "the total stated", True)
    vals = _distinct(toks)
    if len(vals) == 1:
        return res(toks[0], "only number in the statement")
    nouny = [t for t in toks if _noun_follows(main, t, noun)]
    if len(_distinct(nouny)) == 1:
        return res(nouny[0], "the number followed by the asked noun")
    ms = list(CUE3.finditer(main))
    if ms and any(t["start"] >= ms[-1].end() for t in toks):
        after = [t for t in toks if t["start"] >= ms[-1].end()]
        return res(after[0], "after the conclusion word", True, multi=listed(after))
    if listed(toks):
        return res(toks[0], "list of several quantities", multi=True)
    if len(_distinct(new)) == 1:
        return res(new[0], "only number not given in the question")
    return res((new or toks)[0], "several numbers, none singled out", multi=len(_distinct(new or toks)) >= 2)


def extract(text, question, cut):
    """Stage A. dict(status, value, unit, pct, kind, rule, statement). status: ANSWER / NONE / CUT / AMBIGUOUS. No gold answer is used."""
    raw = text.replace("</s>", "")
    S = [s for s in sentences(clean(text))]
    cut = bool(cut)

    def none(status, rule, i=None):
        return dict(status=status, value=None, unit=None, pct=False, kind=None, scale=1.0, rule=rule, statement=S[i] if i is not None and S else "")

    def ans(i, p, rule):
        t = p["tok"]
        return dict(status="ANSWER", value=t["value"], unit=t["unit"], pct=t["pct"], kind=t["kind"], scale=t.get("scale", 1.0), rule=f"{rule}: {p['how']}", statement=S[i])
    frag = len(S) - 1 if cut and S and not re.search(r"(?:[.!?][\"')\]*]*|\n)\s*$", raw) else None
    P = {}
    for i, s in enumerate(S):
        if re.match(r"(?i)\s*or\b", s) and i > 0:                         # "or 1 hour and 55 minutes": a restatement of the previous statement
            continue
        p = asserted(s, question, first=(i == 0), open_end=(i == frag))
        if p:
            P[i] = p
    if not P:
        return none("CUT" if cut else "NONE", "cut before any number" if cut else "no number in the answer")
    focus = stems(asked_segment(question))

    def overlap(i):
        return len(focus & stems(strip_parens(S[i]))) / len(focus) if focus else 0.0

    def strong(i):
        return bool(STRONG.search(S[i]))

    def score(i):
        p = P.get(i)
        return overlap(i) + 0.5 * strong(i) + 0.5 * bool(MARKER.search(S[i])) + (0.5 * p["noun"] + 0.5 * (p["how"] == "the total stated") if p else 0)

    def concl(i):
        return strong(i) or bool(MARKER.search(S[i])) or (i in P and (P[i]["noun"] or P[i]["how"] == "the total stated")) or overlap(i) >= 0.6
    idx = sorted(P)
    complete = [i for i in idx if i != frag]
    # headline: the first statement answers the question directly, an explanation follows
    head = None
    if 0 in P and 0 != frag and len(S) > 1:
        p0, m0 = P[0], strip_parens(S[0])
        if ("=" not in m0 and not re.match(r"\s*[-−+*/×÷]\s", p0["main"][p0["tok"]["end"]:]) and not NOT_ANSWER3.search(S[0]) and not S[0].rstrip().endswith(":") and not p0["multi"] and (p0["new"] or p0["noun"])
                and (score(0) >= 0.5 or EXPL3.search(S[1]))):
            head = 0
    markers = [i for i in complete if MARKER.search(S[i]) and P[i]["how"].endswith("after the answer marker")]
    if not cut:
        tail = S[-2:] if len(S) > 1 else S
        for k, s in enumerate(tail):
            if REFUSE.search(s) and not any(strong(j) and j in P and not REFUSE.search(S[j]) for j in range(len(S) - len(tail) + k + 1, len(S))):
                return none("NONE", "the answer ends by saying the question cannot be answered", len(S) - 1)
        if markers:
            i = markers[-1]
            if P[i]["multi"]:
                return none("AMBIGUOUS", "answer marker followed by several quantities", i)
            return ans(i, P[i], "answer marker")
        L = idx[0]
        for i in reversed(idx):
            if P[i]["anchor"] or P[i]["new"] or concl(i) or i == idx[0]:
                L = i
                break
        if head is not None and L != 0 and score(L) < 0.7 * max(score(0), 0.5):
            return ans(0, P[0], "answer stated first; later statements do not conclude on the asked quantity")
        if P[L]["multi"]:
            if head is not None:
                return ans(0, P[0], "answer stated first; the last statement lists several quantities")
            return none("AMBIGUOUS", "the concluding statement gives several quantities", L)
        return ans(L, P[L], "last concluding statement" if L == idx[-1] else "an earlier statement (later ones only repeat given numbers)")
    # ---- cut answers
    if markers:
        i = markers[-1]
        if not P[i]["multi"]:
            return ans(i, P[i], "cut answer, answer marker")
    if frag in P and MARKER.search(S[frag]) and P[frag]["how"].endswith("after the answer marker") and not P[frag]["multi"]:
        return ans(frag, P[frag], "cut answer, answer marker in the statement being written")
    F = P.get(frag) if frag is not None else None
    f_strong = frag is not None and bool(STRONG_W.search(S[frag]))
    f_contrast = frag is not None and bool(CONTRAST.search(S[frag]))
    f_usable = False
    if F and not F["multi"] and not f_contrast:
        main, t = F["main"], F["tok"]
        after = main[t["end"]:]
        single = len(_distinct([x for x in nums3(main) if not x["attr"]])) == 1
        f_usable = not re.match(r"\s*[*+x×/÷−-]\s", after) and ((F["anchor"] and F["how"] != "after the conclusion word") or (single and "," not in after and len(after.split()) <= 8))

    def on_topic(i):
        return bool(i in P and P[i]["noun"]) or overlap(i) >= 0.5
    if head is not None:
        v0 = P[0]["tok"]["value"]
        later = [i for i in complete if i > 0 and (STRONG_W.search(S[i]) or MARKER.search(S[i])) and not P[i]["multi"] and abs(P[i]["tok"]["value"] - v0) > 1e-9]
        if later:
            return none("AMBIGUOUS", "cut answer: answer stated first, a later complete conclusion gives another value", later[-1])
        if F and f_usable and f_strong and abs(F["tok"]["value"] - v0) > 1e-9:
            return none("AMBIGUOUS", "cut answer: answer stated first, the conclusion being written gives another value", frag)
        return ans(0, P[0], "cut answer, answer stated first")
    K = complete[-1] if complete else None
    k_last = K is not None and K >= max((i for i in range(len(S)) if i != frag and nums3(S[i])), default=-1)
    if f_strong:
        if F and f_usable:
            return ans(frag, F, "cut answer, conclusion statement being written")
        if not f_contrast and not nums3(strip_parens(S[frag])) and k_last and not P[K]["multi"] and P[K]["anchor"] and (on_topic(K) or overlap(frag) >= 0.5):
            return ans(K, P[K], "cut answer, conclusion opened right after the result")
        return none("CUT", "cut while writing the conclusion", frag)
    if k_last and not P[K]["multi"] and STRONG_W.search(S[K]) and (on_topic(K) or P[K]["anchor"]):
        return ans(K, P[K], "cut answer, last complete statement is a conclusion on the asked quantity")
    return none("CUT", "cut before a conclusion", len(S) - 1)


# ----------------------------------------------------------------------------------------------------------------- stage B
def gold_decimals(gold):
    g = repr(float(gold))
    return len(g.split(".")[1]) if "." in g and not g.endswith(".0") and "e" not in g else 0


def close(x, gold, rounding_asked=False):
    """Tolerance. Integer gold: equality up to floating-point noise. Gold with d decimals: half a unit of its last decimal (the gold itself is
    then a rounded value). When the question asks for rounding / an approximation: x must round (half up) to the gold."""
    d = gold_decimals(gold)
    if rounding_asked:
        return abs(math.floor(x * 10 ** d + 0.5) / 10 ** d - gold) < 1e-9
    if d == 0:
        return abs(x - gold) <= 1e-6 * max(1.0, abs(gold))
    return abs(x - gold) <= 0.5 * 10 ** -d + 1e-9


def equivalent(a, gold, question):
    """Stage B. (label 1/0/None, rule). Not a general test of mathematical equivalence: one number against one number, with the conversions listed here."""
    if a["status"] != "ANSWER":
        return None, "no final answer: " + a["status"]
    if a["kind"] == "clock":
        return None, "not comparable: the answer is a clock time"
    v, ra, qu = a["value"], bool(ROUND_ASK.search(question)), asked_unit(question)
    if close(v, gold, ra):
        return 1, "equal" if not ra or close(v, gold) else "equal after the rounding the question asks for"
    if a["pct"] and 0 < abs(gold) <= 1 and close(v / 100, gold, ra):
        return 1, "percentage equal to the gold fraction"
    if not a["pct"] and qu == "%" and 0 < abs(v) <= 1 and close(v * 100, gold, ra):
        return 1, "fraction equal to the gold percentage"
    sc = a.get("scale", 1.0)
    if sc != 1.0 and re.search(r"(?i)\b" + {1e3: "thousand", 1e6: "million", 1e9: "billion"}[sc], question) and close(v / sc, gold, ra):
        return 1, "equal in the scale unit the question uses"
    au = a["unit"]
    if au in FAMILY and qu in FAMILY and au != qu and FAMILY[au][0] == FAMILY[qu][0] and close(v * FAMILY[au][1] / FAMILY[qu][1], gold, ra):
        return 1, f"equal after unit conversion ({au} to {qu})"
    return 0, "different"


def grade3(text, question, gold, cut):
    a = extract(text, question, cut)
    lab, why = equivalent(a, gold, question)
    return lab, dict(a, compare=why)
