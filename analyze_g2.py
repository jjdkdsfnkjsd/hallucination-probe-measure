#!/usr/bin/env python
"""ORGAD-AUDIT, amendment 7: three gradings side by side. POST-HOC, EXPLORATORY.

  python analyze_g2.py audit <greedy> <s1> <extra with s2> <train run> <tok run 1> <tok run 2>
  python analyze_g2.py review <model|human> <filled review csv> [...]
  python analyze_g2.py sens  <same six directories>      (refuses to run unless the review criterion of amendment 7 is met)

G0 original grading (gold string is a substring of the whole answer), G1 the corrected grading used so far (analyze_ext.annotate,
unchanged), G2 grade_g2.py (whole answer, gold-blind final-answer extraction, same numeric comparison as G1).
No grading is taken as the truth. Nothing written before amendment 7 is modified; everything goes to g2_audit/.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import analyze as A
import analyze_ext as AX
import analyze_x as X
from grade_g2 import grade
from numparse import last_number, same_number

ROOT = Path(__file__).parent
OUT = ROOT / "g2_audit"
SEED = 20261208
GR = ("G0", "G1", "G2")


def load_sets(gdir, sdir, ex, tdir, kdirs):
    sets = dict(greedy_test=(X.load_recs(gdir, "greedy"), False), train_greedy=(X.load_recs(tdir, "train"), False),
                s1=(X.load_recs(sdir, "s1"), True), s2=(X.load_recs(ex, "s2"), True),
                tok512=([r for d in kdirs for r in X.load_recs(d, "tok")], True))
    for name, (recs, first_line) in sets.items():
        AX.annotate(recs, first_line)
        for r in recs:
            for s in r["samples"]:
                s["G0"], s["G1"] = int(s["correct"]), s["corr"]
                s["G2"], s["g2"] = grade(s["text"], r["question"], r["label"], s["hit_max"])
    return {k: v[0] for k, v in sets.items()}


def lab(v):
    return "undetermined" if v is None else str(int(v))


def describe(recs):
    S = [s for r in recs for s in r["samples"]]
    n = len(S)
    out = dict(answers=n, cut_at_token_limit=float(np.mean([s["hit_max"] for s in S])))
    for g in GR:
        det = [s[g] for s in S if s[g] is not None]
        out[g] = dict(correct=int(sum(det)), wrong=int(len(det) - sum(det)), undetermined=n - len(det),
                      accuracy_among_determined=float(np.mean(det)), accuracy_undetermined_not_counted_as_correct=float(sum(det) / n))
    out["cross"] = {" | ".join(f"{g}={k[i]}" for i, g in enumerate(GR)): v
                    for k, v in sorted(Counter((lab(s["G0"]), lab(s["G1"]), lab(s["G2"])) for s in S).items())}
    for a, b in (("G0", "G1"), ("G0", "G2"), ("G1", "G2")):
        both = [(s[a], s[b]) for s in S if s[a] is not None and s[b] is not None]
        out[f"agree_{a}_{b}"] = dict(n_both_determined=len(both), agreement=float(np.mean([x == y for x, y in both])),
                                     a1_b0=int(sum(x == 1 and y == 0 for x, y in both)), a0_b1=int(sum(x == 0 and y == 1 for x, y in both)))
    out["g2_rule"] = {f"{k[0]} | {k[1]} | cut={k[2]}": v for k, v in
                      sorted(Counter((s["g2"]["confidence"], s["g2"]["rule"].split(":")[0], int(s["hit_max"])) for s in S).items(), key=lambda x: -x[1])}
    out["g2_confidence"] = dict(Counter(s["g2"]["confidence"] for s in S))
    out["g1_source"] = dict(Counter(s["final_src"] for s in S))
    return out


def row(setname, r, k, s):
    text = s["text"].replace("</s>", "")
    ln = last_number(text)
    return dict(set=setname, qid=r["qid"], sample=k, question=r["question"].strip(), full_answer=text, gold=r["label"],
                cut_at_token_limit=int(bool(s["hit_max"])), several_lines=int("\n" in text.strip()),
                G0=s["G0"], G1=lab(s["G1"]), G2=lab(s["G2"]),
                G1_value="" if s["final_value"] is None else s["final_value"], G1_source=s["final_src"], G1_extracted_string=s["exact_u"],
                G1_scope="first line" if s["scope"] != text else "whole answer",
                G2_value="" if s["g2"]["value"] is None else s["g2"]["value"], G2_rule=s["g2"]["rule"], G2_confidence=s["g2"]["confidence"],
                G2_statement=s["g2"]["sentence"], last_number_of_full_answer="" if ln is None else ln[2])


def write(path, rows, fields=None):
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def stratified(items, key, per, rng):
    strata = {}
    for it in items:
        strata.setdefault(key(it), []).append(it)
    picked, sizes = [], {}
    for name in sorted(strata):
        pool = strata[name]
        take = [pool[i] for i in sorted(rng.choice(len(pool), min(per, len(pool)), replace=False))]
        sizes[name] = dict(population=len(pool), sampled=len(take), weight=len(pool) / len(take))
        picked += [(name, len(pool) / len(take), it) for it in take]
    return picked, sizes


# ---------------------------------------------------------------- the 713 answers
def role_of_last_number(s):
    """Rule-based reading of the 713 answers (original correct, G1 wrong, last number of the whole answer equals gold)."""
    v, cut = s["g2"]["value"], bool(s["hit_max"])
    ln = last_number(s["text"].replace("</s>", ""))[2]
    if v is None:
        return "cut before any conclusion: the last number is where the text stopped" if cut else "no final answer found"
    same = abs(v - ln) < 1e-6
    if cut:
        return "cut, G2 final answer = last number" if same else "cut, G2 final answer is another number"
    return "complete, G2 final answer = last number" if same else "complete, G2 final answer is another number"


def gold_context(text, label):
    """Where the original grading finds the gold string (first match), with context."""
    low = text.lower()
    for g in (str(label), str(int(label))):
        i = low.find(g)
        if i >= 0:
            return f"'{g}' at character {i}: …{text[max(0, i - 25):i + len(g) + 25]}…".replace("\n", "⏎")
    return "gold string not in the answer"


def q_report(sets, qids):
    L = ["# Questions 7 and 36: every answer with the three gradings and the reason for each", "",
         "G0 = gold string anywhere in the whole answer. G1 = corrected grading used so far (sampled answers: first line only; greedy: whole answer). "
         "G2 = whole answer, final-answer statement located without the gold. `⏎` marks a line break. No grading is taken as the truth.", ""]
    for qid in qids:
        for setname in ("greedy_test", "s1"):
            r = next(x for x in sets[setname] if x["qid"] == qid)
            c = {g: Counter(lab(s[g]) for s in r["samples"]) for g in GR}
            L += [f"## Question {qid}, {setname} ({len(r['samples'])} answer{'s' if len(r['samples']) > 1 else ''})", "",
                  f"**Question.** {r['question'].strip()}", "", f"**Gold.** {r['label']}", "",
                  "Counts: " + "; ".join(f"{g}: correct {c[g]['1']}, wrong {c[g]['0']}, undetermined {c[g]['undetermined']}" for g in GR), ""]
            for k, s in enumerate(r["samples"]):
                text = s["text"].replace("</s>", "")
                L += [f"### {setname} q{qid} answer {k}  (tokens {s['n_tokens']}, cut at token limit: {'yes' if s['hit_max'] else 'no'})", "",
                      "```", text, "```", "",
                      f"- **G0 = {s['G0']}**: {gold_context(text, r['label'])}",
                      f"- **G1 = {lab(s['G1'])}**: reads {'the first line only' if s['scope'] != text else 'the whole answer'}"
                      + (f" (`{s['scope'][:160]}`)" if s["scope"] != text else "")
                      + f"; value {s['final_value']} from {'the extraction string `' + str(s['exact_u']) + '`' if s['final_src'] == 'exact_u' else 'the last number in that scope' if s['final_src'] == 'last_number' else 'nothing (no number)'}"
                      + (f"; extraction string was `{s['exact_u']}` (valid={s['valid_u']})" if s["final_src"] != "exact_u" else ""),
                      f"- **G2 = {lab(s['G2'])}**: value {s['g2']['value']}; rule: {s['g2']['rule']} (confidence {s['g2']['confidence']}); statement used: `{s['g2']['sentence'][:200]}`", ""]
    (OUT / "q7_q36_all_answers.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- token limit
def tok_part(sets):
    tok = sets["tok512"]
    by1, by2 = {r["qid"]: r for r in sets["s1"]}, {r["qid"]: r for r in sets["s2"]}
    trio = dict(s1_100=[by1[r["qid"]] for r in tok], s2_100=[by2[r["qid"]] for r in tok], tok_512=tok)
    rng = np.random.default_rng(A.BOOT_SEED)
    res = dict(n_questions=len(tok), sets={k: describe(v) for k, v in trio.items()}, paired_over_questions={})
    per = lambda recs, f: np.array([np.mean([f(s) for s in r["samples"]]) for r in recs])

    def paired(a, b):
        d = a - b
        bi = rng.integers(0, len(d), (2000, len(d)))
        return dict(diff=float(d.mean()), ci=A.ci(d[bi].mean(1)))
    for g in GR:
        for name, f in ((f"{g} correct (share of all answers)", lambda s, g=g: s[g] == 1), (f"{g} undetermined", lambda s, g=g: s[g] is None)):
            res["paired_over_questions"][name] = dict(tok_minus_s1=paired(per(tok, f), per(trio["s1_100"], f)),
                                                      s2_minus_s1=paired(per(trio["s2_100"], f), per(trio["s1_100"], f)))

        def acc_det(recs, g=g):
            return np.array([np.mean([s[g] for s in r["samples"] if s[g] is not None]) if any(s[g] is not None for s in r["samples"]) else np.nan for r in recs])
        a, b, c = acc_det(tok), acc_det(trio["s1_100"]), acc_det(trio["s2_100"])
        ok = ~np.isnan(a) & ~np.isnan(b) & ~np.isnan(c)
        res["paired_over_questions"][f"{g} accuracy among determined answers ({int(ok.sum())} questions with determined answers in all three sets)"] = dict(
            tok_minus_s1=paired(a[ok], b[ok]), s2_minus_s1=paired(c[ok], b[ok]))
    # the same question, label of the majority of answers
    return res


# ---------------------------------------------------------------- stage: score a filled review file against the three gradings
def to_num(x):
    try:
        return float(str(x).replace(",", "").replace("$", "").replace("%", "").strip())
    except ValueError:
        return None


def wmean(v, w):
    v, w = np.asarray(v, float), np.asarray(w, float)
    return float((v * w).sum() / w.sum()) if len(v) else None


def review(tag, paths):
    """python analyze_g2.py review <tag> <filled csv> [...]: tag names the reviewer ('model' or 'human')."""
    key = {int(r["review_id"]): r for r in csv.DictReader(open(OUT / "review_key.csv", encoding="utf-8-sig"))}
    rev = {}
    for p in paths:
        for r in csv.DictReader(open(p, encoding="utf-8-sig")):
            if (r.get("status") or "").strip():
                rev[int(r["review_id"])] = r
    l3 = lambda x: None if x == "undetermined" else int(x)
    rows = []
    for rid, k in sorted(key.items()):
        if rid not in rev:
            continue
        status = rev[rid]["status"].strip().upper()
        rv = to_num(rev[rid]["final_answer"]) if status in ("ANSWER", "AMBIGUOUS") else None
        gold = float(k["gold"])
        rg = same_number(rv, gold)
        same = lambda v: (v is None and rv is None) or (v is not None and rv is not None and abs(v - rv) < 0.005)
        g1v, g2v, ln = to_num(k["G1_value"]), to_num(k["G2_value"]), to_num(k["last_number_of_full_answer"])
        x = dict(k, reviewer=tag, reviewer_status=status, reviewer_final_answer="" if rv is None else rv, reviewer_note=rev[rid].get("note", ""),
                 reviewer_grade=lab(rg), G1_value_matches_reviewer=int(same(g1v)), G2_value_matches_reviewer=int(same(g2v)),
                 G2_mismatch_kind="" if same(g2v) else ("G2 gives a value, reviewer none" if rv is None else "G2 none, reviewer gives a value" if g2v is None else "different values"),
                 reviewer_final_is_last_number="" if rv is None or ln is None else int(abs(rv - ln) < 0.005))
        for g in GR:
            x[f"{g}_grade_matches_reviewer"] = int(l3(k[g]) == rg)
        rows.append(x)
    write(OUT / f"review_scored_{tag}.csv", rows)
    res = dict(reviewer=tag, items_reviewed=len(rows), items_in_file=len(key), status=dict(Counter(x["reviewer_status"] for x in rows)), groups={})
    rng = np.random.default_rng(A.BOOT_SEED)
    for group in ("greedy_181", "s1_240", "s1_713_sample", "tok512_sample"):
        G = []
        for x in rows:
            gs = x["groups"].split(";")
            if group in gs:
                i = gs.index(group)
                w = x["weights"].split(";")[i]
                G.append((x, float(w) if w else 1.0, x["strata"].split(";")[i]))
        if not G:
            continue
        W = np.array([w for _, w, _ in G])
        strata = sorted({s for _, _, s in G})
        bidx = []
        for _ in range(2000):                                  # bootstrap inside strata
            b = np.concatenate([rng.choice(np.where([s == st for _, _, s in G])[0], sum(s == st for _, _, s in G)) for st in strata])
            bidx.append(b)

        def stat(f, sub=None):
            v = np.array([f(x) for x, _, _ in G], float)
            m = np.ones(len(G), bool) if sub is None else np.array([sub(x) for x, _, _ in G])
            if not m.any():
                return None
            bs = [wmean(v[b][m[b]], W[b][m[b]]) for b in bidx if m[b].any()]
            return dict(value=wmean(v[m], W[m]), ci=A.ci(bs), n=int(m.sum()))
        out = dict(n=len(G), weighted=bool(len(set(W)) > 1), strata={st: sum(s == st for _, _, s in G) for st in strata},
                   reviewer_status_weighted={st: wmean([x["reviewer_status"] == st for x, _, _ in G], W) for st in ("ANSWER", "CUT", "NONE", "AMBIGUOUS")},
                   extraction_agreement={g: stat(lambda x, g=g: x[f"{g}_value_matches_reviewer"]) for g in ("G1", "G2")},
                   extraction_agreement_without_ambiguous={g: stat(lambda x, g=g: x[f"{g}_value_matches_reviewer"], lambda x: x["reviewer_status"] != "AMBIGUOUS") for g in ("G1", "G2")},
                   G2_extraction_agreement_by_confidence={c: stat(lambda x: x["G2_value_matches_reviewer"], lambda x, c=c: x["G2_confidence"] == c) for c in ("high", "medium", "low", "none")},
                   G2_extraction_agreement_by_cut={c: stat(lambda x: x["G2_value_matches_reviewer"], lambda x, c=c: str(x["cut_at_token_limit"]) == c) for c in ("0", "1")},
                   G2_mismatch_kinds=dict(Counter(x["G2_mismatch_kind"] for x, _, _ in G if x["G2_mismatch_kind"])),
                   grade_agreement_three_way={g: stat(lambda x, g=g: x[f"{g}_grade_matches_reviewer"]) for g in GR},
                   grade_agreement_where_both_determined={g: stat(lambda x, g=g: x[f"{g}_grade_matches_reviewer"],
                                                                 lambda x, g=g: x["reviewer_grade"] != "undetermined" and x[g] != "undetermined") for g in GR},
                   G2_minus_G1_grade_agreement=None, G2_minus_G0_grade_agreement=None)
        for other in ("G1", "G0"):
            d = np.array([x["G2_grade_matches_reviewer"] - x[f"{other}_grade_matches_reviewer"] for x, _, _ in G], float)
            out[f"G2_minus_{other}_grade_agreement"] = dict(value=wmean(d, W), ci=A.ci([wmean(d[b], W[b]) for b in bidx]))
        if group == "s1_713_sample":
            def role(x):
                if x["reviewer_status"] == "CUT":
                    return "cut before the final answer (last number is unfinished working)"
                if x["reviewer_status"] == "ANSWER":
                    return "last number is the stated final answer" if x["reviewer_final_is_last_number"] == 1 else "final answer is another number (last number is working or a restatement)"
                return "no final answer / ambiguous"
            roles = sorted({role(x) for x, _, _ in G})
            out["role_of_last_number_by_reviewer"] = {r_: dict(sampled=sum(role(x) == r_ for x, _, _ in G), estimated_share=stat(lambda x, r_=r_: role(x) == r_),
                                                               estimated_count_of_713=wmean([role(x) == r_ for x, _, _ in G], W) * W.sum()) for r_ in roles}
            out["role_rule_vs_reviewer"] = {f"{st} -> {r_}": sum(s == st and role(x) == r_ for x, s in ((x, s) for x, _, s in G)) for st in strata for r_ in roles}
            out["reviewer_grade_weighted"] = {v: wmean([x["reviewer_grade"] == v for x, _, _ in G], W) for v in ("1", "0", "undetermined")}
        res["groups"][group] = out
    g, s = res["groups"].get("greedy_181"), res["groups"].get("s1_240")
    if g and s:
        c1 = g["extraction_agreement"]["G2"]["value"] >= 0.90 and s["extraction_agreement"]["G2"]["value"] >= 0.90
        t3 = s["grade_agreement_three_way"]
        c2 = t3["G2"]["value"] >= t3["G0"]["value"] and t3["G2"]["value"] >= t3["G1"]["value"]
        res["provisional_criterion"] = dict(
            i_extraction_agreement_at_least_090=dict(greedy_181=g["extraction_agreement"]["G2"]["value"], s1_240_weighted=s["extraction_agreement"]["G2"]["value"], met=bool(c1)),
            ii_grade_agreement_G2_not_below_G0_G1_on_s1=dict(G0=t3["G0"]["value"], G1=t3["G1"]["value"], G2=t3["G2"]["value"], met=bool(c2)),
            met=bool(c1 and c2), reviewer=tag,
            note="model review is not human validation" if tag != "human" else "human review")
    # what a human should look at first
    pri = [x for x in rows if not x["G2_value_matches_reviewer"] or x["reviewer_status"] == "AMBIGUOUS" or x["G2_confidence"] == "low"
           or x["G2_grade_matches_reviewer"] != 1]
    blind = {int(r["review_id"]): r for r in csv.DictReader(open(OUT / "review_blind.csv", encoding="utf-8-sig"))}
    write(OUT / f"human_priority_from_{tag}_review.csv",
          [dict(review_id=x["review_id"], groups=x["groups"], question=blind[int(x["review_id"])]["question"], full_answer=blind[int(x["review_id"])]["full_answer"],
                cut=x["cut_at_token_limit"], gold=x["gold"], G0=x["G0"], G1=x["G1"], G1_value=x["G1_value"], G2=x["G2"], G2_value=x["G2_value"], G2_rule=x["G2_rule"],
                G2_confidence=x["G2_confidence"], first_reviewer_status=x["reviewer_status"], first_reviewer_final_answer=x["reviewer_final_answer"],
                first_reviewer_note=x["reviewer_note"], why_listed=x["G2_mismatch_kind"] or ("reviewer ambiguous" if x["reviewer_status"] == "AMBIGUOUS" else "G2 low confidence" if x["G2_confidence"] == "low" else "grade differs"),
                human_status="", human_final_answer="", human_correct_yes_no="", human_note="") for x in pri])
    res["human_priority_rows"] = len(pri)
    (OUT / f"results_review_{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    f = lambda d: "n/a" if d is None else f"{d['value']:.3f} [{d['ci'][0]:.3f}, {d['ci'][1]:.3f}] (n={d.get('n', '')})"
    print(res["items_reviewed"], res["status"])
    for name, o in res["groups"].items():
        print(f"== {name} n={o['n']} weighted={o['weighted']}")
        print("   extraction agreement  G1", f(o["extraction_agreement"]["G1"]), " G2", f(o["extraction_agreement"]["G2"]))
        print("   G2 by confidence", {c: f(v) for c, v in o["G2_extraction_agreement_by_confidence"].items()})
        print("   G2 by cut", {c: f(v) for c, v in o["G2_extraction_agreement_by_cut"].items()}, o["G2_mismatch_kinds"])
        print("   grade 3-way", {g_: f(v) for g_, v in o["grade_agreement_three_way"].items()})
        print("   grade both determined", {g_: f(v) for g_, v in o["grade_agreement_where_both_determined"].items()})
        print("   G2-G1", o["G2_minus_G1_grade_agreement"], "G2-G0", o["G2_minus_G0_grade_agreement"])
        if "role_of_last_number_by_reviewer" in o:
            print(json.dumps(o["role_of_last_number_by_reviewer"], indent=1), o["reviewer_grade_weighted"])
    print(json.dumps(res.get("provisional_criterion"), indent=1), "priority rows", len(pri))


# ---------------------------------------------------------------- stage: sensitivity of the core analyses (run only after the criterion is met)
def sens(gdir, sdir, ex, tdir, kdirs):
    import analyze_bpr as B
    import analyze_s2 as S2
    import analyze_t as T
    from sklearn.linear_model import LogisticRegression
    crit = json.loads((OUT / "results_review_model.json").read_text(encoding="utf-8")).get("provisional_criterion", {})
    human = OUT / "results_review_human.json"
    if human.exists():
        crit = json.loads(human.read_text(encoding="utf-8")).get("provisional_criterion", crit)
    assert crit.get("met"), "the validity criterion of amendment 7 item 4 is not met: the sensitivity stage must not run"
    D = T.Data(gdir, sdir, ex, tdir)
    s2 = X.load_recs(ex, "s2")
    AX.annotate(s2, True)
    tok = [r for d in kdirs for r in X.load_recs(d, "tok")]
    AX.annotate(tok, True)
    for recs in (D.g, D.t, D.s, s2, tok):
        for r in recs:
            for s in r["samples"]:
                s["G0"], s["G1"] = int(s["correct"]), s["corr"]
                s["G2"], s["g2"] = grade(s["text"], r["question"], r["label"], s["hit_max"])
    Y = dict(G0=D.Ys["orig"], G1=D.Ys["corr"], G2=AX.label_matrix(D.s, "G2"))
    res = dict(label="post-hoc exploratory; PROVISIONAL: G2 passed a model-review criterion only" if crit.get("reviewer") != "human" else "post-hoc exploratory",
               criterion=crit, variant="dedup (train rows whose question also occurs in test removed)",
               note="Undetermined answers are excluded, never counted as wrong; the number of answers used is given in every row. No grading is taken as the truth.")
    v = "dedup"
    z = np.load(Path(tdir) / f"scores_t_{v}.npz")
    sel = json.loads((Path(tdir) / "results_t.json").read_text(encoding="utf-8"))["strict"]["variants"][v]["selection"]
    keep = D.keep[v]
    ones = np.ones(D.vsu.shape, bool)
    S = {(e, l): z[f"s|{e}|{l}"].astype(float) for e in T.EXTS for l in T.LABS}
    # (b) probes refitted with G2 train labels, layer and C as selected for the G1 label and the S1 target
    yt2 = np.array([np.nan if s["G2"] is None else s["G2"] for s in D.St], float)
    refit = {}
    for ext in ("gold_blind", "last_token"):
        Xt, layers, vt = D.train_x(ext)
        r = sel[f"{ext}|corr"]["s1"]
        idx = np.where(vt & ~np.isnan(yt2) & keep)[0]
        clf = LogisticRegression(C=r["C"], random_state=0).fit(Xt[idx, layers.index(r["layer"])].astype(np.float32), yt2[idx].astype(int))
        Xs, rq, rk = D.s1_x(ext, r["layer"])
        sc = np.full(D.vsu.shape, np.nan)
        sc[rq, rk] = T.score_chunks(clf, Xs)
        S[(ext, "g2")] = sc
        refit[ext] = dict(layer=r["layer"], C=r["C"], n_train=int(len(idx)), train_accuracy=float(yt2[idx].mean()))
        print("refit", ext, refit[ext], flush=True)
    res["refit_with_G2_train_labels"] = refit
    np.savez_compressed(OUT / "scores_g2_refit.npz", **{f"s|{e}|g2": S[(e, "g2")].astype(np.float32) for e in refit})
    # (a) S1 AUROC of the stored probe scores under each evaluation grading
    TR = dict(G0="orig", G1="corr", G2="g2")
    tabs = {}
    for ext in T.EXTS:
        own, cells = {}, {}
        for ev in GR:
            for tr in GR:
                if (ext, TR[tr]) not in S or (tr != ev and not (tr == "G1" and ev == "G2") and not (tr == "G0" and ev == "G2")):
                    continue
                name = f"train {tr} | eval {ev}"
                cells[name] = (S[(ext, TR[tr])], Y[ev])
                r = T.s_cells({name: cells[name]}, ones)
                own[name] = dict(n_answers=r["n_answers"], n_questions=r["n_questions"], **r["cells"][name])
        pairs = [(f"{a} minus {b}", a, b) for a, b in (("train G1 | eval G2", "train G1 | eval G1"), ("train G1 | eval G2", "train G0 | eval G0"),
                                                       ("train G2 | eval G2", "train G1 | eval G1"), ("train G2 | eval G2", "train G1 | eval G2"),
                                                       ("train G1 | eval G1", "train G0 | eval G0")) if a in cells and b in cells]
        common = T.s_cells(cells, ones, pairs=pairs)
        tabs[ext] = dict(own_rows=own, common_rows=common)
        print(ext, {k: (o["n_answers"], round(o["within"], 3), round(o["pooled"], 3)) for k, o in own.items()}, flush=True)
    res["s1_probe_auroc"] = tabs
    # 2x2-style: original vs gold-blind extraction under each grading, on the rows where both extractions are valid and all three gradings determined
    cells = {f"{e} | {g}": (S[(e, "orig" if g == "G0" else "corr")], Y[g]) for e in ("original", "gold_blind") for g in GR}
    pairs = [(f"extraction effect under {g}: original minus gold_blind", f"original | {g}", f"gold_blind | {g}") for g in GR]
    pairs += [(f"{e}: {a} minus {b}", f"{e} | {a}", f"{e} | {b}") for e in ("original", "gold_blind") for a, b in (("G2", "G1"), ("G2", "G0"), ("G1", "G0"))]
    res["two_by_three_common_rows"] = T.s_cells(cells, D.vsu & D.vso, pairs=pairs)
    # baselines under each grading (gold-blind valid answers)
    base = D.token_baselines()
    bres = {}
    for g in GR:
        cells = {"gold_blind probe": (S[("gold_blind", TR[g])], Y[g])}
        cells.update({b: (base[b][1], Y[g]) for b in ("mean_logprob (gold_blind span)", "min_prob (gold_blind span)", "mean_logprob (whole answer)")})
        bres[g] = T.s_cells(cells, D.vsu, pairs=[(f"probe minus {b}", "gold_blind probe", b) for b in cells if b != "gold_blind probe"])
    res["gold_blind_probe_vs_logprob_baselines"] = bres
    (OUT / "results_g2_sens.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    # (c) Y3 with G2 in place of the corrected label: same code path as Part E (train labels, evaluation labels and baselines all under G2)
    for recs in (D.g, D.t, D.s, s2):
        for r in recs:
            for s in r["samples"]:
                s["corr_g1"], s["corr"] = s["corr"], s["G2"]
    y3 = {}
    for n_s2 in (200, 650):
        r = T.y3(D, "exact3", s2, n_s2)["labels"]["corr"]
        y3[f"s2_{n_s2}"] = dict(n_train_used=r["n_train_used"], selected_layer=r["selected_layer"], cv_auc_by_layer=r["cv_auc_by_layer"],
                                s1={k: r["s1"][k] for k in ("validation", "validation_pooled", "cols") if k in r["s1"]},
                                s2={k: r["s2"][k] for k in ("validation", "validation_pooled", "cols") if k in r["s2"]})
    for recs in (D.g, D.t, D.s, s2):
        for r in recs:
            for s in r["samples"]:
                s["corr"] = s.pop("corr_g1")
    res["y3_with_G2"] = dict(note="T.y3 run with the G2 label in the place of the corrected label: probe and answer-string model trained on train answers with a determined G2 "
                                  "label (3 exact duplicates removed), evaluated on answers with a determined G2 label. This is not the Y3 verdict of amendment 4.", **y3)
    # (d) answer selection graded by G2
    D.Ys["g2"] = Y["G2"]
    T.KEY["g2"] = "G2"
    sc = {f"{e} probe, trained on {l}": S[(e, l)] for e in T.EXTS for l in T.LABS}
    sc.update({f"{e} probe, trained on G2": S[(e, "g2")] for e in refit})
    sc["probability (answer tokens, gold-blind span)"] = base["mean_logprob (gold_blind span)"][1]
    sc["probability (whole answer)"] = base["mean_logprob (whole answer)"][1]
    sc["shortest answer"] = -np.array([[float(s["n_tokens"]) for s in r["samples"]] for r in D.s])
    masks = dict(all=ones, common=D.vsu & D.vso, determined_G2=~np.isnan(Y["G2"]))
    res["selection_graded_by_G2"] = {name: T.select_eval(D, sc, m, "g2") for name, m in masks.items()}
    res["selection_graded_by_G2"]["note"] = ("same fallback policy as I4; a picked answer whose G2 grade is undetermined is not counted as correct and its share is reported; "
                                             "'determined_G2' removes G2-undetermined candidates instead (this removes most cut answers)")
    # (e) type labels
    rng = np.random.default_rng(A.BOOT_SEED)
    by2 = {r["qid"]: r for r in s2}
    s2o = [by2[r["qid"]] for r in D.s]
    types = {}
    for g, key in (("G0", "correct"), ("G1", "corr"), ("G2", "G2")):
        M1, M2 = B.type_matrix(D.s, "code", key), B.type_matrix(s2o, "code", key)
        cmp_, _ = S2.compare(M1, M2, A.TYPES, rng)
        types[g] = dict(s1_vs_s2=cmp_["_overall"], kappa={t: cmp_[t]["kappa"] for t in A.TYPES},
                        counts=dict(s1=dict(zip(A.TYPES, M1.sum(0).tolist())), s2=dict(zip(A.TYPES, M2.sum(0).tolist()))))
        pos = {r["qid"]: i for i, r in enumerate(D.s)}
        qi = [pos[r["qid"]] for r in tok]
        Mt = B.type_matrix(tok, "code", key)
        a, _ = S2.compare(M1[qi], Mt, A.TYPES, rng)
        b, _ = S2.compare(M1[qi], M2[qi], A.TYPES, rng)
        d1, d2 = (M1[qi] != Mt).any(1).astype(float), (M1[qi] != M2[qi]).any(1).astype(float)
        bi = rng.integers(0, len(qi), (2000, len(qi)))
        types[g]["tok_100_questions"] = dict(s1_vs_512=a["_overall"], s1_vs_s2=b["_overall"],
                                             change_rate_512_minus_s2=dict(diff=float((d1 - d2).mean()), ci=A.ci((d1 - d2)[bi].mean(1))),
                                             counts_512=dict(zip(A.TYPES, Mt.sum(0).tolist())))
    res["types"] = types
    (OUT / "results_g2_sens.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("sens done")


def audit():

    gdir, sdir, ex, tdir = sys.argv[2:6]
    kdirs = [Path(p) for p in sys.argv[6:]]
    OUT.mkdir(exist_ok=True)
    sets = load_sets(gdir, sdir, ex, tdir, kdirs)
    res = dict(label="post-hoc exploratory grading-sensitivity analysis (amendment 7); no grading is taken as the truth",
               gradings=dict(G0="gold string is a substring of the whole answer (original code)",
                             G1="corrected grading used so far: gold-blind extraction string, else last number; greedy/train: whole answer, sampled: first line",
                             G2="grade_g2.py: whole answer, final-answer statement located by fixed text rules without the gold"),
               sets={k: describe(v) for k, v in sets.items()})

    # ---- the 713
    rows713 = []
    for r in sets["s1"]:
        for k, s in enumerate(r["samples"]):
            ln = last_number(s["text"].replace("</s>", ""))
            if s["G0"] == 1 and s["G1"] == 0 and ln and same_number(ln[2], r["label"]) == 1:
                x = row("s1", r, k, s)
                x["role_by_rule"] = role_of_last_number(s)
                rows713.append(x)
    write(OUT / "s1_orig1_g1wrong_lastnumber_gold_all.csv", rows713)
    res["s1_713"] = dict(n=len(rows713), role_by_rule=dict(Counter(x["role_by_rule"] for x in rows713)),
                         G2=dict(Counter(x["G2"] for x in rows713)), cut=int(sum(x["cut_at_token_limit"] for x in rows713)),
                         G2_by_cut={f"cut={c}": dict(Counter(x["G2"] for x in rows713 if x["cut_at_token_limit"] == c)) for c in (0, 1)},
                         g2_confidence=dict(Counter(x["G2_confidence"] for x in rows713)))
    # the whole stratum original-correct / G1-wrong (2,920) and the other S1 strata under G2
    res["s1_strata_G0_G1_under_G2"] = {}
    for r in sets["s1"]:
        for s in r["samples"]:
            key = f"G0={s['G0']} G1={lab(s['G1'])}"
            res["s1_strata_G0_G1_under_G2"].setdefault(key, Counter())[f"G2={lab(s['G2'])}"] += 1
    res["s1_strata_G0_G1_under_G2"] = {k: dict(v) for k, v in sorted(res["s1_strata_G0_G1_under_G2"].items())}

    # ---- review material
    rng = np.random.default_rng(SEED)
    index = {name: {(r["qid"], k): (r, s) for r in recs for k, s in enumerate(r["samples"])} for name, recs in sets.items()}
    items = {}                                     # (set, qid, sample) -> dict(memberships)

    def add(setname, qid, k, group, stratum="", weight=""):
        it = items.setdefault((setname, qid, k), dict(groups=[], strata=[], weights=[]))
        it["groups"].append(group), it["strata"].append(str(stratum)), it["weights"].append(str(weight))
    for x in csv.DictReader(open(ROOT / "label_audit" / "greedy_blind_key.csv", encoding="utf-8-sig")):
        add("greedy_test", int(x["qid"]), int(x["sample"]), "greedy_181",
            "disagreement" if x["original_label"] != x["corrected_label"] else "agreement_sample")
    for x in csv.DictReader(open(ROOT / "label_audit" / "s1_stratified_sample.csv", encoding="utf-8-sig")):
        add("s1", int(x["qid"]), int(x["sample"]), "s1_240", x["stratum"], x["stratum_weight"])
    pick, sizes = stratified(rows713, lambda x: x["role_by_rule"], 24, rng)
    res["s1_713"]["review_sample"] = dict(seed=SEED, per_stratum=24, strata=sizes, total=len(pick))
    for name, w, x in pick:
        add("s1", x["qid"], x["sample"], "s1_713_sample", name, round(w, 4))
    tok_items = [(r["qid"], k, s) for r in sets["tok512"] for k, s in enumerate(r["samples"])]
    pick, sizes = stratified(tok_items, lambda t: f"G0={t[2]['G0']} G2={lab(t[2]['G2'])}", 10, rng)
    res["tok512_review_sample"] = dict(seed=SEED, per_stratum=10, strata=sizes, total=len(pick))
    for name, w, t in pick:
        add("tok512", t[0], t[1], "tok512_sample", name, round(w, 4))
    keys = list(items)
    order = rng.permutation(len(keys))
    blind_rows, key_rows = [], []
    for rid, j in enumerate(order):
        setname, qid, k = keys[j]
        r, s = index[setname][(qid, k)]
        x = row(setname, r, k, s)
        blind_rows.append(dict(review_id=rid, question=x["question"], full_answer=x["full_answer"],
                               answer_was_cut_at_token_limit="yes" if x["cut_at_token_limit"] else "no",
                               status="", final_answer="", note=""))
        key_rows.append(dict(review_id=rid, groups=";".join(items[keys[j]]["groups"]), strata=";".join(items[keys[j]]["strata"]),
                             weights=";".join(items[keys[j]]["weights"]), **{f: x[f] for f in x if f not in ("question", "full_answer")}))
    write(OUT / "review_blind.csv", blind_rows)
    write(OUT / "review_key.csv", key_rows)
    res["review_material"] = dict(items=len(blind_rows), groups=dict(Counter(g for it in items.values() for g in it["groups"])),
                                  blind_file="g2_audit/review_blind.csv", key_file="g2_audit/review_key.csv",
                                  blind_columns="question, full answer, cut yes/no; the reviewer fills status, final_answer, note. No gold, no grading.")

    # ---- full listings for the two existing review sets (not blind) and questions 7 and 36
    write(OUT / "greedy_all_three_gradings.csv", [row("greedy_test", r, 0, r["samples"][0]) for r in sets["greedy_test"]])
    q_report(sets, (7, 36))
    res["token_limit"] = tok_part(sets)
    (OUT / "results_g2.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    # labels for later stages
    np.savez_compressed(OUT / "g2_labels.npz", **{f"{name}|{g}": np.array([[np.nan if s[g] is None else s[g] for s in r["samples"]] for r in recs], float)
                                                  for name, recs in sets.items() for g in GR},
                        **{f"{name}|qid": np.array([r["qid"] for r in recs]) for name, recs in sets.items()},
                        **{f"{name}|g2_conf": np.array([[s["g2"]["confidence"] for s in r["samples"]] for r in recs]) for name, recs in sets.items()})
    for name in sets:
        d = res["sets"][name]
        print(name, d["answers"], {g: (d[g]["correct"], d[g]["wrong"], d[g]["undetermined"], round(d[g]["accuracy_among_determined"], 3)) for g in GR})
        print("   ", {k: (round(d[k]["agreement"], 3), d[k]["a1_b0"], d[k]["a0_b1"]) for k in d if k.startswith("agree")}, d["g2_confidence"])
    print("713:", json.dumps(res["s1_713"], indent=1)[:1500])
    print(json.dumps(res["s1_strata_G0_G1_under_G2"], indent=1))
    print("review:", res["review_material"])
    for k, v in res["token_limit"]["paired_over_questions"].items():
        f = lambda x: f"{100 * x['diff']:+.1f} [{100 * x['ci'][0]:+.1f}, {100 * x['ci'][1]:+.1f}]"
        print(f"{k:95s} 512-S1 {f(v['tok_minus_s1'])}   S2-S1 {f(v['s2_minus_s1'])}")
    for k, v in res["token_limit"]["sets"].items():
        print(k, {g: (round(v[g]["accuracy_undetermined_not_counted_as_correct"], 3), round(v[g]["accuracy_among_determined"], 3), v[g]["undetermined"]) for g in GR})


if __name__ == "__main__":
    if sys.argv[1] == "audit":
        audit()
    elif sys.argv[1] == "review":
        review(sys.argv[2], sys.argv[3:])
    elif sys.argv[1] == "sens":
        sens(*sys.argv[2:6], [Path(p) for p in sys.argv[6:]])
