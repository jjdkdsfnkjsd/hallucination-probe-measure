"""Development check of grade_g3 against the amendment 7 model review (587 answers, all DEVELOPMENT data). Not a validation.
  python dev_g3.py [show]   -> prints agreement of the extracted value with the model reviewer, per review group; 'show' lists mismatches."""
import csv
import sys
from pathlib import Path

from grade_g3 import extract, grade3

D = Path(__file__).parent / "g2_audit"


def num(x):
    return None if x in ("", None) else float(x)


def main():
    R = list(csv.DictReader(open(D / "review_scored_model.csv", encoding="utf-8-sig")))
    B = {x["review_id"]: x for x in csv.DictReader(open(D / "review_blind.csv", encoding="utf-8-sig"))}
    agg = {}
    for x in R:
        b = B[x["review_id"]]
        a = extract(b["full_answer"], b["question"], x["cut_at_token_limit"] == "1")
        rv = num(x["reviewer_final_answer"]) if x["reviewer_status"] == "ANSWER" else None
        v = a["value"] if a["kind"] != "clock" else None
        ok = (v is None and rv is None) or (v is not None and rv is not None and (abs(v - rv) < 0.005 or abs(v / a["scale"] - rv) < 0.005))
        g2 = x["G2_value_matches_reviewer"] == "1"
        lab, _ = grade3(b["full_answer"], b["question"], float(x["gold"]), x["cut_at_token_limit"] == "1")
        gs, ws = x["groups"].split(";"), x["weights"].split(";")
        for gi, grp in enumerate(gs):
            w = float(ws[gi]) if gi < len(ws) and ws[gi] else 1.0
            for key in (grp, grp + ("|cut" if x["cut_at_token_limit"] == "1" else "|complete")):
                d = agg.setdefault(key, dict(n=0, g3=0, g2=0, det=0, rdet=0, W=0.0, w3=0.0, w2=0.0))
                d["n"] += 1; d["g3"] += ok; d["g2"] += g2; d["det"] += v is not None; d["rdet"] += rv is not None
                d["W"] += w; d["w3"] += w * ok; d["w2"] += w * g2
        if "show" in sys.argv and not ok:
            print(f"--- id{x['review_id']} {x['groups']} q{x['qid']} cut={x['cut_at_token_limit']} G3={a['value']} [{a['status']}; {a['rule']}] REV={x['reviewer_status']} {x['reviewer_final_answer']} | {x['reviewer_note']}\n    {a['statement'][:160]!r}")
    for k in sorted(agg):
        d = agg[k]
        print(f"{k:28s} n={d['n']:3d}  G3 agree {d['g3'] / d['n']:.3f}  (G2, same reading: {d['g2'] / d['n']:.3f})  weighted: G3 {d['w3'] / d['W']:.3f} G2 {d['w2'] / d['W']:.3f}  G3 gives a value {d['det'] / d['n']:.3f}  reviewer gives a value {d['rdet'] / d['n']:.3f}")


if __name__ == "__main__":
    main()
