#!/usr/bin/env python
"""Prints the headline numbers of the blog post straight from the stored result files (no computation, CPU, seconds).

  python check_headline_numbers.py

Each line: finding, value read from the file, file, path inside the file. The files were written by the analysis scripts named in README.md.
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
S = ROOT / "summaries"
FILES = dict(t=S / "20261207_035918_extra__results_t.json", ext=S / "20261206_184537_s1__results_ext.json", s2=S / "20261207_005833_extra__results_s2.json",
             geo=S / "20261206_184537_s1__results_bpr_geo.json", viz=ROOT / "figures" / "viz_manifest.json", viz2=ROOT / "figures" / "viz2_manifest.json")
ROWS = [
    ("Original protocol reproduced: probe AUROC, answer-dependent extraction (train split -> test)", "t", "protocol/variants/as_is/exact_o/test_auc_mean"),
    ("Same probe, answer-agnostic extraction", "t", "protocol/variants/as_is/exact_u/test_auc_mean"),
    ("Grader x extraction interaction (A-B)-(C-D), within-question AUROC, first repeated-generation set", "t",
     "strict/variants/as_is/s1/two_by_two/differences/within/interaction (A-B)-(C-D)/diff"),
    ("Share of questions whose behaviour-type set changes between two independent 30-sample sets (original grading)", "s2", "n650/orig|code/fine/_overall/any_type_differs"),
    ("Same, corrected grading (alternative grader version 1)", "s2", "n650/corr|code/fine/_overall/any_type_differs"),
    ("Question-difficulty baseline, pooled AUROC (original labels)", "ext", "e4a/correct/pooled_auc"),
    ("Within-question AUROC of the answer-agnostic probe on independent resamples (200 preregistered questions, corrected grading)", "t",
     "y3/exact3|s2_200/labels/corr/s2/cols/probe L14/within"),
    ("Same, answer-string baseline", "t", "y3/exact3|s2_200/labels/corr/s2/cols/answer_string (train split)/within"),
    ("Type classification from vector dispersion, AUROC (exploratory)", "geo", "orig|code/tests/pair_E|raw/auc"),
    ("Spearman correlation of PC1 with the share of answers cut at the token limit", "viz", "pc1_spearman/share_hit_token_limit"),
    ("AUROC 'typed vs no type' by PC1, before removing length/truncation components", "viz2", "residualised/auc_typed_vs_no_type_by_pc1/before"),
    ("Same, after", "viz2", "residualised/auc_typed_vs_no_type_by_pc1/after"),
]


def get(J, path):
    o = J
    for k in path.split("/"):
        o = o[int(k)] if isinstance(o, list) else o[k]
    return o


def main():
    J = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in FILES.items()}
    for name, f, path in ROWS:
        try:
            v = get(J[f], path)
            print(f"{v:8.4f}  {name}\n          {FILES[f].relative_to(ROOT).as_posix()} :: {path}")
        except (KeyError, IndexError, TypeError) as e:
            print(f"  MISSING {name}\n          {FILES[f].relative_to(ROOT).as_posix()} :: {path}  ({type(e).__name__}: {e})")
    print("\nAnswer selection, accuracy (common answers, graded with the corrected grading; results_t.json :: select/variants/as_is/common|graded_corr/methods):")
    for k, v in J["t"]["select"]["variants"]["as_is"]["common|graded_corr"]["methods"].items():
        print(f"  {v['accuracy']:.3f}  {k}")
    print("\nAnswer selection, accuracy (same answers, graded with the original grader; .../common|graded_orig/methods):")
    for k, v in J["t"]["select"]["variants"]["as_is"]["common|graded_orig"]["methods"].items():
        print(f"  {v['accuracy']:.3f}  {k}")


if __name__ == "__main__":
    main()
