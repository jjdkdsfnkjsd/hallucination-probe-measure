#!/usr/bin/env python
"""Figures for the blog post / paper, English and Korean. CPU only; stored results and stored vectors only; nothing is re-estimated
except (a) question-bootstrap intervals for the digit figure, from stored labels, and (b) PCA projections of stored vectors
(the same projections as make_viz.py / make_viz2.py).

  python make_blog_figs.py results/<greedy>/out results/<s1>/out results/<extra>/out

Writes blog_figures/{en,ko}/*.png and blog_figures/blog_figs_manifest.json (every plotted number with its source).
Existing figures and result files are not touched.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).parent
OUT = ROOT / "blog_figures"
SUM = ROOT / "summaries"
BLUE, ORANGE, GREY, DARK, LIGHT = "#0072B2", "#D55E00", "#8C8C8C", "#222222", "#D9D9D9"
TYPES = ["A", "B1", "B2", "C1", "C2", "D", "E1", "E2"]
NAME = {"en": {"A": "Refuses to answer", "B1": "Consistently correct (all)", "B2": "Consistently correct (most)", "C1": "Consistently incorrect (all)",
               "C2": "Consistently incorrect (most)", "D": "Two competing answers", "E1": "Many answers (none correct)", "E2": "Many answers (some correct)",
               "no type": "No type assigned", "C1/C2": "Consistently incorrect (all or most)", "E1/E2": "Many answers"},
        "ko": {"A": "답변 거부", "B1": "일관된 정답 (전부)", "B2": "일관된 정답 (대부분)", "C1": "일관된 오답 (전부)", "C2": "일관된 오답 (대부분)",
               "D": "두 답의 경합", "E1": "여러 답 (정답 없음)", "E2": "여러 답 (정답 포함)", "no type": "유형 없음", "C1/C2": "일관된 오답 (전부 또는 대부분)", "E1/E2": "여러 답"}}
LANG = "en"


def T(en, ko):
    return en if LANG == "en" else ko


def setup(lang):
    global LANG
    LANG = lang
    plt.rcParams.update({"font.family": "Malgun Gothic" if lang == "ko" else "DejaVu Sans", "axes.unicode_minus": False, "font.size": 10.5,
                         "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 170, "savefig.dpi": 170,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555", "xtick.color": "#333333", "ytick.color": "#333333"})
    (OUT / lang).mkdir(parents=True, exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / LANG / f"{name}.png", bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)


def hbar(ax, labels, vals, cis, cols, styles=None, fmt="{:.3f}", xlim=(0, 1), pad=0.012, texts=None):
    """Horizontal bars, top to bottom. style 'hollow' = a value that is not a measurement of this study (reported / expected / upper bound)."""
    y = np.arange(len(vals))[::-1]
    for i, (v, ci, c) in enumerate(zip(vals, cis, cols)):
        st = (styles or [None] * len(vals))[i]
        if st == "hollow":
            ax.barh(y[i], v - xlim[0], left=xlim[0], height=0.62, facecolor="white", edgecolor=c, hatch="////", linewidth=1.2)
        else:
            ax.barh(y[i], v - xlim[0], left=xlim[0], height=0.62, color=c)
        hi = v
        if ci:
            ax.plot(ci, [y[i], y[i]], color=DARK, lw=1.3, solid_capstyle="butt")
            for e in ci:
                ax.plot([e, e], [y[i] - 0.1, y[i] + 0.1], color=DARK, lw=1.3)
            hi = ci[1]
        ax.text(hi + pad, y[i], texts[i] if texts else fmt.format(v) + (f"  [{fmt.format(ci[0])}, {fmt.format(ci[1])}]" if ci else ""), va="center", fontsize=9.5, color=DARK)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlim(*xlim); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#E6E6E6", lw=0.8); ax.set_axisbelow(True)


def note(fig, text, y=None, gap=0.035, layout=True):
    """Footnote under the lowest axis (labels included), left-aligned with the leftmost label. Lays the figure out first."""
    if layout and (fig._suptitle is not None or len(fig.axes) > 1):
        try:
            fig.tight_layout(rect=(0, 0, 1, 0.94 if fig._suptitle is not None else 1))
        except Exception:
            pass
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    bb = [inv.transform_bbox(ax.get_tightbbox(r)) for ax in fig.axes]
    fig.text(min(b.x0 for b in bb), min(b.y0 for b in bb) - gap, text, fontsize=8.6, color="#555555", ha="left", va="top", linespacing=1.45)


# ---------------------------------------------------------------- new figures from stored results
def fig_headline(t, man):
    p = t["protocol"]["variants"]["as_is"]
    o, u = p["exact_o"], p["exact_u"]
    man["n1_headline"] = dict(source="summaries/20261207_035918_extra__results_t.json :: protocol/variants/as_is/{exact_o,exact_u}",
                              paper_reported=0.92, reproduction=dict(mean_5_seeds=o["test_auc_mean"], sd=o["test_auc_std"], full_test=o["test_auc_full"], ci95=o["test_auc_ci"], n_train=o["n_train"], n_test=o["n_test"], layer=o["layer"]),
                              answer_agnostic=dict(mean_5_seeds=u["test_auc_mean"], sd=u["test_auc_std"], full_test=u["test_auc_full"], ci95=u["test_auc_ci"], n_train=u["n_train"], n_test=u["n_test"], layer=u["layer"]))
    assert round(o["test_auc_mean"], 3) == 0.969 and round(u["test_auc_mean"], 3) == 0.783
    fig, ax = plt.subplots(figsize=(9.2, 3.3))
    hbar(ax, [T("Reported in the original paper\n(not measured here)", "원 논문 보고값\n(이 연구의 측정값 아님)"),
              T("Our reproduction, original protocol\n(token located with the gold answer)", "재현: 원 논문 절차 그대로\n(정답으로 토큰 위치 지정)"),
              T("Same protocol, answer-agnostic extraction\n(token located without the gold answer)", "같은 절차, 정답 정보 없는 추출\n(정답 없이 토큰 위치 지정)")],
         [0.92, o["test_auc_mean"], u["test_auc_mean"]], [None, o["test_auc_ci"], u["test_auc_ci"]], [GREY, BLUE, ORANGE], ["hollow", None, None], xlim=(0.5, 1.0), pad=0.006,
         texts=["0.920"] + [f"{d['test_auc_mean']:.3f}   " + T("whole test set", "test 전체") + f" {d['test_auc_full']:.3f} [{d['test_auc_ci'][0]:.3f}, {d['test_auc_ci'][1]:.3f}]" for d in (o, u)])
    ax.set_xlim(0.5, 1.24); ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel(T("AUROC of the correctness probe (0.5 = chance)", "정오답 프로브의 AUROC (0.5 = 우연 수준)"))
    ax.set_title(T("Math probe: reported value, reproduction, and answer-agnostic extraction", "Math 프로브: 보고값, 재현, 정답 정보 없는 추출"))
    note(fig, T(f"Mistral-7B-Instruct-v0.2, Math. Probe trained on the train split, evaluated on greedy answers of the test split; original grader in both rows.\n"
                f"Bar and first number = mean over 5 seeds (the paper's way of reporting). Whisker = 95% bootstrap interval of the AUROC computed once on the whole test set.\n"
                f"The two measured rows are evaluated on different answers ({o['n_test']} and {u['n_test']}: those for which each extraction finds a token).",
                f"Mistral-7B-Instruct-v0.2, Math. train split으로 학습, test split의 단일 생성 답변으로 평가. 두 행 모두 원 논문 채점기.\n"
                f"막대와 첫 숫자 = seed 5개 평균(원 논문의 보고 방식). 수염 = test 전체에서 한 번 구한 AUROC의 95% 부트스트랩 구간.\n"
                f"측정한 두 행은 평가 답변이 다르다({o['n_test']}개, {u['n_test']}개: 각 추출 방식이 토큰을 찾은 답변)."))
    save(fig, "n1_reported_reproduced_agnostic")


def fig_2x2(t, man):
    x = t["strict"]["variants"]["dedup"]["s1"]["two_by_two"]
    c = x["cells"]
    cells = {("orig", "o"): c["original|train_orig|eval_orig"], ("corr", "o"): c["original|train_corr|eval_corr"],
             ("orig", "u"): c["gold_blind|train_orig|eval_orig"], ("corr", "u"): c["gold_blind|train_corr|eval_corr"]}
    it = x["differences"]["within"]["interaction (A-B)-(C-D)"]
    man["n2_two_by_two"] = dict(source="results_t.json :: strict/variants/dedup/s1/two_by_two (train rows that overlap with test removed)", n_answers=x["n_answers"], n_questions=x["n_questions"],
                                cells={f"{g}|{e}": dict(within=v["within"], ci95=v["within_ci"], questions=v["n_questions_within"]) for (g, e), v in cells.items()}, interaction=it,
                                as_is_variant={k: v["within"] for k, v in t["strict"]["variants"]["as_is"]["s1"]["two_by_two"]["cells"].items()})
    assert [round(cells[k]["within"], 3) for k in (("orig", "o"), ("orig", "u"), ("corr", "o"), ("corr", "u"))] == [0.885, 0.612, 0.795, 0.714]
    fig, ax = plt.subplots(figsize=(7.6, 4.9))
    xs = [0, 1]
    for g, col, mk, lab, dx in (("orig", BLUE, "o", T("Original grader (gold string anywhere in the answer)", "원 논문 채점기 (답변 어디든 정답 문자열이 있으면 정답)"), -0.035),
                                ("corr", ORANGE, "s", T("Alternative grader version 1 (final number equals gold)", "대안 채점기 버전 1 (최종 숫자가 정답과 같으면 정답)"), 0.035)):
        v = [cells[(g, "o")], cells[(g, "u")]]
        ax.plot([p + dx for p in xs], [q["within"] for q in v], color=col, lw=2, marker=mk, ms=8, label=lab)
        for p, q in zip(xs, v):
            ax.plot([p + dx, p + dx], q["within_ci"], color=col, lw=1.4)
            ax.text(p + dx + (0.06 if p else -0.06), q["within"], f"{q['within']:.3f}", color=col, va="center", ha="left" if p else "right", fontsize=10.5, fontweight="bold")
    ax.axhline(0.5, color=GREY, lw=0.9, ls="--"); ax.text(1.42, 0.505, T("chance", "우연 수준"), fontsize=8.5, color=GREY, ha="right")
    ax.set_xticks(xs); ax.set_xticklabels([T("Original extraction\n(token located with the gold answer)", "원 논문식 추출\n(정답으로 토큰 위치 지정)"),
                                           T("Answer-agnostic extraction\n(token located without the gold answer)", "정답 정보 없는 추출\n(정답 없이 토큰 위치 지정)")])
    ax.set_xlim(-0.45, 1.45); ax.set_ylim(0.45, 1.0)
    ax.set_ylabel(T("Within-question AUROC, 95% interval", "질문 안 AUROC, 95% 구간"))
    ax.grid(axis="y", color="#E6E6E6", lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set_title(T("Grader × extraction: the effect of the grader reverses with the extraction", "채점기 × 추출 방식: 채점기의 효과가 추출 방식에 따라 뒤집힌다"))
    note(fig, T(f"Interaction (difference of the two grader effects): {it['diff']:+.3f} [{it['ci'][0]:.3f}, {it['ci'][1]:.3f}], question bootstrap.\n"
                f"Probe trained on the train split (rows overlapping with test removed), evaluated on the first set of 30 sampled answers per test question;\n"
                f"{x['n_answers']:,} answers of {x['n_questions']} questions valid in all four cells. Within-question AUROC uses questions with both a correct and a wrong answer\n"
                f"({cells[('orig','o')]['n_questions_within']} under the original grader, {cells[('corr','o')]['n_questions_within']} under version 1). Changing the grader changes training and evaluation labels together.\n"
                "The original extraction uses the gold answer at evaluation time as well. Version 1 has not been validated by human review.",
                f"교호작용(두 채점기 효과의 차): {it['diff']:+.3f} [{it['ci'][0]:.3f}, {it['ci'][1]:.3f}], 문항 부트스트랩.\n"
                f"train split으로 학습(test와 겹치는 행 제외), test 문항당 30개 반복 생성 답변의 첫 번째 집합으로 평가.\n"
                f"네 칸 모두에서 유효한 {x['n_answers']:,}개 답변({x['n_questions']}문항). 질문 안 AUROC는 정답과 오답이 모두 있는 문항만 사용\n"
                f"(원 논문 채점기 {cells[('orig','o')]['n_questions_within']}문항, 버전 1 {cells[('corr','o')]['n_questions_within']}문항). 채점기를 바꾸면 학습 라벨과 평가 라벨이 함께 바뀐다.\n"
                "원 논문식 추출은 평가 때도 정답을 사용한다. 버전 1은 사람 검증을 받지 않았다."))
    save(fig, "n2_grader_by_extraction")


def fig_digits(s_recs, man):
    Z = np.load(ROOT / "g2_audit" / "g2_labels.npz", allow_pickle=True)
    G0, G1, G2 = Z["s1|G0"], Z["s1|G1"], Z["s1|G2"]
    assert [r["qid"] for r in s_recs] == list(Z["s1|qid"])
    dg = np.array([min(len(str(int(abs(r["label"])))), 4) for r in s_recs])
    pos = (G0 == 1)
    both = pos & (G1 == 0) & (G2 == 0)
    rng = np.random.default_rng(12345)
    bi = rng.integers(0, len(dg), (2000, len(dg)))
    rows = {}
    for d in (1, 2, 3, 4):
        m = dg == d
        a, b = pos[m].sum(), both[m].sum()
        pq, bq = (pos * m[:, None]).sum(1), (both * m[:, None]).sum(1)
        bs = bq[bi].sum(1) / np.maximum(pq[bi].sum(1), 1)
        rows[d] = dict(questions=int(m.sum()), original_correct=int(a), both_alternatives_wrong=int(b), share=float(b / a), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    tot = dict(original_correct=int(pos.sum()), both_alternatives_wrong=int(both.sum()), share=float(both.sum() / pos.sum()))
    man["n3_digits"] = dict(source="g2_audit/g2_labels.npz (s1|G0, s1|G1, s1|G2) and the gold answers of the stored records; interval = question bootstrap, 2,000, computed here",
                            by_digits={str(k): v for k, v in rows.items()}, all=tot)
    assert [round(100 * rows[d]["share"], 1) for d in (1, 2, 3)] == [27.5, 10.3, 5.2]
    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    xs = np.arange(4)
    v = [100 * rows[d]["share"] for d in (1, 2, 3, 4)]
    ax.bar(xs, v, width=0.6, color=[BLUE, BLUE, BLUE, LIGHT], edgecolor=[BLUE, BLUE, BLUE, GREY])
    for i, d in enumerate((1, 2, 3, 4)):
        lo, hi = [100 * e for e in rows[d]["ci95"]]
        ax.plot([i, i], [lo, hi], color=DARK, lw=1.3)
        for e in (lo, hi):
            ax.plot([i - 0.07, i + 0.07], [e, e], color=DARK, lw=1.3)
        ax.text(i, hi + 1.2, f"{v[i]:.1f}%", ha="center", fontsize=11, fontweight="bold", color=DARK)
    tl = [T("1 digit", "한 자리"), T("2 digits", "두 자리"), T("3 digits", "세 자리"), T("4 or more digits", "네 자리 이상")]
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{tl[i]}\n{rows[d]['both_alternatives_wrong']:,} / {rows[d]['original_correct']:,}\n" + T(f"{rows[d]['questions']} questions", f"{rows[d]['questions']}문항") for i, d in enumerate((1, 2, 3, 4))])
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_ylim(0, 40); ax.set_ylabel(T("Share of answers the original grader accepts\nthat both alternative graders reject (%)", "원 논문 채점기가 정답 처리한 답변 중\n두 대안 채점기가 모두 오답으로 본 비율 (%)"))
    ax.set_xlabel(T("Number of digits of the gold answer\n(second line: answers rejected by both alternative graders / accepted by the original grader)",
                    "정답(gold)의 자릿수\n(둘째 줄: 두 대안 채점기가 모두 오답 처리한 답변 / 원 논문 채점기가 정답 처리한 답변)"), labelpad=8, fontsize=9.5)
    ax.grid(axis="y", color="#E6E6E6", lw=0.8); ax.set_axisbelow(True)
    ax.set_title(T("Grader disagreement is concentrated in one-digit gold answers", "채점기 불일치는 한 자리 정답에 몰려 있다"))
    note(fig, T(f"First set of 30 sampled answers per test question (19,500 answers). Denominator: answers the original substring grader marks correct ({tot['original_correct']:,}).\n"
                f"Numerator: those that alternative graders version 1 and version 2 both mark wrong ({tot['both_alternatives_wrong']:,}; {100 * tot['share']:.1f}% overall). 95% question-bootstrap intervals.\n"
                "This is a disagreement rate between rule-based graders, not a validated error rate: neither alternative grader has passed human validation.\n"
                "The last bar (light) rests on few questions.",
                f"test 문항당 30개 반복 생성 답변의 첫 번째 집합(19,500답). 분모: 원 논문의 부분 문자열 채점기가 정답 처리한 답변({tot['original_correct']:,}개).\n"
                f"분자: 그중 대안 채점기 버전 1과 버전 2가 모두 오답으로 본 답변({tot['both_alternatives_wrong']:,}개; 전체 {100 * tot['share']:.1f}%). 95% 문항 부트스트랩 구간.\n"
                "규칙 기반 채점기 사이의 불일치율이며 검증된 오판정률이 아니다. 두 대안 채점기 모두 사람 검증을 통과하지 않았다.\n"
                "마지막 막대(연한 색)는 문항 수가 적다."))
    save(fig, "n3_disagreement_by_digits")


def fig_independent(t, man):
    y = t["y3"]["exact3|s2_200"]["labels"]["corr"]
    s = y["s2"]; c = s["cols"]; v = s["validation"]
    man["n4_independent_resample"] = dict(source="results_t.json :: y3/exact3|s2_200/labels/corr/s2", n_answers=s["n_answers"], n_questions=s["n_questions"], n_questions_within=s["n_questions_within"],
                                          cols={k: dict(within=d["within"], ci95=d["within_ci"]) for k, d in c.items()}, difference_probe_minus_answer_string=v)
    assert round(c["probe L14"]["within"], 3) == 0.744 and round(c["answer_string (train split)"]["within"], 3) == 0.643
    rows = [("probe L14", T("Hidden-state probe (layer 14, answer-agnostic extraction)", "내부 표현 프로브 (층 14, 정답 정보 없는 추출)"), BLUE),
            ("answer_string (train split)", T("Answer-string baseline (surface features of the answer text)", "답 문자열 기준선 (답 문자열의 표면 특징)"), ORANGE),
            ("mean_logprob", T("Mean token log-probability of the answer", "답 토큰의 평균 로그 확률"), GREY),
            ("min_prob", T("Minimum token probability of the answer", "답 토큰의 최소 확률"), GREY),
            ("min_logit", T("Minimum token logit of the answer", "답 토큰의 최소 logit"), GREY)]
    fig, ax = plt.subplots(figsize=(9.6, 3.9))
    hbar(ax, [r[1] for r in rows], [c[r[0]]["within"] for r in rows], [c[r[0]]["within_ci"] for r in rows], [r[2] for r in rows], xlim=(0.4, 1.0), pad=0.008)
    ax.axvline(0.5, color=GREY, lw=0.9, ls="--")
    ax.set_xlim(0.4, 1.06); ax.set_xlabel(T("Within-question AUROC (0.5 = chance)", "질문 안 AUROC (0.5 = 우연 수준)"))
    ax.set_title(T("Independent resample: probe vs baselines inside a question", "독립 반복 생성: 질문 안에서 프로브와 기준선"))
    note(fig, T(f"Probe minus answer-string baseline: {v['diff']:+.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}] (paired question bootstrap, p = {v['p']}).\n"
                f"Trained on the train split; evaluated on the second, independent set of 30 sampled answers for the 200 preregistered test questions\n"
                f"({s['n_answers']:,} answers with a valid extraction and a determined label; {s['n_questions_within']} questions have both a correct and a wrong answer).\n"
                "Labels: alternative grader version 1 (not validated by human review). The test questions had been analysed before; they are not unseen data.",
                f"프로브와 답 문자열 기준선의 차: {v['diff']:+.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}] (문항 단위 paired 부트스트랩, p = {v['p']}).\n"
                f"train split으로 학습, 사전등록한 test 200문항의 두 번째(독립) 30개 반복 생성 답변으로 평가\n"
                f"(추출이 유효하고 판정이 정해진 {s['n_answers']:,}개 답변; 정답과 오답이 모두 있는 문항 {s['n_questions_within']}개).\n"
                "라벨: 대안 채점기 버전 1(사람 검증 전). test 문항은 이전에 분석한 적이 있어 처음 보는 데이터가 아니다."))
    save(fig, "n4_independent_resample")


def fig_type_change(man):
    s = json.loads((SUM / "20261207_005833_extra__results_s2.json").read_text(encoding="utf-8"))["n650"]
    keys = [("orig|code", T("Thresholds of the released code · original grader", "공개 코드의 기준 · 원 논문 채점기"), BLUE),
            ("corr|code", T("Thresholds of the released code · alternative grader version 1", "공개 코드의 기준 · 대안 채점기 버전 1"), ORANGE),
            ("orig|paper", T("Thresholds as worded in the paper · original grader", "논문 본문의 기준 · 원 논문 채점기"), BLUE),
            ("corr|paper", T("Thresholds as worded in the paper · alternative grader version 1", "논문 본문의 기준 · 대안 채점기 버전 1"), ORANGE)]
    o = {k: s[k]["fine"]["_overall"] for k, _, _ in keys}
    man["n5_type_change"] = dict(source="summaries/20261207_005833_extra__results_s2.json :: n650/<grading|rule>/fine/_overall", definition="share of the 650 questions whose set of types (8 types, non-exclusive) differs between "
                                 "the first and the second independent set of 30 sampled answers", values={k: dict(any_type_differs=v["any_type_differs"], ci95=v["any_type_differs_ci"],
                                 questions_with_a_type_in_either_set=v["questions_with_a_type_in_either_set"], any_type_differs_among_typed=v["any_type_differs_among_typed"]) for k, v in o.items()})
    assert round(100 * o["orig|code"]["any_type_differs"], 1) == 21.4
    fig, ax = plt.subplots(figsize=(9.6, 3.6))
    hbar(ax, [k[1] for k in keys], [100 * o[k[0]]["any_type_differs"] for k in keys], [[100 * e for e in o[k[0]]["any_type_differs_ci"]] for k in keys], [k[2] for k in keys], fmt="{:.1f}", xlim=(0, 40), pad=0.5)
    ax.set_xlim(0, 44); ax.set_xlabel(T("Questions whose set of behaviour types changes between two independent sets of 30 answers (%)", "독립된 두 30개 답변 집합 사이에서 행동 유형 집합이 바뀐 문항 (%)"))
    ax.set_title(T("Behaviour-type labels change when the 30 answers are sampled again", "30개 답변을 다시 생성하면 행동 유형 라벨이 바뀐다"))
    a = o["orig|code"]; b = o["corr|code"]
    note(fig, T(f"650 test questions; same model, prompt and sampling settings, different random draws. 8 types, non-exclusive; a question counts when its set of types is not identical.\n"
                f"95% question-bootstrap intervals. The denominator includes questions with no type in both sets; among questions with a type in at least one set the rate is\n"
                f"{100 * a['any_type_differs_among_typed']:.1f}% (released-code thresholds, original grader; {a['questions_with_a_type_in_either_set']} questions) and {100 * b['any_type_differs_among_typed']:.1f}% "
                f"(alternative grader version 1; {b['questions_with_a_type_in_either_set']} questions).\nVersion 1 has not been validated by human review.",
                f"test 650문항. 같은 모델·프롬프트·표집 설정, 난수만 다름. 유형 8개(중복 가능). 두 집합의 유형 집합이 완전히 같지 않으면 바뀐 것으로 센다.\n"
                f"95% 문항 부트스트랩 구간. 분모에는 두 집합 모두에서 유형이 없는 문항도 들어간다. 한 집합에서라도 유형이 붙은 문항만 보면\n"
                f"{100 * a['any_type_differs_among_typed']:.1f}%(공개 코드 기준·원 논문 채점기, {a['questions_with_a_type_in_either_set']}문항), {100 * b['any_type_differs_among_typed']:.1f}%"
                f"(대안 채점기 버전 1, {b['questions_with_a_type_in_either_set']}문항).\n버전 1은 사람 검증을 받지 않았다."))
    save(fig, "n5_type_change_rate")


def fig_selection(t, man):
    V = t["select"]["variants"]["as_is"]
    panels = [("common|graded_orig", "orig", T("Graded with the original grader", "원 논문 채점기로 채점")), ("common|graded_corr", "corr", T("Graded with alternative grader version 1", "대안 채점기 버전 1로 채점"))]
    rows = [("greedy", T("Greedy answer (no selection)", "단일 생성 답변 (선택 없음)"), DARK, None),
            ("random", T("Random candidate (expected value)", "무작위 선택 (기댓값)"), GREY, "hollow"),
            ("majority", T("Majority vote", "다수결"), GREY, None),
            ("probability (answer tokens, gold-blind span)", T("Highest answer-token probability", "답 토큰 확률 최대"), GREY, None),
            ("gold_blind probe, trained on {}", T("Probe, answer-agnostic extraction", "프로브, 정답 정보 없는 추출"), BLUE, None),
            ("original probe, trained on {}", T("Probe, original extraction (needs the gold answer)", "프로브, 원 논문식 추출 (정답 필요)"), ORANGE, None),
            ("oracle", T("Upper bound: any correct candidate", "상한: 정답 후보가 하나라도 있음"), GREY, "hollow")]
    man["n6_answer_selection"] = dict(source="results_t.json :: select/variants/as_is/common|graded_{orig,corr}/methods", panels={})
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.3), sharey=True)
    for ax, (key, lab, ttl) in zip(axes, panels):
        M = V[key]["methods"]
        ks = [r[0].format(lab) for r in rows]
        man["n6_answer_selection"]["panels"][key] = dict(n_questions=V[key]["n_questions"], candidates_per_question_mean=V[key]["candidates_per_question_mean"],
                                                         methods={k: dict(accuracy=M[k]["accuracy"], ci95=M[k]["ci"]) for k in ks})
        hbar(ax, [r[1] for r in rows], [M[k]["accuracy"] for k in ks], [M[k]["ci"] for k in ks], [r[2] for r in rows], [r[3] for r in rows], xlim=(0, 1), pad=0.012)
        ax.set_xlim(0, 1.12); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_title(ttl, fontsize=10.5)
        ax.set_xlabel(T("Accuracy of the selected answer", "고른 답변의 정확도"))
    n = V["common|graded_orig"]
    fig.suptitle(T("Choosing one of the sampled answers per question", "문항마다 반복 생성 답변 중 하나 고르기"), x=0.01, ha="left", fontsize=12, fontweight="bold")
    note(fig, T(f"{n['n_questions']} test questions, first set of 30 sampled answers; candidates = answers for which both extractions find a token (mean {n['candidates_per_question_mean']:.1f} per question), the same for every method.\n"
                "Probes trained on the train split with the labels of the grader used in the panel. Hatched bars are not selection methods: an expected value and an upper bound.\n"
                "The original extraction locates the token with the gold answer, so that probe cannot be used at inference time. Version 1 counts an undetermined answer as wrong and has not been validated by human review.\n"
                "95% question-bootstrap intervals.",
                f"test {n['n_questions']}문항, 30개 반복 생성 답변의 첫 번째 집합. 후보 = 두 추출 방식이 모두 토큰을 찾은 답변(문항당 평균 {n['candidates_per_question_mean']:.1f}개), 모든 방법에 동일.\n"
                "프로브는 그 패널의 채점기 라벨로 train split에서 학습. 빗금 막대는 선택 방법이 아니라 기댓값과 상한이다.\n"
                "원 논문식 추출은 정답으로 토큰 위치를 정하므로 그 프로브는 추론 시 쓸 수 없다. 버전 1은 판정 불가 답변을 오답으로 세며 사람 검증을 받지 않았다.\n"
                "95% 문항 부트스트랩 구간."))
    save(fig, "n6_answer_selection")


# ---------------------------------------------------------------- re-rendered selections (manifest only)
def fig_type_auroc(man):
    M = json.loads((ROOT / "figures" / "viz3_manifest.json").read_text(encoding="utf-8"))["results"]["orig|code"]["reps"]
    conds = [("raw", T("Before removal", "제거 전"), DARK, "o"), ("res_len", T("Length and truncation removed", "길이·잘림 제거"), BLUE, "s"),
             ("res_len_acc", T("Length, truncation and accuracy removed", "길이·잘림·정답률 제거"), ORANGE, "D")]
    ts = TYPES[1:]
    fig, axes = plt.subplots(2, 1, figsize=(11.2, 8.6), sharex=True)
    for ax, rep, ttl in zip(axes, ("R1", "R2"), (T("Question vector = mean of the 30 sampled answers", "문항 벡터 = 30개 반복 생성 답변의 평균"), T("Question vector = the greedy answer", "문항 벡터 = 단일 생성 답변"))):
        for j, t_ in enumerate(ts):
            for k_, (c, lab, col, mk) in enumerate(conds):
                d = M[rep][c]["per_type"][t_]["probe_all_questions"]
                x = j + (k_ - 1) * 0.24
                ax.plot([x, x], d["ci95"], color=col, lw=1.6)
                ax.scatter([x], [d["auc"]], color=col, s=42, marker=mk, zorder=3, label=lab if j == 0 else None)
        ax.axhline(0.5, color=GREY, lw=0.9, ls="--")
        ax.set_ylim(0.2, 1.0); ax.set_ylabel(T("Cross-validated AUROC, 95% interval", "교차검증 AUROC, 95% 구간"))
        ax.grid(axis="y", color="#E6E6E6", lw=0.8); ax.set_axisbelow(True); ax.set_title(ttl, fontsize=10.5)
        ax.text(len(ts) - 0.52, 0.51, T("chance", "우연 수준"), fontsize=8.5, color=GREY, ha="right")
    axes[0].legend(frameon=False, fontsize=9, loc="lower left", ncol=3)
    axes[1].set_xticks(range(len(ts)))
    axes[1].set_xticklabels([NAME[LANG][t_].replace(" (", "\n(") + "\n" + T(f"{M['R1']['raw']['per_type'][t_]['n']} questions", f"{M['R1']['raw']['per_type'][t_]['n']}문항") for t_ in ts], fontsize=9)
    mac = {r: [M[r][c]["multi_label"]["macro_auc"] for c, *_ in conds] for r in ("R1", "R2")}
    man["s6_type_auroc"] = dict(source="figures/viz3_manifest.json :: results/orig|code/reps/{R1,R2}/<condition>/per_type/<type>/probe_all_questions", macro_auc=mac)
    fig.suptitle(T("One linear probe per behaviour type (type vs all other questions)", "행동 유형별 선형 프로브 (해당 유형 대 나머지 전체 문항)"), x=0.01, ha="left", fontsize=12, fontweight="bold")
    note(fig, T(f"Mean over the 7 types: sampled-answer mean {mac['R1'][0]:.3f} → {mac['R1'][1]:.3f} → {mac['R1'][2]:.3f}; greedy answer {mac['R2'][0]:.3f} → {mac['R2'][1]:.3f} → {mac['R2'][2]:.3f}.\n"
                "650 test questions; types from the first set of 30 sampled answers, original grader, thresholds of the released code; a question can have several types. Layer 14, last token of the first line.\n"
                "Removal = linear regression per dimension, coefficients estimated on the training folds only. 'Refuses to answer' (5 questions) is not analysed.\n"
                "Post-hoc exploratory; about 170 comparisons without correction. An interval that includes 0.5 is not evidence of no structure; removal can also remove type-related information.",
                f"7개 유형 평균: 반복 생성 평균 벡터 {mac['R1'][0]:.3f} → {mac['R1'][1]:.3f} → {mac['R1'][2]:.3f}; 단일 생성 벡터 {mac['R2'][0]:.3f} → {mac['R2'][1]:.3f} → {mac['R2'][2]:.3f}.\n"
                "test 650문항. 유형은 30개 반복 생성 답변의 첫 번째 집합, 원 논문 채점기, 공개 코드의 기준. 한 문항이 여러 유형을 가질 수 있다. 층 14, 첫 줄의 마지막 토큰.\n"
                "제거 = 차원별 선형 회귀, 계수는 학습 fold에서만 추정. '답변 거부'(5문항)는 분석하지 않았다.\n"
                "사후 탐색 분석. 약 170개 비교에 보정 없음. 구간이 0.5를 포함해도 구조가 없다는 증거가 아니며, 제거는 유형 관련 정보까지 지울 수 있다."))
    save(fig, "s6_type_probe_auroc")


def fig_type_cosine(man):
    R = json.loads((ROOT / "figures" / "viz3_manifest.json").read_text(encoding="utf-8"))
    order = R["type_order"]; keep = [i for i, t_ in enumerate(order) if t_ != "A"]
    res = R["results"]["orig|code"]; reps = res["reps"]["R1"]
    conds = [("raw", T("Before removal", "제거 전")), ("res_len", T("Length and truncation removed", "길이·잘림 제거")), ("res_len_acc", T("Length, truncation and accuracy removed", "길이·잘림·정답률 제거"))]
    Ms = {c: np.array([[np.nan if v is None else v for v in row] for row in reps[c]["type_by_type_mean_cosine"]], float)[np.ix_(keep, keep)] for c, _ in conds}
    names = [NAME[LANG][order[i]] for i in keep]
    counts = [res["types"].get(order[i], res["no_type"]) for i in keep]
    lim = float(np.nanmax(np.abs(Ms["raw"])))
    man["s5_type_cosine"] = dict(source="figures/viz3_manifest.json :: results/orig|code/reps/R1/<condition>/type_by_type_mean_cosine (type A left out)", colour_limit=lim)
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.6))
    for k_, (ax, (c, ttl)) in enumerate(zip(axes, conds)):
        M = Ms[c]
        im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim)
        for i in range(len(keep)):
            for j in range(len(keep)):
                ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=8, color="white" if abs(M[i, j]) > 0.6 * lim else "black")
        ax.set_xticks(range(len(keep))); ax.set_xticklabels([n_.replace(" (", "\n(") for n_ in names], fontsize=8, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(keep)))
        ax.set_yticklabels([f"{n_} · {m}" for n_, m in zip(names, counts)] if k_ == 0 else [], fontsize=8.5)
        ax.set_title(ttl, fontsize=10.5); ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.012, pad=0.012); cb.set_label(T("Mean cosine similarity", "평균 cosine 유사도"), fontsize=9)
    fig.suptitle(T("Mean cosine similarity between the questions of two behaviour types (diagonal: inside one type)", "두 행동 유형에 속한 문항들 사이의 평균 cosine 유사도 (대각선: 한 유형 내부)"),
                 x=0.01, y=1.0, ha="left", fontsize=12, fontweight="bold")
    note(fig, T("Question vector = mean of the 30 sampled answers (layer 14, last token of the first line), centred on the mean of the 650 questions and scaled to unit length; same colour scale in the three panels.\n"
                "Number after a type = questions. Types from the original grader, thresholds of the released code; a question can have several types. 'Refuses to answer' (5 questions) is left out.\n"
                "Post-hoc exploratory. Removal = linear regression per dimension with coefficients from the other folds; it can also remove type-related information.",
                "문항 벡터 = 30개 반복 생성 답변의 평균(층 14, 첫 줄의 마지막 토큰). 650문항 평균으로 중심화한 뒤 단위 길이로 정규화. 세 패널의 색 척도는 같다.\n"
                "유형 이름 뒤의 숫자 = 문항 수. 유형은 원 논문 채점기, 공개 코드의 기준. 한 문항이 여러 유형을 가질 수 있다. '답변 거부'(5문항)는 제외.\n"
                "사후 탐색 분석. 제거 = 차원별 선형 회귀(다른 fold의 계수). 제거는 유형 관련 정보까지 지울 수 있다."), layout=False, gap=0.06)
    save(fig, "s5_type_cosine")


# ---------------------------------------------------------------- re-rendered selections (stored vectors)
def vector_figs(gdir, sdir, ex, man):
    """Returns closures drawing the four vector figures; the projections are computed once."""
    from scipy.stats import spearmanr
    import analyze_ext as AX
    import analyze_x as X
    import analyze_bpr as B
    import analyze_u as U
    import make_viz as MV
    g_recs, s_recs = X.load_recs(gdir, "greedy"), X.load_recs(sdir, "s1")
    AX.annotate(g_recs, False); AX.annotate(s_recs, True)
    from grade_g2 import grade as grade2
    for r_ in s_recs:
        for s_ in r_["samples"]:
            s_["G2"] = grade2(s_["text"], r_["question"], r_["label"], s_["hit_max"])[0]
    n = len(s_recs)
    Gr, Sr = U.load_reps(ex, 1, 14, n)
    ok = ~np.isnan(Sr[:, :, 0].astype(np.float32))
    V = np.array([Sr[q][ok[q]].astype(np.float32).mean(0) for q in range(n)])
    g = MV.groups_of(B.type_matrix(s_recs, "code", "correct"))
    Vc = V - V.mean(0)
    _, Sv, Vt = np.linalg.svd(Vc, full_matrices=False)
    evr = Sv ** 2 / (Sv ** 2).sum()
    P = Vc @ Vt[:2].T
    trunc = np.array([np.mean([s["hit_max"] for s in r["samples"]]) for r in s_recs])
    acc = np.array([np.mean([s["correct"] for s in r["samples"]]) for r in s_recs])
    rho = {k: [float(spearmanr(P[:, a], v)[0]) for a in (0, 1)] for k, v in (("truncation", trunc), ("accuracy", acc))}
    man["s3_s4_pca"] = dict(source="stored vectors (refwd_s1, last token of the first line, layer 14); same projection as figures/fig_viz_pca_types.png", explained_variance=[float(evr[0]), float(evr[1])],
                            spearman_pc1_pc2=rho, groups={k: int((g == k).sum()) for k in MV.COL})
    assert round(rho["truncation"][0], 2) == 0.89
    GC = {"no type": "#C4C4C4", "B1": "#0072B2", "B2": "#56B4E9", "C1/C2": "#D55E00", "D": "#009E73", "E1/E2": "#CC79A7", "A": "#000000"}

    def pca_types():
        fig, ax = plt.subplots(figsize=(8.8, 5.6))
        for k in ("no type", "B1", "B2", "C1/C2", "D", "E1/E2", "A"):
            m = g == k
            ax.scatter(P[m, 0], P[m, 1], s=17, color=GC[k], alpha=0.9, edgecolors="white", linewidths=0.35, label=f"{NAME[LANG][k]} · {int(m.sum())}")
        ax.set_xlabel(T(f"Principal component 1 ({evr[0]:.1%} of the variance)", f"제1주성분 (분산의 {evr[0]:.1%})")); ax.set_ylabel(T(f"Principal component 2 ({evr[1]:.1%})", f"제2주성분 ({evr[1]:.1%})"))
        ax.legend(frameon=False, fontsize=8.8, loc="upper left", bbox_to_anchor=(1.01, 1.0), title=T("Behaviour type · questions", "행동 유형 · 문항 수"), title_fontsize=9)
        ax.set_title(T("Question vectors by behaviour type (PCA)", "행동 유형별 문항 벡터 (PCA)"))
        note(fig, T("One point per test question (650). Vector = mean of its 30 sampled answers, layer 14, last token of the first line. Types: original grader, thresholds of the released code.\n"
                    "For this picture each question is put into one group (a question with several types is shown once; the two 'consistently incorrect' and the two 'many answers' types are merged).\n"
                    "Exploratory picture. The first axis follows the share of answers cut at the 100-token limit (Spearman +0.89), not the type: see the next figure.",
                    "점 하나가 test 문항 하나(650개). 벡터 = 그 문항의 30개 반복 생성 답변 평균, 층 14, 첫 줄의 마지막 토큰. 유형: 원 논문 채점기, 공개 코드의 기준.\n"
                    "이 그림에서는 문항을 한 묶음에만 넣었다(유형이 여러 개인 문항도 한 번만 표시; '일관된 오답' 두 유형과 '여러 답' 두 유형은 합침).\n"
                    "탐색용 그림. 첫 축은 유형이 아니라 100토큰 한도에서 잘린 답변의 비율을 따른다(Spearman +0.89). 다음 그림 참조."))
        save(fig, "s3_pca_by_type")

    def continuous():
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))
        for ax, v, k, ttl, cl in zip(axes, (trunc, acc), ("truncation", "accuracy"),
                                     (T("Share of the 30 answers cut at the 100-token limit", "30개 답변 중 100토큰 한도에서 잘린 비율"), T("Share of the 30 answers graded correct (original grader)", "30개 답변 중 정답 처리된 비율 (원 논문 채점기)")),
                                     (T("share cut", "잘린 비율"), T("share correct", "정답 비율"))):
            o = np.argsort(v)
            sc = ax.scatter(P[o, 0], P[o, 1], c=v[o], cmap="viridis", s=17, edgecolors="white", linewidths=0.3, vmin=0, vmax=1)
            cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02); cb.set_label(cl, fontsize=9)
            ax.set_title(ttl, fontsize=10.5)
            ax.text(0.02, 0.03, T(f"Spearman with component 1: {rho[k][0]:+.2f}\nwith component 2: {rho[k][1]:+.2f}", f"제1주성분과의 Spearman: {rho[k][0]:+.2f}\n제2주성분과: {rho[k][1]:+.2f}"),
                    transform=ax.transAxes, fontsize=9.5, va="bottom", bbox=dict(facecolor="white", edgecolor="#CCCCCC", boxstyle="round,pad=0.35"))
            ax.set_xlabel(T(f"Principal component 1 ({evr[0]:.1%} of the variance)", f"제1주성분 (분산의 {evr[0]:.1%})"))
        axes[0].set_ylabel(T(f"Principal component 2 ({evr[1]:.1%})", f"제2주성분 ({evr[1]:.1%})"))
        fig.suptitle(T("The same projection, coloured by two properties of the answers", "같은 투영을 답변의 두 가지 성질로 칠하기"), x=0.01, ha="left", fontsize=12, fontweight="bold")
        note(fig, T("Same points and axes as the figure by behaviour type: one point per test question, vector = mean of its 30 sampled answers (layer 14, last token of the first line).\n"
                    "Exploratory, descriptive. A correlation with the axis does not show that the axis encodes truncation rather than something that goes with it.",
                    "유형별 그림과 같은 점, 같은 축. 점 하나가 test 문항 하나, 벡터 = 30개 반복 생성 답변의 평균(층 14, 첫 줄의 마지막 토큰).\n"
                    "탐색·기술 분석. 축과의 상관은 그 축이 잘림 자체를 담는다는 뜻이 아니다(잘림과 함께 움직이는 다른 것일 수 있다)."))
        save(fig, "s4_pca_truncation_accuracy")

    markers = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h"]

    def one_question(ax, q, key, strs_len=18):
        okq = ok[q]
        Aq = Sr[q][okq].astype(np.float32); c0 = Aq.mean(0)
        _, sv, vt = np.linalg.svd(Aq - c0, full_matrices=False)
        Pq = (Aq - c0) @ vt[:2].T
        Sq = [s for s, o in zip(s_recs[q]["samples"], okq) if o]
        strs = [str(s["exact_u"]).strip()[:strs_len] for s in Sq]
        top = [k for k, _ in Counter(strs).most_common(len(markers) - 1)]
        hs = []
        for j, stg in enumerate(top + ["other"]):
            m = np.array([(x == stg) if stg != "other" else (x not in top) for x in strs])
            if not m.any():
                continue
            cols = [GREY if s[key] is None else (BLUE if s[key] else ORANGE) for s, mm in zip(Sq, m) if mm]
            ax.scatter(Pq[m, 0], Pq[m, 1], marker=markers[j], s=46, c=cols, alpha=0.92, edgecolors="white", linewidths=0.4)
            hs.append(Line2D([], [], marker=markers[j], ls="", color="#555555", ms=6.5, label=f"{stg if stg != 'other' else T('other', '기타')} ({int(m.sum())})"))
        ev = sv[:2] ** 2 / (sv ** 2).sum()
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(T(f"Component 1 of this question ({ev[0]:.0%})", f"이 문항의 제1주성분 ({ev[0]:.0%})"), fontsize=9); ax.set_ylabel(T(f"Component 2 ({ev[1]:.0%})", f"제2주성분 ({ev[1]:.0%})"), fontsize=9)
        return hs, Sq, (Gr[q] - c0) @ vt[:2].T

    colour_legend = lambda: [Patch(color=BLUE, label=T("graded correct", "정답 처리")), Patch(color=ORANGE, label=T("graded wrong", "오답 처리")), Patch(color=GREY, label=T("undetermined", "판정 불가"))]

    def gradings(second="corr"):
        v2 = second == "G2"
        fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.6))
        info = {}
        for row, qid in enumerate((36, 7)):
            q = next(i for i, r in enumerate(s_recs) if r["qid"] == qid)
            r = s_recs[q]
            for col, (key, ttl) in enumerate((("correct", T("Original grader: the gold string occurs anywhere in the answer", "원 논문 채점기: 답변 어디든 정답 문자열이 있으면 정답")),
                                              (second, T("Alternative grader version 2: the number of the concluding statement, whole answer", "대안 채점기 버전 2: 답변 전체에서 결론 문장의 숫자") if v2 else
                                               T("Alternative grader version 1: the final number of the first line equals gold", "대안 채점기 버전 1: 첫 줄의 최종 숫자가 정답과 같으면 정답")))):
                ax = axes[row, col]
                hs, Sq, _ = one_question(ax, q, key)
                nc = sum(s[key] == 1 for s in Sq)
                nu = sum(s[key] is None for s in Sq)
                ax.set_title(T(f"Question {'A' if row == 0 else 'B'} (gold {r['label']:g}) · {ttl}\n{nc} of {len(Sq)} answers graded correct" + (f", {nu} undetermined" if nu else ""), f"문항 {'가' if row == 0 else '나'} (정답 {r['label']:g}) · {ttl}\n{len(Sq)}개 답변 중 {nc}개 정답 처리" + (f", {nu}개 판정 보류" if nu else "")), fontsize=9.6)
                info.setdefault(str(qid), dict(gold=r["label"], question=r["question"].strip(), answers=len(Sq)))[key] = int(nc)
                info[str(qid)][key + "_undetermined"] = int(nu)
                if col == 1:
                    ax.legend(handles=hs, frameon=False, fontsize=8.3, title=T("Extracted answer (count)", "추출된 답 (개수)"), title_fontsize=8.6, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        man["s1b_gradings_version2" if v2 else "s1_gradings"] = dict(source="stored answers and vectors of test questions with qid 36 and 7 (first set of sampled answers); same projection as figures/fig_viz2_q36_q7_gradings.png", questions=info)
        fig.legend(handles=colour_legend(), frameon=False, fontsize=9.5, ncol=3, loc="upper right", bbox_to_anchor=(0.99, 0.985))
        fig.suptitle(T("The same 30 answers under two graders", "같은 30개 답변을 두 채점기로 채점"), x=0.01, ha="left", fontsize=12.5, fontweight="bold")
        a, b = info["36"], info["7"]
        note(fig, T(f"Question A: “{a['question']}”\nQuestion B: “{b['question']}”\n"
                    "Each point is one sampled answer (vector at layer 14, last token of the first line), projected on the first two principal components of that question's own answers; left and right panels share the projection.\n"
                    "Marker = answer string found without the gold answer. In question A the original grader accepts answers that conclude with another number (the text contains 45 / 5 = 9 on the way).\n"
                    + ("In question B version 2 reads the whole answer; answers cut at the 100-token limit before a concluding statement are left undetermined (grey). Version 2 has not been validated by human review. "
                     "Neither grader is treated as ground truth. Two questions chosen as illustrations." if v2 else
                     "In question B version 1 reads the first line only and rejects answers that reach 150 on a later line. Neither grader is treated as ground truth. Two questions chosen as illustrations."),
                    f"문항 가: “{a['question']}”\n문항 나: “{b['question']}”\n"
                    "점 하나가 반복 생성 답변 하나(층 14, 첫 줄의 마지막 토큰 벡터). 그 문항 자신의 답변들로 구한 주성분 두 개에 투영했고, 좌우 패널의 투영은 같다.\n"
                    "표식 = 정답을 보지 않고 추출한 답 문자열. 문항 가에서 원 논문 채점기는 다른 숫자로 결론 낸 답변도 정답 처리한다(풀이 도중 45 / 5 = 9가 나오기 때문).\n"
                    + ("문항 나에서 버전 2는 답변 전체를 읽는다. 결론 문장이 나오기 전에 100토큰 한도에서 잘린 답변은 판정 보류(회색)로 둔다. 버전 2는 사람 검증을 받지 않았다. "
                     "어느 채점기도 정답 기준으로 취급하지 않는다. 두 문항은 예시로 고른 것이다." if v2 else
                     "문항 나에서 버전 1은 첫 줄만 읽어, 뒤 줄에서 150에 도달한 답변을 오답 처리한다. 어느 채점기도 정답 기준으로 취급하지 않는다. 두 문항은 예시로 고른 것이다.")))
        save(fig, "s1b_two_graders_version2" if v2 else "s1_two_graders_same_answers")

    def single():
        picks = [("C1/C2", 495), ("C1/C2", 378), ("E1/E2", 220), ("E1/E2", 165)]
        fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4))
        info = []
        for ax, (grp, qid) in zip(axes.T.ravel(), picks):
            q = next(i for i, r in enumerate(s_recs) if r["qid"] == qid)
            r = s_recs[q]
            hs, Sq, pg = one_question(ax, q, "correct", 16)
            ax.scatter([0], [0], marker="+", s=190, c="black", linewidths=1.8)
            ax.scatter([pg[0]], [pg[1]], marker="*", s=230, facecolors="none", edgecolors="black", linewidths=1.3)
            hs += [Line2D([], [], marker="+", ls="", color="black", ms=10, mew=1.8, label=T("mean of the sampled answers", "반복 생성 답변의 평균")),
                   Line2D([], [], marker="*", ls="", markerfacecolor="none", color="black", ms=12, label=T("greedy answer", "단일 생성 답변"))]
            ax.legend(handles=hs, frameon=False, fontsize=8.2, title=T("Extracted answer (count)", "추출된 답 (개수)"), title_fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
            typ = NAME[LANG]["C1" if grp == "C1/C2" else "E1"]
            ax.set_title(T(f"{typ}\ngold {r['label']:g}; {sum(s['correct'] for s in Sq)} of {len(Sq)} answers graded correct", f"{typ}\n정답 {r['label']:g}; {len(Sq)}개 답변 중 {sum(s['correct'] for s in Sq)}개 정답 처리"), fontsize=9.8)
            info.append(dict(qid=qid, gold=r["label"], answers=len(Sq)))
        man["s2_single_questions"] = dict(source="stored answers and vectors; the two 'consistently incorrect' and the two 'many answers' questions of figures/fig_viz_single_questions.png (drawn there with numpy default_rng(0))", questions=info)
        fig.legend(handles=colour_legend()[:2], frameon=False, fontsize=9.5, ncol=2, loc="upper right", bbox_to_anchor=(0.99, 0.985))
        fig.suptitle(T("The 30 sampled answers of single questions", "문항 하나의 30개 반복 생성 답변"), x=0.01, ha="left", fontsize=12.5, fontweight="bold")
        note(fig, T("Each panel is one test question; each point one sampled answer (layer 14, last token of the first line). Colour: original grader. Marker: answer string found without the gold answer.\n"
                    "LIMIT: every panel has its own principal components, computed from that question's 30 answers only. Axes, directions and distances cannot be compared between panels,\n"
                    "and the tick values are omitted for that reason. Four questions drawn at random (seed 0) from their type; they are examples, not a representative sample.",
                    "패널 하나가 test 문항 하나, 점 하나가 반복 생성 답변 하나(층 14, 첫 줄의 마지막 토큰). 색: 원 논문 채점기. 표식: 정답을 보지 않고 추출한 답 문자열.\n"
                    "한계: 패널마다 그 문항의 30개 답변만으로 구한 서로 다른 주성분을 쓴다. 패널 사이에서 축, 방향, 거리를 비교할 수 없으며,\n"
                    "그래서 눈금 값을 표시하지 않았다. 네 문항은 유형 안에서 무작위(seed 0)로 뽑은 예시이며 대표 표본이 아니다."))
        save(fig, "s2_single_questions")

    return s_recs, [pca_types, continuous, gradings, lambda: gradings("G2"), single]


def main():
    gdir, sdir, ex = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    t = json.loads((SUM / "20261207_035918_extra__results_t.json").read_text(encoding="utf-8"))
    man = {}
    s_recs, vec = vector_figs(gdir, sdir, ex, man)
    for lang in ("en", "ko"):
        setup(lang)
        fig_headline(t, man); fig_2x2(t, man); fig_digits(s_recs, man); fig_independent(t, man); fig_type_change(man); fig_selection(t, man)
        fig_type_auroc(man); fig_type_cosine(man)
        for f in vec:
            f()
    (OUT / "blog_figs_manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print("wrote", len(list((OUT / "en").glob("*.png"))), "+", len(list((OUT / "ko").glob("*.png"))), "figures")


if __name__ == "__main__":
    main()
