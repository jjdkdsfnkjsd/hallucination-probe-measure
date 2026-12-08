#!/usr/bin/env python
"""Writes BPR_EXPLORATORY.md from results_bpr.json and results_rsa.json (tables only) plus bpr_notes.md (hand-written reading).

  python make_bpr.py results/<s1>/out
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
TYPES = ["A", "B1", "B2", "C1", "C2", "D", "E1", "E2"]
SUBS = ["B2_vs_B1|greedy_correct", "C2_vs_C1|greedy_wrong", "E_vs_C", "E_vs_C|never_correct", "E_vs_C|sometimes_correct"]
SUB_KO = {"B2_vs_B1|greedy_correct": "B2 대 B1 (greedy 정답 문항만, 양성 = B2)", "C2_vs_C1|greedy_wrong": "C2 대 C1 (greedy 오답 문항만, 양성 = C2)",
          "E_vs_C": "창의(E1∪E2) 대 뚝심(C1∪C2), 양성 = 창의", "E_vs_C|never_correct": "창의 대 뚝심, 정답 0회 문항만",
          "E_vs_C|sometimes_correct": "창의 대 뚝심, 정답 1회 이상 문항만"}
LS = ["orig|code", "corr|code", "orig|paper", "corr|paper"]
LS_KO = {"orig|code": "원 판정 · 코드 정의", "corr|code": "수정 판정 · 코드 정의", "orig|paper": "원 판정 · 논문 문구", "corr|paper": "수정 판정 · 논문 문구"}
COL_KO = {"ps_cen": "P_S", "pg_cen": "P_G", "lr": "LR 프로브", "ps_raw": "P_S raw", "pg_raw": "P_G raw", "ps_all_cen": "P_S (가용 전부)",
          "pg_all_cen": "P_G (가용 전부)", "ps30_cen": "P_S (M1-30)", "ps2_D": "M2 정답 성분", "ps2_E": "M2 오답 성분", "ps2_comb": "M2 결합",
          "base_tok": "토큰 확률", "base_str": "답 문자열", "base_cprobe": "정오답 프로브", "orc_greedy_correct": "greedy 정오답 (oracle)",
          "orc_d": "S1 정답률 d (oracle)"}


def f(x, nd=3):
    return "–" if x is None or x != x else f"{x:.{nd}f}"


def ci(c):
    return "–" if c is None or c[0] != c[0] else f"[{c[0]:.3f}, {c[1]:.3f}]"


def sgn(x):
    return "–" if x is None or x != x else f"{x:+.3f}"


def cell(c, k, with_ci=True):
    if k not in c:
        return "–"
    return f"{f(c[k]['auc'])} {ci(c[k]['ci'])}" if with_ci else f(c[k]["auc"])


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def diff(r, a, b):
    return next((d for d in r.get("diffs", []) if d["a"] == a and d["b"] == b), None)


def dcell(d):
    return "–" if d is None else f"{sgn(d['diff'])} {ci(d['ci'])}"


def pfmt(p):
    return "–" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")


def flag(r):
    return "" if r.get("sufficient") else " ⚠불충분"


def main():
    sdir = Path(sys.argv[1])
    R = json.loads((sdir / "results_bpr.json").read_text(encoding="utf-8"))
    S = json.loads((sdir / "results_rsa.json").read_text(encoding="utf-8")) if (sdir / "results_rsa.json").exists() else None
    au, un, pr, ne, ge = R["audit"], R["unit"], R["proto"], R.get("nested", {}), R.get("geom", {})
    o = []
    w = o.append
    w("# BPR (Behavioral Prototype Reconstruction) — 탐색적 분석 결과\n")
    w("이 문서는 `make_bpr.py`가 `results_bpr.json`, `results_rsa.json`에서 만든다. 표의 수치는 전부 그 파일에 있다. "
      "**탐색적 분석**이다: S1 결과를 본 뒤에 제안되었고 사전등록에 속하지 않는다. `FINDINGS.md`의 사전등록 결과와 섞지 않는다. "
      "분석 규칙은 결과를 보기 전에 `BPR_PLAN.md`에 고정했다(커밋 `2c7588c`, RSA는 `162aefd`·`ecb0405`). "
      "다중 비교가 많고 유형당 문항 수가 적다. AUROC 옆의 대괄호는 문항 bootstrap 95% 구간이다.\n")
    w("용어: **P_S** = Sampling 답 벡터 평균으로 만든 유형 대표 벡터 분류기, **P_G** = greedy 벡터로 만든 유형 대표 벡터 분류기, "
      "**LR 프로브** = greedy 벡터에 학습한 로지스틱 회귀(이번에 test 650문항 5-fold 안에서 새로 학습한 것. 원 논문의 유형 프로브를 그대로 재현한 것이 아니다). "
      "세 방법 모두 평가 문항에서는 greedy 벡터만 쓴다. 층 14, gold-blind 위치. 점수 = cos(X, 양성 대표) − cos(X, 음성 대표), training 문항 greedy 평균으로 중심화.\n")

    # ------------------------------------------------ 1 audit
    w("## 1. 데이터 점검\n")
    ch = au["checks"]
    w(f"- 저장된 S1 층: {au['stored_layers']}. greedy 벡터가 있는 문항 {ch['greedy_with_vector']} / {au['n_questions']} (평가 집합).")
    w(f"- 위치가 없는 답의 저장 벡터는 전부 0 (첫 chunk {ch['rows_without_position_in_first_chunk']}개 중 {ch['of_which_stored_vector_is_all_zero_or_nan']}개). 계산에서 제외했다. 0 벡터로 대체한 것은 없다.\n")
    rows = []
    for lab, name in (("correct", "원 판정"), ("corr", "수정 판정")):
        for b, bn in (("D", "정답"), ("E", "오답"), ("F", "거부"), ("U", "판정 불가")):
            t = au["by_behaviour"][lab][b]
            if t["n"]:
                rows.append([name, bn, f"{t['n']:,}", f"{t['share']:.1%}", f"{t['with_vector']:,}", f"{t['vector_rate']:.1%}", f"{t['hit_max']:.1%}"])
    w(table(["판정", "행동", "S1 답", "비율", "벡터 있음", "벡터 비율", "길이 상한에서 잘림"], rows))
    w("**거부(F) 답은 벡터가 0개다.** 추출기가 `NO ANSWER`를 내면 exact-answer 위치가 없다. F 대표 벡터, D–F·E–F 거리, A형 분석은 저장된 데이터로 불가능하다.\n")
    w("유형별 문항 수 (전체 / greedy 벡터 있음 / 그중 greedy 정답 / S1 벡터 비율):\n")
    rows = []
    for t in TYPES + ["none"]:
        r = [t if t != "none" else "유형 없음"]
        for ls in ("correct|code", "corr|code", "correct|paper", "corr|paper"):
            x = au["types"][ls]["rows"][t]
            r.append(f"{x['n']} / {x['greedy_vector']}" + (f" / {x['greedy_vector_and_correct']} / {x['s1_vector_rate']:.0%}" if t != "none" and x["n"] else ""))
        rows.append(r)
    w(table(["유형"] + [LS_KO[k] for k in LS[:1] + LS[1:2] + LS[2:]], rows))
    w("유형이 하나도 붙지 않는 문항이 많다. 유형 정의가 \"오답이면서 추출이 유효한 답\"만 세기 때문이다. 한 문항의 유형 수 분포: "
      + "; ".join(f"{LS_KO[a]}: " + ", ".join(f"{k}개 {v}" for k, v in au["types"][b]["n_types_per_question"].items() if v)
                  for a, b in zip(LS, ("correct|code", "corr|code", "correct|paper", "corr|paper"))) + ".\n")

    # ------------------------------------------------ 2 unit
    w("## 2. 수식 검증 (M0 = M1)\n")
    w(f"벡터가 있는 답 기준 비율로 가중한 행동별 평균의 합(M1)과 전체 평균(M0)의 최대 절대 오차: 원 판정 {un['max_abs_error_M0_vs_M1']['correct']:.1e}, "
      f"수정 판정 {un['max_abs_error_M0_vs_M1']['corr']:.1e} (전 문항 {un['questions_with_s1_vector']}개 × 6개 층, 벡터 성분 최대 절대값 {un['max_abs_component_of_question_vectors']:.2f}, 허용 1e-3). "
      "두 방법은 같은 벡터다. 따라서 \"행동별 가중 평균\"은 전체 평균과 다른 정보를 주지 않는다.\n")
    w(f"M1-30(30개 답 전체 기준 비율로 가중, 민감도): 비율이 0보다 큰 행동에 벡터가 없어 제외한 문항 원 판정 {un['m1_30_excluded']['correct']}, 수정 판정 {un['m1_30_excluded']['corr']}. "
      f"M0와의 최대 절대 차이 {un['m1_30_max_abs_difference_from_M0']['correct']:.3f}, {un['m1_30_max_abs_difference_from_M0']['corr']:.3f}.\n")

    # ------------------------------------------------ 3 main
    w("## 3. 유형 예측 (층 14 고정)\n")
    for ls in LS:
        w(f"### {LS_KO[ls]}\n")
        rows = []
        holm = pr[ls].get("holm_ps_minus_pg", {})
        for t in TYPES:
            r = pr[ls][t]
            if "cols" not in r:
                rows.append([t + flag(r), f"{r['n_pos']} / {r['n_neg']}"] + ["–"] * 8)
                continue
            c = r["cols"]
            d = diff(r, "ps_cen", "pg_cen")
            b = r.get("best_greedy_only_baseline")
            rows.append([t + flag(r), f"{r['n_pos']} / {r['n_neg']}", cell(c, "ps_cen"), cell(c, "pg_cen"), cell(c, "lr"),
                         f"{f(c[b]['auc'])} ({COL_KO[b]})" if b else "–", cell(c, "orc_greedy_correct", False), cell(c, "orc_d", False),
                         dcell(d), f"{pfmt(d['p']) if d else '–'} / {pfmt(holm.get('holm', {}).get(t))}"])
        w(table(["유형", "양성 / 음성", "P_S", "P_G", "LR 프로브", "greedy 전용 baseline 최고", "greedy 정오답 (oracle)", "S1 정답률 d (oracle)", "P_S − P_G", "p / Holm p"], rows))
        rows = []
        for t in TYPES:
            r = pr[ls][t]
            if "cols" not in r:
                continue
            p = r["perm"]
            rows.append([t + flag(r), dcell(diff(r, "ps_cen", "lr")), dcell(diff(r, "pg_cen", "lr")),
                         dcell(diff(r, "ps_cen", r.get("best_greedy_only_baseline"))), dcell(diff(r, "lr", r.get("best_greedy_only_baseline"))),
                         f"{f(p['ps_cen']['null_q975'])} / {pfmt(p['ps_cen']['p'])}", f"{f(p['pg_cen']['null_q975'])} / {pfmt(p['pg_cen']['p'])}",
                         f"{f(r['cols']['ps_cen']['auprc'])} / {f(r['cols']['pg_cen']['auprc'])} / {f(r['cols']['lr']['auprc'])} (기저율 {r['n_pos'] / (r['n_pos'] + r['n_neg']):.3f})"])
        w(table(["유형", "P_S − LR", "P_G − LR", "P_S − baseline 최고", "LR − baseline 최고", "P_S 라벨 섞기: null 97.5% / p", "P_G 라벨 섞기: null 97.5% / p", "AUPRC P_S / P_G / LR"], rows))
        if ls.endswith("code"):
            rows = []
            for t in TYPES:
                r = pr[ls][t]
                if "cols" not in r:
                    continue
                c = r["cols"]
                rows.append([t + flag(r)] + [cell(c, k, False) for k in ("ps_raw", "pg_raw", "ps_all_cen", "pg_all_cen", "ps30_cen", "ps2_D", "ps2_E", "ps2_comb")]
                            + [dcell(diff(r, "ps2_comb", "ps_cen")), cell(c, "base_tok", False), cell(c, "base_str", False), cell(c, "base_cprobe", False)])
            w("변형과 baseline (AUROC 점 추정):\n")
            w(table(["유형", "P_S raw", "P_G raw", "P_S 가용 전부", "P_G 가용 전부", "P_S M1-30", "M2 정답 성분", "M2 오답 성분", "M2 결합", "M2 결합 − P_S", "토큰 확률", "답 문자열", "정오답 프로브"], rows))

    # ------------------------------------------------ 4 directions
    w("## 4. 방향 비교 (층 14, 같은 training fold)\n")
    w("LR 가중치 w, P_S 대비 방향(양성 대표 − 음성 대표), P_G 대비 방향 사이의 cosine. 5개 fold 평균 (최소–최대). 4096차원에서 무작위 두 방향의 |cos| 기대 크기는 약 0.016이다.\n")
    for ls in LS[:2]:
        rows = []
        for t in TYPES + SUBS:
            r = pr[ls][t]
            if "direction_cosine" not in r:
                continue
            d = r["direction_cosine"]
            rows.append([(SUB_KO.get(t, t)) + flag(r)] + [f"{f(d['mean'][k])} ({f(d['min'][k])}–{f(d['max'][k])})" for k in ("lr_vs_ps", "lr_vs_pg", "ps_vs_pg")])
        w(f"**{LS_KO[ls]}**\n")
        w(table(["과제", "LR ~ P_S", "LR ~ P_G", "P_S ~ P_G"], rows))

    # ------------------------------------------------ 5 controls
    w("## 5. 세부 유형 통제\n")
    w("### 5.1 정오답 상태를 고정한 세부 비교\n")
    w("대표 벡터와 프로브 모두 해당 조건의 training 문항만으로 만든다.\n")
    for ls in LS:
        rows = []
        for t in SUBS:
            r = pr[ls][t]
            if "cols" not in r:
                rows.append([SUB_KO[t] + flag(r), f"{r['n_pos']} / {r['n_neg']}"] + [r.get("skipped", "–")] + ["–"] * 6)
                continue
            c = r["cols"]
            b = r.get("best_greedy_only_baseline")
            rows.append([SUB_KO[t] + flag(r), f"{r['n_pos']} / {r['n_neg']}", cell(c, "ps_cen"), cell(c, "pg_cen"), cell(c, "lr"),
                         f"{f(c[b]['auc'])} {ci(c[b]['ci'])} ({COL_KO[b]})" if b else "–", dcell(diff(r, "ps_cen", "pg_cen")),
                         f"{pfmt(r['perm']['ps_cen']['p'])} / {pfmt(r['perm']['pg_cen']['p'])}", cell(c, "orc_d", False)])
        w(f"**{LS_KO[ls]}**\n")
        w(table(["비교", "양성 / 음성", "P_S", "P_G", "LR 프로브", "greedy 전용 baseline 최고", "P_S − P_G", "라벨 섞기 p (P_S / P_G)", "S1 정답률 d (oracle)"], rows))
    w("B1/B2와 C1/C2는 정의가 S1 정답 횟수 그 자체다(B1은 30회 전부 정답, C1은 정답 0회). S1 정답률 d를 통제하면 구분 자체가 사라지므로 이 비교에는 d 통제를 적용하지 않았다. d(oracle) 열은 추론 시 쓸 수 없는 값이고 참고용이다.\n")
    w("### 5.2 greedy 정오답을 고정한 유형별 AUROC\n")
    w("전체 문항으로 만든 점수를 greedy 정답 문항 안, 오답 문항 안에서 따로 평가했다.\n")
    for ls in LS[:2]:
        rows = []
        for t in TYPES:
            r = pr[ls][t]
            for sname, sk in (("greedy_correct", "정답"), ("greedy_wrong", "오답")):
                e = r.get("by_greedy_correctness", {}).get(sname)
                if not e or "cols" not in e or not e["cols"]:
                    continue
                c = e["cols"]
                rows.append([t, sk + ("" if e["sufficient"] else " ⚠불충분"), f"{e['n_pos']} / {e['n_neg']}"] + [cell(c, k) for k in ("ps_cen", "pg_cen", "lr")]
                            + [cell(c, k, False) for k in ("base_tok", "base_str", "base_cprobe")])
        w(f"**{LS_KO[ls]}**\n")
        w(table(["유형", "greedy", "양성 / 음성", "P_S", "P_G", "LR 프로브", "토큰 확률", "답 문자열", "정오답 프로브"], rows))
    w("### 5.3 greedy 전용 baseline 위의 추가 예측력\n")
    w("base = 토큰 확률 3종 + 답 문자열 특징 7종의 LR. base + 방법 점수와 비교했다(training 문항의 방법 점수는 training 안의 out-of-fold). oracle base는 greedy 정오답을 추가한 것이다.\n")
    for ls in LS[:2]:
        rows = []
        for t in TYPES + SUBS:
            r = pr[ls][t]
            a = r.get("added_value", {})
            if "cols" not in a or not a["cols"]:
                continue
            c = a["cols"]
            dd = {(d["a"], d["b"]): d for d in a["diffs"]}
            rows.append([SUB_KO.get(t, t) + flag(r), f(c["base"]["auc"])] + [dcell(dd.get((f"base+{m}", "base"))) for m in ("ps", "pg", "lr")]
                        + [f(c["obase"]["auc"])] + [dcell(dd.get((f"obase+{m}", "obase"))) for m in ("ps", "pg", "lr")])
        w(f"**{LS_KO[ls]}**\n")
        w(table(["과제", "base", "+P_S", "+P_G", "+LR", "oracle base", "+P_S", "+P_G", "+LR"], rows))

    # ------------------------------------------------ 6 nested
    if ne:
        w("## 6. 층을 training fold 안에서 고른 경우 (nested)\n")
        w("층 {12, 13, 14, 15, 16, 30} 중 outer training fold 안의 3-fold AUROC가 가장 높은 층을 방법·유형별로 골랐다. 코드 정의 라벨 세트만.\n")
        for ls in LS[:2]:
            rows = []
            for t, r in ne.get(ls, {}).items():
                if "cols" not in r:
                    continue
                c = r["cols"]
                dd = {(d["a"], d["b"]): d for d in r["diffs"]}
                rows.append([SUB_KO.get(t, t), f"{r['n_pos']} / {r['n_neg']}", cell(c, "ps"), cell(c, "pg"), cell(c, "lr"), dcell(dd.get(("ps", "pg"))), dcell(dd.get(("ps", "lr"))),
                             " / ".join(",".join(str(x) for x in r["chosen_layers"][m]) for m in ("ps", "pg", "lr"))])
            w(f"**{LS_KO[ls]}**\n")
            w(table(["과제", "양성 / 음성", "P_S", "P_G", "LR 프로브", "P_S − P_G", "P_S − LR", "고른 층 (P_S / P_G / LR, fold 순)"], rows))

    # ------------------------------------------------ 7 geometry
    if ge:
        w("## 7. 분포 구조 (M3, 기술 분석)\n")
        w("층 14. **평가 문항 자신의 Sampling 벡터를 쓰는 기술 분석이다. greedy 전용 예측 성능이 아니다.** cosine 거리 = 1 − cosine. "
          "\"중심화\"는 층 14의 유효 S1 벡터 전체 평균을 뺀 것이다. 표의 값은 문항 중앙값 [사분위] (n).\n")
        show = [("pair_all|cen", "전체 답 사이 거리 (중심화)"), ("pair_D|cen|{L}", "정답 답 사이 거리"), ("pair_E|cen|{L}", "오답 답 사이 거리"),
                ("meanD_to_meanE|cen|{L}", "정답 평균–오답 평균 거리"), ("greedy_to_mean|cen", "greedy–Sampling 평균 거리"),
                ("greedy_to_samples|cen", "greedy–각 Sampling 답 평균 거리"), ("greedy_to_meanD|cen|{L}", "greedy–정답 평균"), ("greedy_to_meanE|cen|{L}", "greedy–오답 평균"),
                ("E_same_string|cen|{L}", "오답: 같은 문자열 쌍"), ("E_diff_string|cen|{L}", "오답: 다른 문자열 쌍"), ("var_all", "전체 분산"), ("var_E|{L}", "오답 분산")]
        for ls in LS[:2]:
            L = ls.split("|")[0]
            bt = ge["by_type"][ls]
            groups = ["all", "B1", "B2", "C1", "C2", "D", "E1", "E2", "none"]
            rows = []
            for k, name in show:
                k = k.format(L=L)
                if k not in bt:
                    continue
                rows.append([name] + [(f"{f(bt[k][g]['median'])} [{f(bt[k][g]['q25'])}, {f(bt[k][g]['q75'])}] ({bt[k][g]['n']})" if bt[k][g].get("n") else "–") for g in groups])
            w(f"**{LS_KO[ls]}**\n")
            w(table(["측정값", "전체", "B1", "B2", "C1", "C2", "D", "E1", "E2", "유형 없음"], rows))
        w("### 뚝심(C1∪C2) 대 창의(E1∪E2)\n")
        w("각 측정값 하나로 창의형을 양성으로 본 AUROC [문항 bootstrap 95% 구간], 중앙값(창의 / 뚝심), 문항 수(창의 / 뚝심). "
          "E형은 정의상 서로 다른 오답이 많으므로 \"오답 전체\"의 분산·거리 차이는 정의에서 따라올 수 있다. \"같은 문자열 쌍\"과 \"다른 문자열 쌍\"을 따로 본 행이 그 구분이다.\n")
        cs_show = [("n_distinct_wrong_strings_with_vector|{L}", "벡터가 있는 서로 다른 오답 문자열 수 (정의와 직결)"), ("n_E_vectors|{L}", "오답 벡터 수"),
                   ("pair_E|cen|{L}", "오답 답 사이 거리 (중심화)"), ("pair_E|raw|{L}", "오답 답 사이 거리 (raw)"), ("var_E|{L}", "오답 분산"),
                   ("E_same_string|cen|{L}", "같은 문자열 쌍 거리 (중심화)"), ("E_diff_string|cen|{L}", "다른 문자열 쌍 거리 (중심화)"),
                   ("E_same_string|raw|{L}", "같은 문자열 쌍 거리 (raw)"), ("E_diff_string|raw|{L}", "다른 문자열 쌍 거리 (raw)"),
                   ("pair_all|cen", "전체 답 사이 거리 (중심화)"), ("greedy_to_mean|cen", "greedy–Sampling 평균 거리"), ("greedy_to_meanE|cen|{L}", "greedy–오답 평균 거리")]
        for ls in LS[:2]:
            L = ls.split("|")[0]
            cv = ge["creative_vs_stubborn"][ls]
            rows = []
            for k, name in cs_show:
                k = k.format(L=L)
                r = [name]
                for sname in ("all", "never_correct", "sometimes_correct"):
                    x = cv[sname].get(k, {})
                    r.append(f"{f(x['auc'])} {ci(x['ci'])}; {f(x['median_creative'])} / {f(x['median_stubborn'])}; {x['n_creative']} / {x['n_stubborn']}" + ("" if x.get("sufficient") else " ⚠")
                             if "auc" in x else f"– ({x.get('n_creative', 0)} / {x.get('n_stubborn', 0)})")
                rows.append(r)
            w(f"**{LS_KO[ls]}**\n")
            w(table(["측정값", "전체", "정답 0회 문항", "정답 1회 이상 문항"], rows))
        if "pca_explained_variance_ratio" in ge:
            e = ge["pca_explained_variance_ratio"]
            w(f"![PCA](figures/fig_bpr_pca.png)\n\n문항별 Sampling 평균 벡터의 2차원 PCA(설명 분산 {e[0]:.1%}, {e[1]:.1%}). 그림은 참고용이며 통계는 전부 4096차원에서 계산했다. 이 그림만으로 군집을 주장하지 않는다.\n")

    # ------------------------------------------------ 8 RSA
    if S:
        w("## 8. RSA 보조 분석\n")
        w("단위는 문항. 통계량은 두 거리 행렬 상삼각 원소의 Spearman 상관. p는 문항 순서 permutation(1,000회, 단측), 구간은 문항 bootstrap이다. 거리 행렬의 원소를 독립 표본으로 취급하지 않았다. "
          "행동 특성(문항별, S1 30개 답): " + ", ".join(f"`{k}`" for k in S["features"]) + ". z 표준화 후 Euclidean 거리. hidden state는 집합 평균을 뺀 cosine 거리.\n")
        w("### 8.1 RSA-1: 행동 분포 대 greedy 벡터 (503문항)\n")
        rows = []
        for layer in (12, 13, 14, 15, 16, 30):
            r = [f"{layer}" + (" (주)" if layer == 14 else "")]
            for L in ("orig", "corr"):
                x, x2 = S["r1"][f"{L}|L{layer}"], S["r1_raw_cosine"][f"{L}|L{layer}"]
                r += [f"{f(x['rho'])} {ci(x['ci'])}", f"{f(x['null_q975'])}", f"{pfmt(x['perm_p'])} / {pfmt(S['r1_holm'][f'{L}|L{layer}'])}", f(x2["rho"])]
            rows.append(r)
        w(table(["층", "원 판정 ρ", "null 97.5%", "p / Holm p", "raw cosine ρ", "수정 판정 ρ", "null 97.5%", "p / Holm p", "raw cosine ρ"], rows))
        ba = S["r1_beyond_accuracy"]
        w(f"정답 비율·오답 비율을 뺀 특성(3–9)만으로 만든 행동 거리와의 RSA (층 14): 원 판정 {f(ba['orig']['rho'])} {ci(ba['orig']['ci'])} (p {pfmt(ba['orig']['perm_p'])}), "
          f"수정 판정 {f(ba['corr']['rho'])} {ci(ba['corr']['ci'])} (p {pfmt(ba['corr']['perm_p'])}).\n")
        w("### 8.2 RSA-3: 교란변수 통제 (층 14, partial Spearman)\n")
        w("**난이도(S1 정답률)와 greedy 정오답은 행동 분포의 성분이다. 이를 통제한 값은 행동 구조 전체가 아니라 그 성분을 뺀 잔여 관계다.**\n")
        ck = [("none", "통제 없음"), ("difficulty", "난이도 |d − d′|"), ("greedy_correct", "greedy 정오답"), ("probability", "출력 확률 3종"),
              ("length", "질문·답 길이"), ("answer_string", "답 문자열 유사성"), ("all", "전부")]
        rows = []
        for k, name in ck:
            r = [name]
            for L in ("orig", "corr"):
                x = S["r3"][L][k]
                r += [f"{f(x['rho'])} {ci(x['ci'])}", f(x["null_q975"]), f"{pfmt(x['perm_p'])} / {pfmt(S['r3'][L]['holm'].get(k))}"]
            rows.append(r)
        w(table(["통제", "원 판정 ρ", "null 97.5%", "p / Holm p", "수정 판정 ρ", "null 97.5%", "p / Holm p"], rows))
        w("### 8.3 RSA-2: 내부 표현 사이 비교 (층 14)\n")
        w("G = greedy 벡터, V = Sampling 전체 평균, mD = 정답 답 평균, mE = 오답 답 평균, S = [p_D·mD, p_E·mE]를 이어 붙인 구조 보존 표현(Euclidean). "
          "거부 대표 벡터는 없어서 포함하지 않았다(0으로 채우지 않음). Q_all = greedy 벡터와 S1 벡터가 모두 있는 문항, Q_both = 그중 정답 벡터와 오답 벡터가 모두 있는 문항. 각 집합 안에서 같은 문항만 쓴다.\n")
        for key, e in S["r2"].items():
            L, sname = key.split("|")
            w(f"**{'원 판정' if L == 'orig' else '수정 판정'} · {sname} ({e['n_questions']}문항)**\n")
            w(table(["공간 쌍", "ρ", "p"], [[k, f"{f(v['rho'])} {ci(v['ci'])}", pfmt(v["perm_p"])] for k, v in e["pairs"].items()]))
            w(table(["공간", "행동 거리와의 ρ", "p", "전부 통제 후 ρ (구간 없음)", "p"],
                    [[k, f"{f(v['rho'])} {ci(v['ci'])}", pfmt(v["perm_p"]), f(e["vs_behaviour_control_all"][k]["rho"]), pfmt(e["vs_behaviour_control_all"][k]["perm_p"])]
                     for k, v in e["vs_behaviour"].items()]))
        w("### 8.4 추출 실패 민감도\n")
        rows = []
        for L, name in (("orig", "원 판정"), ("corr", "수정 판정")):
            a, b = S["sensitivity"][f"r1_L14_at_least_15_s1_vectors|{L}"], S["sensitivity"][f"r1_L14_control_all+vector_rate|{L}"]
            rows.append([name, f"{f(a['rho'])} {ci(a['ci'])} (n {a['n_questions']}, p {pfmt(a['perm_p'])})", f"{f(b['rho'])} {ci(b['ci'])} (p {pfmt(b['perm_p'])})"])
        w(table(["판정", "S1 벡터 15개 이상인 문항만", "전부 + S1 벡터 비율 차이 통제"], rows))
        fm = S["sensitivity"]["feature_means|orig"]
        w(f"선택 효과: greedy 벡터가 있는 문항({S['checks']['n_greedy_vector']})과 없는 문항({S['checks']['n_without_greedy_vector']})의 행동 특성 평균(원 판정). "
          + "; ".join(f"`{k}` {f(v['greedy_vector'])} / {f(v['no_greedy_vector'])}" for k, v in fm.items()) + ". RSA는 greedy 벡터가 있는 문항에서만 계산된다.\n")

    gp = sdir / "results_bpr_geo.json"
    if gp.exists():
        GE = json.loads(gp.read_text(encoding="utf-8"))
        w("## 9. 후속: 뚝심형 대 창의형의 오답 벡터 분포 (탐색적, §7 결과를 본 뒤 추가)\n")
        w("**평가 문항 자신의 Sampling 벡터를 쓰는 분포 구조 분석이다. greedy 전용 추론 성능이 아니다.** 층 14, 중심화 cosine 거리, 문항당 값 하나(문항 가중치 동일). "
          "양성 = 창의(E1∪E2), 음성 = 뚝심(C1∪C2). AUROC [문항 bootstrap 95% 구간], p = 유형 라벨 permutation 5,000회(양측), Holm은 라벨 세트별 17개 검정에 대한 보정이다. "
          "0.5보다 크면 창의형에서 값이 더 크다.\n")
        NAME = {"pair_E|raw": "오답 벡터 사이 거리", "pair_E|strat": "　같은 문자열 수끼리 (층화)", "pair_E|resid_all": "　공변량 5개 잔차",
                "E_same|raw": "같은 문자열 쌍 거리 (쌍 평균)", "E_same_bal|raw": "　문자열 균형", "E_same_m23|raw": "　2–3회 반복 문자열만",
                "E_same|strat": "　같은 문자열 수끼리 (층화)", "E_same|resid_all": "　공변량 5개 잔차",
                "E_diff|raw": "다른 문자열 쌍 거리", "E_diff|strat": "　같은 문자열 수끼리 (층화)", "E_diff|resid_all": "　공변량 5개 잔차",
                "g2m|raw": "greedy–Sampling 평균 거리", "g2m|strat": "　같은 문자열 수끼리 (층화)", "g2m|resid_all": "　공변량 5개 잔차",
                "g_excess|raw": "greedy 초과 거리 (greedy–평균 − leave-one-out)", "pair_E_sub8|raw": "오답 사이 거리, 오답 벡터 8개 추출",
                "pair_E|vec_rate>=0.8": "오답 사이 거리, S1 벡터 비율 0.8 이상 문항만"}

        def trow(name, r, holm=None):
            if "auc" not in r or "ci" not in r:
                return [name, f"{r.get('n_creative', 0)} / {r.get('n_stubborn', 0)}", "–", "–", "–", "–"]
            extra_ = f" (층 {r['n_strata_with_both']}개, {r['n_questions_in_those_strata']}문항)" if "n_strata_with_both" in r else ""
            return [name, f"{r['n_creative']} / {r['n_stubborn']}{extra_}", f"{f(r['auc'])} {ci(r['ci'])}", f"{f(r['median_creative'])} / {f(r['median_stubborn'])}",
                    pfmt(r.get("p")), pfmt(holm) if holm is not None else "–"]
        for ls in LS:
            g = GE[ls]
            w(f"### {LS_KO[ls]} (창의 {g['n_creative']}문항, 뚝심 {g['n_stubborn']}문항)\n")
            cs = g["common_support"]
            w("공통 지지 영역 — 서로 다른 오답 문자열 수(벡터 있는 오답 기준): 창의 "
              f"{cs['n_strings']['creative']['min']:.0f}–{cs['n_strings']['creative']['max']:.0f} (중앙값 {cs['n_strings']['creative']['median']:.0f}), 뚝심 "
              f"{cs['n_strings']['stubborn']['min']:.0f}–{cs['n_strings']['stubborn']['max']:.0f} (중앙값 {cs['n_strings']['stubborn']['median']:.0f}). 겹치는 구간 "
              f"{cs['n_strings']['overlap'][0]:.0f}–{cs['n_strings']['overlap'][1]:.0f}에 창의 {cs['n_strings']['creative_in_overlap']}문항, 뚝심 {cs['n_strings']['stubborn_in_overlap']}문항. "
              f"entropy: 창의 {f(cs['entropy']['creative']['min'], 2)}–{f(cs['entropy']['creative']['max'], 2)}, 뚝심 {f(cs['entropy']['stubborn']['min'], 2)}–{f(cs['entropy']['stubborn']['max'], 2)}, "
              f"겹치는 구간에 창의 {cs['entropy']['creative_in_overlap']}문항, 뚝심 {cs['entropy']['stubborn_in_overlap']}문항.\n")
            w("문자열 수별 문항 수 (창의 / 뚝심): " + ", ".join(f"{k}개 {v['creative']}/{v['stubborn']}" for k, v in cs["n_strings_table"].items()) + "\n")
            w(table(["검정 (Holm 가족)", "창의 / 뚝심 문항", "AUROC", "중앙값 창의 / 뚝심", "p", "Holm p"],
                    [trow(NAME[k], g["tests"][k], g["holm"].get(k)) for k in NAME]))
            if ls.endswith("code"):
                sp = g["same_string_pairs"]
                w("같은 문자열 쌍의 수: " + "; ".join(
                    f"{nm} {sp[k]['questions_with_pairs']}문항, 쌍 총 {sp[k]['total_pairs']:,}개, 문항당 중앙값 {sp[k]['pairs_per_question']['median']:.0f} "
                    f"(범위 {sp[k]['pairs_per_question']['min']:.0f}–{sp[k]['pairs_per_question']['max']:.0f}), 2–3회 반복 문자열이 있는 문항 {sp[k]['questions_with_2_or_3_repeat_strings']}"
                    for k, nm in (("creative", "창의"), ("stubborn", "뚝심"))) + ". 검정은 문항당 값 하나를 쓰므로 쌍이 많은 문항이 더 큰 가중치를 갖지 않는다.\n")
                bs = g["by_subtype"]
                w(table(["세부 유형", "오답 사이 거리", "같은 문자열 쌍", "다른 문자열 쌍", "greedy–평균", "greedy 초과", "문자열 수", "S1 벡터 비율", "오답 벡터 비율"],
                        [[t] + [(f"{f(bs[t][k]['median'])} ({bs[t][k]['n']})" if bs[t][k].get("n") else "–")
                                for k in ("pair_E", "E_same", "E_diff", "g2m", "g_excess", "n_strings", "vec_rate", "E_vec_rate")] for t in ("C1", "C2", "E1", "E2")]))
                EX = {"pair_E|resid_CE_only": "오답 사이 거리, 잔차 (C∪E 문항만으로 적합, 외삽)", "E_same|resid_CE_only": "같은 문자열 쌍, 잔차 (C∪E만)",
                      "E_diff|resid_CE_only": "다른 문자열 쌍, 잔차 (C∪E만)", "g2m|resid_CE_only": "greedy–평균, 잔차 (C∪E만)",
                      "pair_E|resid_all+E_vec_rate": "오답 사이 거리, 잔차 + 오답 벡터 비율", "E_same|resid_all+E_vec_rate": "같은 문자열 쌍, 잔차 + 오답 벡터 비율",
                      "g2m|resid_all+pair_all": "greedy–평균, 잔차 + 전체 답 사이 거리", "g_excess|strat": "greedy 초과 거리, 층화",
                      "loo|raw": "leave-one-out 거리 (Sampling 답 하나–나머지 평균)", "vec_rate|raw": "S1 벡터 비율", "E_vec_rate|raw": "오답 벡터 비율",
                      "n_strings|raw": "서로 다른 오답 문자열 수", "entropy|raw": "오답 문자열 entropy", "top_share|raw": "최빈 오답 문자열 비율",
                      "mean_tokens|raw": "평균 답 길이(토큰)", "n_E|raw": "오답 벡터 수"}
                w("Holm 가족 밖의 보조 값:\n")
                w(table(["값", "창의 / 뚝심 문항", "AUROC", "중앙값 창의 / 뚝심", "p", "Holm p"], [trow(nm, g["extra"][k]) for k, nm in EX.items()]))
                av = g["added_value"]
                AN = {"pair_E": "오답 사이 거리", "E_same": "같은 문자열 쌍", "E_diff": "다른 문자열 쌍", "g2m": "greedy–평균 거리", "g_excess": "greedy 초과 거리",
                      "var_E": "오답 분산", "all": "전부", "n_strings": "문자열 수"}
                w("추가 예측력 (out-of-fold LR, base = greedy 정오답 + 문자열 수):\n")
                w(table(["추가 특징", "창의 / 뚝심", "base AUROC", "base + 특징", "차이"],
                        [[AN[k], f"{v.get('n_creative', 0)} / {v.get('n_stubborn', 0)}"] + ([f"{f(v['base'])} {ci(v['base_ci'])}", f(v["with_feature"]), f"{sgn(v['diff'])} {ci(v['diff_ci'])}"] if "base" in v else ["–"] * 3)
                         for k, v in av.items()]))
                av = g["added_value_base_greedy_correct_only"]
                w("참고 (base = greedy 정오답만):\n")
                w(table(["추가 특징", "창의 / 뚝심", "base AUROC", "base + 특징", "차이"],
                        [[AN[k], f"{v.get('n_creative', 0)} / {v.get('n_stubborn', 0)}"] + ([f"{f(v['base'])} {ci(v['base_ci'])}", f(v["with_feature"]), f"{sgn(v['diff'])} {ci(v['diff_ci'])}"] if "base" in v else ["–"] * 3)
                         for k, v in av.items()]))

    notes = HERE / "bpr_notes.md"
    if notes.exists():
        o.append(notes.read_text(encoding="utf-8"))
    w("## 재현\n")
    w("```\npython analyze_bpr.py results/20261206_180337_greedy/out results/20261206_184537_s1/out --sections audit,unit,proto,geom,nested\n"
      "python analyze_rsa.py results/20261206_180337_greedy/out results/20261206_184537_s1/out\npython make_bpr.py results/20261206_184537_s1/out\n```\n")
    w("산출물: `results/20261206_184537_s1/out/results_bpr.json`, `results_rsa.json`, `bpr_scores.npz`(문항별 out-of-fold 점수), `figures/fig_bpr_pca.png`. "
      "seed: bootstrap 12345, 라벨 permutation 777, fold `StratifiedKFold(5, shuffle=True, random_state=0)`. 추가 GPU 작업 없음.\n")
    (HERE / "BPR_EXPLORATORY.md").write_text("\n".join(o), encoding="utf-8")
    print("wrote BPR_EXPLORATORY.md")


if __name__ == "__main__":
    main()
