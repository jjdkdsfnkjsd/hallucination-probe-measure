"""Follow-up study, step 1: why alternative grader version 2 (grade_g2.py) missed the 90% criterion. Reads the amendment 7 model review
(g2_audit/review_scored_model.csv, DEVELOPMENT data) and writes g3_validation/G2_FAILURE_ANALYSIS.md. The reference is one model reviewer, not ground truth."""
import csv
from collections import Counter, defaultdict
from pathlib import Path

from grade_g3 import extract

D = Path(__file__).parent / "g2_audit"
OUT = Path(__file__).parent / "g3_validation"
HAND = {317: "parse", 288: "parse", 461: "parse", 151: "parse", 71: "unit", 146: "round", 87: "round", 390: "round", 147: "round"}      # read one by one
NAMES = dict(
    cut_missed="잘린 답: 최종 답이 이미 나왔는데 채점기는 판단 불가로 둠 (답변 후반부·전반부의 최종 답 누락)",
    cut_intermediate="잘린 답: 중간 계산값을 최종 답으로 인식 (검토자는 판단 불가)",
    cut_conflict="잘린 답: 먼저 말한 답과 뒤의 계산값이 달라 서로 다른 값을 고름",
    headline="완결된 답: 답을 먼저 말한 뒤 설명에 나온 다른 숫자를 최종 답으로 인식 (명시적 최종 답 표시 없음)",
    several="완결된 답: 한 문장에 숫자가 여럿이라 다른 숫자를 고름",
    marker="완결된 답: '답은 …' 표지 뒤에서 잘못된 숫자를 고름",
    refusal="완결된 답: 계산 뒤 '답할 수 없다'로 끝났는데 계산값을 최종 답으로 인식",
    ambiguous="모순되거나 모호한 답 (검토자가 후보 여럿으로 판정)",
    round="반올림: 계산값과 반올림한 값 중 다른 쪽을 고름",
    parse="숫자 인식 실패: 숫자 단어, 시각(1:00)",
    unit="단위: 같은 양을 두 단위로 말함 (175분 / 1시간 55분)",
    other="기타")


def category(x):
    rid, cut, rule, st = int(x["review_id"]), x["cut_at_token_limit"] == "1", x["G2_rule"], x["reviewer_status"]
    g2, rv = x["G2_value"] != "", st == "ANSWER" and x["reviewer_final_answer"] != ""
    if rid in HAND:
        return HAND[rid]
    if st == "AMBIGUOUS":
        return "ambiguous"
    if cut:
        return "cut_missed" if not g2 and rv else "cut_intermediate" if g2 and not rv else "cut_conflict"
    if st == "NONE":
        return "refusal"
    if "several numbers" in rule:
        return "several"
    if "answer marker" in rule:
        return "marker"
    if g2 and rv:
        return "headline"
    return "other"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ⏎ ") for c in r) + " |" for r in rows] + [""]


def main():
    R = list(csv.DictReader(open(D / "review_scored_model.csv", encoding="utf-8-sig")))
    B = {x["review_id"]: x for x in csv.DictReader(open(D / "review_blind.csv", encoding="utf-8-sig"))}
    M = [x for x in R if x["G2_value_matches_reviewer"] == "0"]
    cats = defaultdict(list)
    for x in M:
        cats[category(x)].append(x)
    grp = lambda x, g: g in x["groups"].split(";")
    L = ["# 대안 채점기 버전 2의 실패 원인 분석 (추가 연구 1단계)", "",
         "자료: 개정 7의 모델 검토 587답(`g2_audit/review_scored_model.csv`). 참조 판정은 모델 검토자 1회 판정이며 실제 정답이 아니다. "
         "이 587답과 그 문항은 모두 버전 3의 **개발 자료**이고, 버전 3의 검증에는 쓰지 않는다. 생성: `make_g2_failure.py`.", "",
         "## 1. 어디서 기준에 못 미쳤는가", "",
         "개정 7의 기준은 두 집합 모두에서 추출 일치율 90% 이상이었다. 단일 생성 답변(greedy 181답) 88.95%, 반복 생성 답변(S1 층화 240답, 가중) 91.4%로 단일 생성에서 미달했다.", ""]
    rows = []
    for g, n in (("greedy_181", "단일 생성 답변 181답"), ("s1_240", "반복 생성 답변 240답 (가중 전 건수)"), ("s1_713_sample", "713답 표본 120답"), ("tok512_sample", "512토큰 답 48답")):
        S = [x for x in R if grp(x, g)]
        for c, cn in (("0", "완결된 답"), ("1", "잘린 답")):
            T = [x for x in S if x["cut_at_token_limit"] == c]
            rows.append([n, cn, len(T), sum(x["G2_value_matches_reviewer"] == "0" for x in T), f"{100 * sum(x['G2_value_matches_reviewer'] == '1' for x in T) / max(1, len(T)):.1f}%"])
    L += table(["집합", "답 종류", "답 수", "버전 2 추출 불일치", "추출 일치율"], rows)
    L += [f"전체 587답 중 버전 2의 추출 불일치는 {len(M)}건이다. 단일 생성 181답의 불일치 20건 중 완결된 답이 "
          f"{sum(1 for x in M if grp(x, 'greedy_181') and x['cut_at_token_limit'] == '0')}건, 잘린 답이 {sum(1 for x in M if grp(x, 'greedy_181') and x['cut_at_token_limit'] == '1')}건이다.", "",
          "## 2. 오류 유형별 건수", "", "한 답은 한 유형에만 넣었다(위에서부터 우선). 유형은 불일치 87건을 모두 읽고 정했다.", ""]
    rows = []
    for c in NAMES:
        X = cats.get(c, [])
        if X:
            rows.append([NAMES[c], len(X), sum(grp(x, "greedy_181") for x in X), sum(grp(x, "s1_240") for x in X), sum(grp(x, "s1_713_sample") for x in X), sum(grp(x, "tok512_sample") for x in X)])
    L += table(["유형", "587답 중", "단일 생성 181", "반복 생성 240", "713 표본", "512토큰"], rows)
    L += ["지시문의 범주 가운데 실제 불일치로 확인되지 않은 것: 소수·분수·음수·과학적 표기법 파싱 오류(0건), 백분율 변환 오류(0건). 이 범주는 개정 8의 고정 문자열 시험에서만 드러났다"
          "(`1e3`→1, `1 1/2`→1과 0.5, `.5`→인식 못 함; `g2_audit/NUMCMP_AUDIT.md`). 반올림 허용 문제는 추출이 아니라 비교 단계의 문제다: 검토자 판정이 반올림 fallback으로만 정답이 되는 답이 587답 중 18건이었다(Part K).", "",
          "## 3. 유형별 대표 사례", "",
          "답은 앞 400자만 싣는다. '버전 3'은 같은 답에 대한 새 채점기의 추출 결과다(개발 자료이므로 성능 근거가 아니다).", ""]
    for c in NAMES:
        X = cats.get(c, [])
        if not X:
            continue
        L += [f"### {NAMES[c]} ({len(X)}건)", ""]
        X = sorted(X, key=lambda x: (not grp(x, "greedy_181"), int(x["review_id"])))
        for x in X[:3]:
            b = B[x["review_id"]]
            a = extract(b["full_answer"], b["question"], x["cut_at_token_limit"] == "1")
            L += [f"- **review_id {x['review_id']}** (문항 {x['qid']}, {'잘림' if x['cut_at_token_limit'] == '1' else '완결'}). 질문: {b['question'].strip()[:300]}",
                  f"  - 답: {b['full_answer'].strip()[:400].replace(chr(10), ' ⏎ ')}",
                  f"  - 버전 2 추출: {x['G2_value'] or '판단 불가'} (규칙: {x['G2_rule']})",
                  f"  - 모델 검토자: {x['reviewer_status']} {x['reviewer_final_answer']} {('— ' + x['reviewer_note']) if x['reviewer_note'] else ''}",
                  f"  - 실패 원인: {WHY[c]}",
                  f"  - 버전 3 추출: {a['value'] if a['value'] is not None else a['status']} (규칙: {a['rule']})", ""]
    n_rule = len(cats.get("cut_missed", []))
    L += ["## 4. 참조 판정이 틀렸을 가능성", "",
          f"- **잘린 답의 규칙이 정해지지 않은 상태에서 내린 판정.** '잘린 답: 채점기는 판단 불가' {n_rule}건은 검토자가 계산 줄의 값이나 먼저 말한 답을 최종 답으로 인정한 경우다. "
          "이 판단은 `RULE_DECISIONS.md`의 규칙 1·2(아직 결정 전)에 달려 있다. 규칙을 다르게 정하면 이 불일치는 채점기 오류가 아니라 참조 판정의 차이가 된다.",
          "- **잘린 숫자.** review_id 30은 답이 `Time ≈ 20`에서 끝난다. 검토자는 20으로 읽었지만 스스로 '숫자가 잘렸을 수 있음'이라고 적었다. 200일 수도 있다.",
          f"- **후보가 여럿인 답.** 검토자가 AMBIGUOUS로 적은 {len(cats.get('ambiguous', []))}건은 채점기가 어떤 값을 내도(또는 판단 불가로 두어도) 대부분 불일치로 계산됐다. 검토자가 적은 '가장 그럴듯한 값'은 확정 판정이 아니다.",
          "- **읽는 방식에 따라 갈리는 답.** review_id 110(먼저 15쪽이라 답하고 'Therefore … 3 pages per day more'로 끝남), 147(계산은 5, 잘린 결론 문장은 6), 389(30·20·10이 모두 나옴), 404(11이라 답한 뒤 스스로 뒤집었다가 다시 11).",
          "- **검토자가 하나뿐이다.** 모델 검토자 1회 판정이고 두 번째 검토자나 사람 검토가 없다. 검토자 내 일관성도 재지 않았다.", "",
          "## 5. 버전 3 설계에 반영한 것", "",
          "- 답을 먼저 말하는 형식을 따로 인식한다(질문이 묻는 대상과 문장의 어휘 겹침, 질문에 없는 새 숫자).",
          "- '답할 수 없다'로 끝나는 답은 계산값을 최종 답으로 보지 않는다.",
          "- 한 문장의 여러 숫자: 'a total of N', 'rounded to N', 질문이 묻는 명사가 뒤따르는 숫자, 종속절 뒤의 주절 순으로 고르고, 나열이면 판단 불가로 둔다.",
          "- 잘린 답: 결론 문장(또는 쓰던 결론 문장의 완성된 숫자), 먼저 말한 답만 인정한다. 계산 줄만 있고 결론이 없으면 판단 불가다.",
          "- 숫자 인식을 새로 썼다(지수 표기, 대분수, 앞자리 없는 소수, 숫자 단어, 시각, 'N million', '1 hour and 55 minutes').",
          "- 비교 단계를 분리했다. 정수라는 이유의 반올림 허용을 없앴다.", "",
          "개발 자료에서의 추출 일치(모델 검토자 대비, 가중 없음; **검증 아님**)는 `python dev_g3.py`로 재현된다.", ""]
    OUT.mkdir(exist_ok=True)
    (OUT / "G2_FAILURE_ANALYSIS.md").write_text("\n".join(L), encoding="utf-8")
    print({NAMES[c][:30]: len(v) for c, v in cats.items()}, len(M))


WHY = dict(
    cut_missed="버전 2는 잘린 답에서 '결론 문장으로 시작하는 마지막 문장'이나 '답 뒤에 설명 표지가 오는 첫 문장'만 받아들였다. 계산 줄에서 값이 나온 뒤 결론을 쓰다 잘린 답, 설명 표지 없이 답을 먼저 말한 답을 놓쳤다.",
    cut_intermediate="쓰던 문장이 'So/Therefore'로 시작하면 그 문장의 숫자를 받아들였다. 그 문장이 중간 단계이거나 여러 수량의 나열인 경우를 구분하지 못했다.",
    cut_conflict="첫 문장의 값과 뒤 계산의 값 중 어느 쪽을 볼지에 대한 규칙이 검토자와 달랐다.",
    headline="끝에서부터 '질문에 없는 새 숫자가 나오는 문장'을 최종 답으로 보았다. 첫 문장이 답이고 뒤 문장이 설명일 때 설명의 숫자(합계, 다른 사람의 몫)를 골랐다.",
    several="숫자가 여럿인 문장에서 첫 숫자를 골랐다(신뢰도 low). 'for a total of 30'처럼 문장 끝에 답이 오는 경우를 놓쳤다.",
    marker="'the answer is' 뒤에서 마지막 '=' 다음 숫자를 골랐다. 답을 말한 뒤 이어지는 검산식의 값을 답으로 읽었다.",
    refusal="마지막 문장에 숫자가 없으면 앞 문장의 계산값으로 되돌아갔다. 답이 스스로 '구할 수 없다'고 끝난 것을 인식하지 못했다.",
    ambiguous="답 자체가 여러 값을 말한다. 규칙 기반 추출은 그중 하나를 고르고, 검토자는 확정하지 않았다.",
    round="'35.67 minutes, rounded up to 36'처럼 계산값과 반올림 값이 함께 나올 때 '=' 뒤의 계산값을 골랐다. 반올림한 결론을 쓰다 잘린 답(review_id 147, 390)은 판단 불가로 두었다.",
    parse="`numparse.numbers`는 숫자 단어('three', 'One')와 시각('1:00' → 1과 0)을 읽지 못한다. '50-cm' 같은 수식어 숫자도 후보로 삼았다.",
    unit="'or 1 hour and 55 minutes'를 별도 문장으로 읽고 그 안의 첫 숫자 1을 골랐다.",
    other="위 유형에 들지 않는다.")

if __name__ == "__main__":
    main()
