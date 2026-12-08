#!/usr/bin/env python
"""Builds BLOG_FIGURES.html: one self-contained page (images embedded as Base64) with the figures of make_blog_figs.py.

  python make_blog_gallery.py
"""
import base64
import html
from pathlib import Path

ROOT = Path(__file__).parent
FIG = ROOT / "blog_figures"

# (file stem, title, original figure / source, where, how to read, key reading, cautions)
ITEMS = [
 ("n1_reported_reproduced_agnostic", "새 그림 1 · 보고값 0.920, 재현 0.969, 정답 정보 없는 추출 0.783", "신규 (results_t.json · protocol/variants/as_is)",
  "도입부 바로 다음, '재현은 됐다. 그런데 무엇을 재현한 것인가' 문단. 글 전체의 첫 그림으로 권장.",
  "막대 길이와 첫 숫자는 seed 5개 평균(원 논문의 보고 방식)이다. 수염과 대괄호는 test 전체에서 한 번 구한 AUROC의 95% 부트스트랩 구간이다. 빗금 막대는 원 논문에 적힌 값이며 이 연구가 측정한 값이 아니다.",
  "같은 train/test 분할과 같은 채점기에서, 토큰 위치를 정답으로 찾으면 0.969, 정답 없이 찾으면 0.783이다.",
  "두 측정 행은 평가 답변 수가 다르다(583개, 503개). 0.920과 0.969의 차이를 원인 하나로 설명하지 말 것(원 논문의 정확한 설정을 모두 확인한 것이 아니다). 세 막대는 한 요인의 분해가 아니다."),
 ("n2_grader_by_extraction", "새 그림 2 · 채점기 × 추출 방식 2×2 (0.885, 0.612, 0.795, 0.714)", "신규 (results_t.json · strict/variants/dedup/s1/two_by_two). 기존 fig_x2x2.png의 최신 수치판",
  "채점기 절과 추출 절을 모두 설명한 뒤, 두 요인을 함께 보는 문단.",
  "가로축은 추출 방식, 선 색은 채점기. 세로 막대는 95% 구간. 두 선이 교차하면 채점기를 바꾼 효과의 방향이 추출 방식에 따라 다르다는 뜻이다.",
  "원 논문식 추출에서는 원 채점기 쪽이 높고(0.885 대 0.795), 정답 정보 없는 추출에서는 대안 채점기 버전 1 쪽이 높다(0.612 대 0.714). 교호작용 +0.193 [0.138, 0.244].",
  "네 수치는 train과 test가 겹치는 행을 뺀 학습 변형(dedup)이다. 겹치는 행을 그대로 둔 변형은 0.884, 0.614, 0.795, 0.718, 교호작용 0.193 [0.141, 0.244]로 거의 같다. 채점기를 바꾸면 학습 라벨과 평가 라벨이 함께 바뀌고, 질문 안 AUROC에 쓰이는 문항 수도 다르다(280, 262). 버전 1은 사람 검증 전. '추출 효과 + 채점기 효과'의 합으로 쓰지 말 것."),
 ("n3_disagreement_by_digits", "새 그림 3 · 정답 자릿수별 채점기 불일치 (27.5%, 10.3%, 5.2%)", "신규 (g2_audit/g2_labels.npz에서 재집계; 구간은 이번에 계산)",
  "채점기 절, 부분 문자열 채점의 문제를 예시(문항 가)로 보여 준 직후.",
  "분모는 원 논문 채점기가 정답 처리한 답변, 분자는 그중 대안 채점기 버전 1과 버전 2가 모두 오답으로 본 답변. 축 아래 둘째 줄이 분자 / 분모, 셋째 줄이 문항 수.",
  "정답이 한 자리 숫자일 때 불일치가 27.5% [22.6, 33.1]로 가장 크고, 두 자리 10.3% [7.4, 13.7], 세 자리 5.2% [2.1, 9.0]이다. 짧은 숫자일수록 풀이 중간에 우연히 등장하기 쉽다는 설명과 맞는 방향이다.",
  "불일치율이지 검증된 오판정률이 아니다(두 대안 채점기 모두 사람 검증 미통과, 620개 표본 검증 진행 중). 네 자리 이상은 10.4% [0.0, 25.9]로 구간이 매우 넓어 '자릿수가 늘수록 단조 감소'라고 쓰면 안 된다. 구간은 이번에 새로 계산했으며(문항 부트스트랩 2,000회) 이 수치들은 아직 FINDINGS.md에 기록돼 있지 않다."),
 ("n4_independent_resample", "새 그림 4 · 독립 반복 생성: 문자열 기준선 0.643 대 프로브 0.744", "신규 (results_t.json · y3/exact3|s2_200/labels/corr/s2)",
  "'그래도 내부 표현에 남는 것이 있는가' 절의 중심 그림.",
  "모든 막대는 질문 안 AUROC(같은 질문의 정답 답변과 오답 답변을 구분하는 정도). 0.5 점선이 우연 수준.",
  "답 문자열만 보는 기준선 0.643 [0.570, 0.715], 내부 표현 프로브 0.744 [0.687, 0.801]. 차이 +0.102 [0.018, 0.185], p = 0.017.",
  "86개 문항에 기반한 결과로 구간이 넓고 하한이 0에 가깝다. 라벨은 대안 채점기 버전 1(사람 검증 전). test 문항은 이전 분석에 쓰였으므로 답변만 새것이다. '프로브가 진리를 안다'가 아니라 '표면 문자열 특징으로 설명되지 않는 몫이 이 조건에서 관찰됐다'까지만 쓸 것."),
 ("n5_type_change_rate", "새 그림 5 · 독립 반복 생성 사이의 행동 유형 변경률", "신규 (results_s2.json · n650/…/fine/_overall)",
  "행동 유형 절의 첫 그림. 유형별 PCA 그림보다 앞에 두기를 권장(유형 라벨 자체가 흔들린다는 점을 먼저).",
  "같은 문항에 대해 30개 답변을 독립적으로 두 번 생성했을 때, 유형 집합(8유형, 중복 가능)이 완전히 같지 않은 문항의 비율. 네 막대는 유형 기준(공개 코드 / 논문 본문)과 채점기의 조합.",
  "공개 코드 기준에서는 원 채점기와 대안 채점기 버전 1 모두 21.4%. 논문 본문 기준에서는 19.1%(원 채점기), 18.3%(버전 1).",
  "수치 출처 확인 결과: 블로그의 21.4%는 공개 코드 기준(원 채점기 [18.5, 24.6]; 버전 1도 21.4% [18.2, 24.5])이다. 이전 그림 모음의 '19% / 21%'는 원 채점·대안 채점의 차이가 아니라 틀린 표기였고, 19.1%는 논문 본문 기준·원 채점기 값이다(이전 모음 파일도 수정함). 분모에 두 번 모두 유형이 없는 문항이 포함된다. 유형이 한 번이라도 붙은 문항만 보면 33.5%(415문항), 42.0%(331문항)."),
 ("n6_answer_selection", "새 그림 6 · 방법별 답변 선택 정확도", "신규 (results_t.json · select/variants/as_is/common|graded_*). 기존 fig_e6.png의 최신 수치판",
  "'실용적으로 쓸 수 있는가' 절(원 논문의 답변 선택 실험에 대응).",
  "문항마다 후보 답변 중 하나를 골랐을 때의 정확도. 왼쪽은 원 논문 채점기, 오른쪽은 대안 채점기 버전 1로 채점. 빗금 막대는 방법이 아니라 기준점(무작위 기댓값, 상한).",
  "정답 정보 없는 추출 프로브(0.533 / 0.393)는 단일 생성 답변(0.551 / 0.395)을 넘지 못한다. 원 논문식 추출 프로브(0.632 / 0.457)만 넘지만 이 방법은 정답으로 토큰 위치를 정한다.",
  "구간이 겹치는 쌍이 많다. 겹침을 '같다'로 쓰지 말 것. 608문항·공통 후보(문항당 평균 17.5개) 조건이며, 전체 650문항 조건의 수치는 다르다. 원 논문의 선택 실험과 후보 구성이 같지 않다."),
 ("s1_two_graders_same_answers", "선별 1 · 같은 답변, 두 채점기 (fig_viz2_q36_q7_gradings 재구성)", "figures/fig_viz2_q36_q7_gradings.png",
  "채점기 절의 도입 예시. 새 그림 3 바로 앞.",
  "위 줄이 문항 가, 아래 줄이 문항 나. 좌우는 같은 점·같은 투영이고 색(채점 결과)만 다르다. 표식은 정답을 보지 않고 추출한 답 문자열.",
  "문항 가(정답 9): 원 채점기 30개 중 24개 정답, 버전 1은 4개. '17 folders', '10 folders'로 결론 낸 답변도 풀이에 9가 나와 정답 처리된다. 문항 나(정답 150): 원 채점기 20개, 버전 1은 1개. 여기서는 버전 1이 첫 줄만 읽어 뒤에서 150에 도달한 답변을 놓친다.",
  "두 문항은 설명용으로 고른 예시다. 문항 나는 대안 채점기 쪽 문제를 보여 주므로 빼지 말 것(한쪽만 실으면 대안 채점기가 옳다는 인상을 준다). 원본의 문항 번호(36, 7)는 '가', '나'로 바꿨다."),
 ("s1b_two_graders_version2", "선별 1-2 · 같은 답변, 원 논문 채점기 대 대안 채점기 버전 2 (개정 14, 사후 탐색)", "신규: 선별 1과 같은 점·같은 투영, 오른쪽 열만 버전 2로 색칠",
  "선별 1 바로 다음, 또는 선별 1 대신. 버전 1의 첫 줄 제한을 설명하는 문단.",
  "선별 1과 같은 그림이고 오른쪽 열의 색만 버전 2 판정이다. 회색은 판정 보류(결론 문장 전에 100토큰 한도에서 잘린 답변).",
  "문항 나(정답 150): 버전 1은 30개 중 1개만 정답 처리했지만 버전 2는 17개를 정답 처리하고 8개를 판정 보류로 둔다. 원 논문 채점기의 20개에 가깝다. 버전 1의 1개는 첫 줄 제한이 만든 결과다. 문항 가(정답 9): 버전 2도 3개만 정답 처리해(11개 판정 보류) 원 논문 채점기의 24개와 크게 다르다.",
  "버전 2는 개정 7의 검증 기준(90%)을 충족하지 못했고 사람 검증을 받지 않았다. 판정 보류가 많아(문항 가 11개, 나 8개) 정답률을 직접 비교할 수 없다. 두 문항은 예시다."),
 ("s2_single_questions","선별 2 · 문항 하나의 30개 답변 (fig_viz_single_questions 재구성)", "figures/fig_viz_single_questions.png",
  "행동 유형 절, 유형 정의를 설명하는 문단의 보조 그림(선택 사항).",
  "패널 하나가 문항 하나. 십자는 30개 답변의 평균, 별은 단일 생성 답변. 표식은 추출된 답 문자열.",
  "'일관된 오답' 문항에서는 같은 답 문자열이 뭉쳐 있고, '여러 답' 문항에서는 답이 여럿으로 갈린다는 정의 그대로의 모습.",
  "한계: 패널마다 그 문항의 30개 답변만으로 구한 서로 다른 PCA 축이다. 패널 사이에서 축·방향·거리·퍼짐 정도를 비교할 수 없다(눈금 값을 지운 이유). 원본 6패널 중 '일관된 정답(대부분)' 두 패널은 뺐다. 유형당 2문항 예시일 뿐이다."),
 ("s3_pca_by_type", "선별 3 · 행동 유형별 문항 벡터 PCA (fig_viz_pca_types 재구성)", "figures/fig_viz_pca_types.png",
  "행동 유형 절, 새 그림 5 다음.",
  "점 하나가 문항 하나. 색이 행동 유형. 축 라벨의 괄호가 설명 분산.",
  "유형별로 깔끔히 갈린 덩어리는 보이지 않고, 가장 눈에 띄는 구조는 '유형 없음' 문항이 오른쪽에 몰린 것이다.",
  "2차원 투영(분산의 27%)에서 안 보인다고 구조가 없다는 뜻은 아니다. 유형이 여러 개인 문항도 한 묶음으로만 표시했다(묶음 수가 유형별 문항 수와 다른 이유: 예 '두 답의 경합' 16 대 21). 반드시 선별 4와 함께 실을 것."),
 ("s4_pca_truncation_accuracy", "선별 4 · 같은 투영을 잘림 비율과 정답률로 칠하기 (fig_viz2_continuous 재구성)", "figures/fig_viz2_continuous.png",
  "선별 3 바로 다음(짝 그림).",
  "선별 3과 같은 점, 같은 축. 왼쪽은 100토큰 한도에서 잘린 답변의 비율, 오른쪽은 정답 처리된 비율로 색칠.",
  "제1주성분은 잘림 비율과 Spearman +0.89, 정답률과는 −0.32. 가장 큰 축이 유형이나 정오답이 아니라 답변 길이·잘림을 따른다.",
  "상관이지 인과가 아니다. 원본의 UMAP 패널은 뺐다(UMAP 거리는 해석이 어렵고 같은 내용의 반복)."),
 ("s5_type_cosine", "선별 5 · 유형 간 평균 cosine 유사도 (fig_viz3_type_cosine 재구성)", "figures/fig_viz3_type_cosine.png (viz3_manifest.json에서 재렌더링)",
  "행동 유형 절 후반, '길이와 잘림을 빼면 무엇이 남는가' 문단. 부록 배치도 가능.",
  "칸 하나가 두 유형에 속한 문항들 사이의 평균 cosine. 대각선은 한 유형 내부. 세 패널은 같은 색 척도.",
  "제거 전에는 '일관된 오답'·'두 답의 경합' 묶음 내부가 +0.16~+0.18, '유형 없음'과는 −0.14. 길이·잘림을 제거하면 거의 모든 칸이 ±0.02 안으로 줄고, '여러 답' 두 유형 사이만 +0.04가 남는다.",
  "사후 탐색 분석(개정 12). 선형 제거는 유형 관련 정보까지 지울 수 있으므로 '유형 고유의 구조가 없다'고 쓰지 말 것. '답변 거부'(5문항)는 제외. 12~21문항 유형의 칸은 불안정하다."),
 ("s6_type_probe_auroc", "선별 6 · 유형별 선형 프로브 AUROC (fig_viz3_type_auroc_v2 재구성)", "figures/fig_viz3_type_auroc_v2.png (viz3_manifest.json에서 재렌더링)",
  "선별 5 다음 또는 선별 5 대신(본문에는 둘 중 하나, 다른 하나는 부록 권장).",
  "유형마다 점 셋: 제거 전(검정), 길이·잘림 제거(파랑), 정답률까지 제거(주황). 세로선은 95% 구간. 위는 반복 생성 평균 벡터, 아래는 단일 생성 벡터.",
  "7개 유형 평균이 0.764 → 0.630 → 0.565(평균 벡터), 0.683 → 0.536 → 0.492(단일 생성 벡터)로 내려간다. 유형 예측력의 상당 부분이 길이·잘림·정답률과 겹친다.",
  "사후 탐색 분석, 약 170개 비교에 다중비교 보정 없음. 구간이 0.5를 포함한다는 것은 '구조 없음'의 증거가 아니다. 원본의 '유형 있는 문항끼리만' 패널과 '답변 거부' 유형, 공변량 단독 표시는 뺐다. 대안 채점기 버전 1 기준 결과(예: '여러 답(정답 없음)' 0.707 [0.58, 0.82])는 이 그림에 없다."),
]

CSS = """
:root{--bg:#fafaf8;--card:#fff;--ink:#1c1c1c;--mute:#5b5b5b;--line:#dedcd6;--acc:#0072B2;--warn:#8a3b00;--warnbg:#fff4ea}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--card:#1f1f1f;--ink:#ececec;--mute:#a9a9a9;--line:#3a3a3a;--acc:#6db8e8;--warn:#ffc28f;--warnbg:#3a2a1c}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.7 "Malgun Gothic","Apple SD Gothic Neo","Noto Sans KR",system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:32px 20px 80px}h1{font-size:1.7rem;line-height:1.3;margin:0 0 8px}h2{font-size:1.2rem;margin:0 0 4px;line-height:1.4}
.lead{color:var(--mute);margin:0 0 20px}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:22px;margin:26px 0}
.src{color:var(--mute);font-size:.86rem;margin:0 0 14px;word-break:break-all}.figs{display:grid;gap:14px}
figure{margin:0;background:#fff;border:1px solid var(--line);border-radius:6px;padding:8px}figure img{display:block;width:100%;height:auto}
figcaption{font-size:.8rem;color:#555;padding:4px 4px 0}dl{margin:16px 0 0;display:grid;grid-template-columns:7.5em 1fr;gap:8px 14px}
dt{font-weight:700;color:var(--acc)}dd{margin:0}dt.w{color:var(--warn)}dd.w{background:var(--warnbg);padding:6px 10px;border-radius:6px}
nav ol{columns:2;padding-left:1.3em;margin:8px 0}nav a{color:var(--acc);text-decoration:none}table{border-collapse:collapse;width:100%;font-size:.92rem;display:block;overflow-x:auto}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}th{white-space:nowrap}
@media (max-width:700px){dl{grid-template-columns:1fr}nav ol{columns:1}}
"""


def b64(p):
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def main():
    e = html.escape
    out = ["<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
           "<title>블로그 본문용 그림 모음</title><style>", CSS, "</style></head><body><main>",
           "<h1>블로그 본문용 그림 모음</h1>",
           "<p class='lead'>새 그림 6장과 기존 그림을 재구성한 7장. 각 그림은 논문용 영어판과 네이버 블로그용 한글판이 있다. 이미지는 모두 이 파일 안에 들어 있어 파일 하나만 옮기면 된다. "
           "모든 수치는 저장된 결과에서 읽었고 새 GPU 실험은 없다. 원본 그림(figures/)은 그대로다.</p>",
           "<div class='card'><h2>공통 표기</h2><table><tr><th>이전 약어</th><th>그림에서 쓴 이름 (한글 / 영어)</th></tr>"
           "<tr><td>G0</td><td>원 논문 채점기 / Original grader (답변 어디든 정답 문자열이 있으면 정답)</td></tr>"
           "<tr><td>G1</td><td>대안 채점기 버전 1 / Alternative grader version 1 (첫 줄의 최종 숫자가 정답과 같으면 정답; 사람 검증 전)</td></tr>"
           "<tr><td>G2</td><td>대안 채점기 버전 2 / Alternative grader version 2 (사람 검증 전)</td></tr>"
           "<tr><td>S1 / S2</td><td>30개 반복 생성 답변의 첫 번째 / 두 번째(독립) 집합 · first / second independent set of 30 sampled answers</td></tr>"
           "<tr><td>A</td><td>답변 거부 / Refuses to answer</td></tr><tr><td>B1, B2</td><td>일관된 정답 (전부), (대부분) / Consistently correct (all), (most)</td></tr>"
           "<tr><td>C1, C2</td><td>일관된 오답 (전부), (대부분) / Consistently incorrect (all), (most)</td></tr><tr><td>D</td><td>두 답의 경합 / Two competing answers</td></tr>"
           "<tr><td>E1, E2</td><td>여러 답 (정답 없음), (정답 포함) / Many answers (none correct), (some correct)</td></tr></table>"
           "<p class='src'>한글 유형 이름은 원 논문 분류의 직역이다. 블로그에서 쓰는 별칭(뚝심형, 창의형 등)으로 바꾸려면 make_blog_figs.py의 NAME 사전만 고치면 된다. "
           "빗금 막대 = 이 연구의 측정값이 아닌 값(논문 보고값, 기댓값, 상한). 수염 = 95% 구간.</p></div>",
           "<nav class='card'><h2>목차</h2><ol>"]
    out += [f"<li><a href='#{s}'>{e(t)}</a></li>" for s, t, *_ in ITEMS]
    out.append("</ol></nav>")
    for stem, title, src, where, how, key, warn in ITEMS:
        out.append(f"<section class='card' id='{stem}'><h2>{e(title)}</h2><p class='src'>출처: {e(src)} · 파일: blog_figures/en|ko/{stem}.png</p><div class='figs'>")
        for lang, lab in (("ko", "한글판 (네이버 블로그용)"), ("en", "영어판 (논문용)")):
            out.append(f"<figure><img alt='{e(title)} — {lab}' src='{b64(FIG / lang / (stem + '.png'))}'><figcaption>{lab}</figcaption></figure>")
        out.append(f"</div><dl><dt>추천 삽입 위치</dt><dd>{e(where)}</dd><dt>읽는 방법</dt><dd>{e(how)}</dd><dt>핵심 해석</dt><dd>{e(key)}</dd>"
                   f"<dt class='w'>주의 사항</dt><dd class='w'>{e(warn)}</dd></dl></section>")
    out.append("</main></body></html>")
    p = ROOT / "BLOG_FIGURES.html"
    p.write_text("".join(out), encoding="utf-8", newline="\n")
    print("wrote", p.name, f"{p.stat().st_size / 1e6:.1f} MB,", len(ITEMS), "figures x 2 languages")


if __name__ == "__main__":
    main()
