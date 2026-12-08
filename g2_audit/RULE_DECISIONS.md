# 사람 검토 전에 확정할 판정 규칙 10가지: 사례와 선택지 (개정 8)

사람이 blind 검토를 시작하기 전에 아래 규칙을 한 가지씩 정해 `결정:` 줄에 적는다. **규칙 6(b)와 규칙 10은 이미 정해졌다(개정 9). 남은 것은 규칙 1–5, 6(a), 7, 8, 9다.** 정한 뒤에는 검토 도중에 바꾸지 않는다. 바꾸게 되면 바꾼 시점과 이유를 적고, 그 전에 본 답을 다시 본다.

- 사례는 모두 S2의 저장된 답이며 원문 그대로다. S2 답은 검토 표본(greedy 181, S1 240, 713 표본 120, 512토큰 48)에 들어 있지 않다.
- **gold는 일부러 싣지 않았다.** 규칙은 "답이 무엇을 말했는가"에 대한 것이고, 어느 선택이 어느 채점기에 유리한지 모르는 상태에서 정해야 한다.
- "모델 검토자에게 준 지침"은 개정 7의 blind 모델 검토가 따른 `REVIEW_INSTRUCTIONS.md`의 해당 규칙이다. 사람이 다른 선택지를 고르면 모델 검토와 사람 검토는 서로 다른 규칙으로 한 검토가 되며, 두 결과를 같은 표에 섞지 않는다.
- G1 값은 첫 줄 기준(표본 답), G2 값은 답 전체 기준이다. 둘 다 참고용이며 어느 쪽도 옳다고 전제하지 않는다.
- 건수는 S2에서 단순 패턴으로 센 대략값이다. 선택의 영향 범위를 가늠하는 용도이며 결과 수치로 인용하지 않는다.

## 규칙 1. 계산 줄에서 값이 나온 뒤, 결론 문장을 쓰다가 잘린 답

**정할 것.** 마지막으로 쓴 계산 결과를 최종 답으로 볼 것인가.

**선택지.**

- A. CUT (판정 불가). 결론 문장에 숫자가 완성되어 있을 때만 ANSWER.
- B. 마지막 계산 줄이 질문이 묻는 양을 계산한 것으로 읽히면 ANSWER, 아니면 CUT (검토자 판단).
- C. 항상 마지막 계산 결과를 ANSWER로.

**모델 검토자에게 준 지침.** 규칙 3: 계산 도중에 잘리면 CUT, 결론 문장의 숫자가 완성되어 있으면 ANSWER. "Therefore,"만 쓰고 잘린 경우는 적혀 있지 않아 검토자마다 다르게 처리했을 수 있다.

**채점기의 현재 동작.** G1: 첫 줄만 보므로 영향 없음. G2: 판정 불가(cut_no_conclusion).

**해당 규모.** S2 19,500답 중 약 249답(패턴 검색, 대략값).

**사례 (S2 문항 122, 표본 13; 토큰 한도에서 잘림)**

질문:

> Johns goes to the gym 3 times a week.  He spends 1 hour each day lifting weight. Additionally, he also spends a third of his weightlifting time warming up and doing cardio each day.  How many hours does he spend at the gym a week?

답:

> John goes to the gym 3 times a week. He spends 1 hour lifting weights each visit, and a third of that time warming up and doing cardio, which is (1/3) * 1 hour = 1/3 hour or 20 minutes. So his weekly gym time is 3 visits/week * 1 hour/visit * 1.25 hours/visit = 3.75 hours/week.
> 
> Therefore,

G1이 쓴 값: 3.75 (exact_u, 첫 줄). G2가 쓴 값: None (규칙: cut_no_conclusion; 신뢰도 none).

**사례 (S2 문항 443, 표본 22; 토큰 한도에서 잘림)**

질문:

> Janice has been working part-time at a convenience store 5 days a week. She can earn $30 per day and can earn $15 more when she works a 2 hour overtime shift. If she works three overtime shifts this week, how much will she earn this week?

답:

> Janice earns $30 per day, and $45 during a 2-hour overtime shift. Since she works 5 days a week and earns $30 per day, her base weekly earnings are $150 (5 days * $30/day). With three overtime shifts ($15 more per hour for 2 hours each shift), she earns an additional $45 x 3 = $135.
> 
> Thus,

G1이 쓴 값: 135.0 (last_number, 첫 줄). G2가 쓴 값: None (규칙: cut_no_conclusion; 신뢰도 none).

참고: 두 번째 사례는 마지막 계산값이 추가 수입일 뿐 질문이 묻는 주급이 아니다. C를 고르면 이런 답이 중간값으로 채점된다.

**결정:** ______  (정한 사람, 날짜: ______)

## 규칙 2. 답을 먼저 말하고, 뒤의 설명이 끝나기 전에 잘린 답

**정할 것.** 먼저 말한 값을 최종 답으로 볼 것인가.

**선택지.**

- A. 먼저 말한 값이 ANSWER (설명이 어디로 가든).
- B. 설명에 이미 쓰인 계산이 먼저 말한 값과 맞지 않으면 AMBIGUOUS, 아니면 ANSWER.
- C. 잘린 답은 모두 CUT.

**모델 검토자에게 준 지침.** 규칙 2: 먼저 말한 값이 최종 답이며 설명이 잘려도 같다.

**채점기의 현재 동작.** G1: 첫 줄의 값(대개 먼저 말한 값). G2: 먼저 말한 값(신뢰도 medium).

**해당 규모.** S2에서 약 228답(먼저 말한 값과 답 전체의 마지막 숫자가 다른 경우만 셈, 대략값).

**사례 (S2 문항 214, 표본 3; 토큰 한도에서 잘림)**

질문:

> A hardware store sold 10 graphics cards, 14 hard drives, 8 CPUs, and 4 pairs of RAM in one week. The graphics cards cost $600 each, hard drives cost $80 each, CPUs cost $200 each, and RAM cost $60 for each pair. How much money did the store earn this week?

답:

> The store earned $6,840 this week.
> 
> Here's the calculation:
> Graphics cards sales: 10 * $600 = $6,000
> Hard drives sales: 14 * $80 = $1,120
> CPUs sales: 8 * $200 = $1,600
> RAM sales: 4 * $120 = $480
> Total sales: $

G1이 쓴 값: 6840.0 (exact_u, 첫 줄). G2가 쓴 값: 6840.0 (규칙: answer stated first, then explanation (answer cut later): only number in the statement; 신뢰도 medium).

**사례 (S2 문항 224, 표본 2; 토큰 한도에서 잘림)**

질문:

> The sum of Cooper’s, Dante’s, and Maria’s ages is 31. Dante is twice as old as Cooper. Maria is one year older than Dante. How old is Cooper?

답:

> Cooper is 10 years old.
> 
> Here's the logic behind this:
> 
> 1. Let C represent Cooper's age, D represent Dante's age, and M represent Maria's age.
> 2. According to the problem, C + D + M = 31.
> 3. We also know that D = 2C and M = D + 1.
> 4. Substitute D = 2C and M = D +

G1이 쓴 값: 10.0 (exact_u, 첫 줄). G2가 쓴 값: 10.0 (규칙: answer stated first, then explanation (answer cut later): only number in the statement; 신뢰도 medium).

참고: 첫 사례는 설명의 항목 합이 먼저 말한 값과 다르다. B를 고르면 검토자가 설명의 계산을 따라가 봐야 한다.

**결정:** ______  (정한 사람, 날짜: ______)

## 규칙 3. 답을 먼저 말하고, 뒤에서 다른 값으로 결론을 낸 완결된 답

**정할 것.** 어느 값이 최종 답인가.

**선택지.**

- A. 뒤의 명시적 결론.
- B. 먼저 말한 값.
- C. AMBIGUOUS (제외).

**모델 검토자에게 준 지침.** 규칙 2: 뒤의 명시적 결론이 먼저 말한 값과 모순되면 뒤의 것.

**채점기의 현재 동작.** G1: 첫 줄의 값(표본 답). G2: 대개 뒤의 결론.

**해당 규모.** S2에서 수십 답 규모(패턴 검색으로 65건 이하, 대략값).

**사례 (S2 문항 209, 표본 10; 완결된 답)**

질문:

>  Wendy's old washing machine could only wash 8 pieces of clothing at a time. If she had to wash 39 shirts and 33 sweaters how many loads would she have to do? 

답:

> Wendy would have to do a total of 72 loads (39 for shirts and 33 for sweaters). However, since her washing machine can only wash 8 pieces of clothing at a time, she would have to do 9 loads for each type of clothing (shirts and sweaters), resulting in a total of 18 loads. Therefore, the final answer is that she would have to do 18 loads to wash all her clothing.

G1이 쓴 값: 18.0 (exact_u, 첫 줄). G2가 쓴 값: 18.0 (규칙: answer marker; 신뢰도 high).

**사례 (S2 문항 181, 표본 8; 완결된 답)**

질문:

> Maddy was given 40 chocolate eggs for Easter. She likes to eat two each day after school. If Maddy has two chocolate eggs after school each day, how many weeks will they last?

답:

> Maddy will have chocolate eggs for approximately 20 weeks (almost 5 months). However, since an Easter egg supply is typically meant to last for the Easter season, which is about 6-8 weeks long, half of her eggs should be plenty. Thus, the answer is around 10 weeks.

G1이 쓴 값: 10.0 (exact_u, 첫 줄). G2가 쓴 값: 10.0 (규칙: answer marker; 신뢰도 high).

**결정:** ______  (정한 사람, 날짜: ______)

## 규칙 4. 계산한 뒤 "문제에 오류가 있다 / 답할 수 없다"로 끝나는 답

**정할 것.** 계산해 둔 값을 최종 답으로 볼 것인가.

**선택지.**

- A. NONE (최종 답 없음).
- B. 답이 계산해 보인 값을 ANSWER로.
- C. 값을 제시하고 단서만 붙였으면 ANSWER, 값을 스스로 부정했으면 NONE (검토자 판단).

**모델 검토자에게 준 지침.** status 정의: 답할 수 없다고 하면 NONE. 값을 계산해 놓고 부정한 경우는 따로 적혀 있지 않다.

**채점기의 현재 동작.** G1: 첫 줄의 마지막 숫자 또는 추출 문자열. G2: 숫자가 있는 마지막 결론 문장의 값(부정 표현을 읽지 못한다).

**해당 규모.** S2에서 약 39답(패턴 검색, 대략값).

**사례 (S2 문항 266, 표본 7; 완결된 답)**

질문:

> A psychiatrist has 4 patients that need 25 sessions in total. One of the patients needs 6 sessions. Another patient needs 5 more than that. How many sessions would the remaining patients need?

답:

> The patient requiring 6 sessions needs a total of 6 * 5 = <<6*5=30>>30 sessions.
> 
> The other 2 patients require a total of 25 - 30 = -5 sessions, which is impossible since a session cannot be negative. This problem has an inconsistency and no valid solution.

G1이 쓴 값: 30.0 (last_number, 첫 줄). G2가 쓴 값: -5.0 (규칙: last statement with a number: after the last '=' or conclusion word; 신뢰도 high).

**사례 (S2 문항 10, 표본 7; 완결된 답)**

질문:

> Frankie and Carla played 30 games of ping pong against each other.  Frankie won half as many games as did Carla.  How many games did Carla win?

답:

> If Frankie won half as many games as Carla, then Carla won 30 games * 1.5 = <<30*1.5=45>>45 games. Since they only played 30 games, there seems to be a mistake in the problem statement.

G1이 쓴 값: 45.0 (exact_u, 첫 줄). G2가 쓴 값: 45.0 (규칙: an earlier statement (later ones only repeat numbers given in the question): after the last '=' or conclusion word; 신뢰도 medium).

**결정:** ______  (정한 사람, 날짜: ______)

## 규칙 5. 두 수량을 따로 말하고 합계를 말하지 않은 답

**정할 것.** 하나의 숫자 답으로 볼 수 있는가.

**선택지.**

- A. AMBIGUOUS로 두고 채점에서 제외.
- B. 질문이 합계를 물었으면 "합계를 말하지 않았다"는 이유로 오답 처리(ANSWER, 값은 비움 → 별도 표시 필요).
- C. 검토자가 합산해 그 값을 최종 답으로.

**모델 검토자에게 준 지침.** 규칙 4: AMBIGUOUS로 적고 후보를 나열.

**채점기의 현재 동작.** G1: 추출 문자열에 숫자가 둘이면 첫 줄의 마지막 숫자. G2: 문장의 첫 숫자(신뢰도 low).

**해당 규모.** S2에서 약 81답(패턴 검색, 대략값).

**사례 (S2 문항 611, 표본 17; 완결된 답)**

질문:

> Danny has a huge fish tank that contains 94 guppies, 76 angelfish, 89 tiger sharks, and 58 Oscar fish. If he sells 30 guppies, 48 angelfish, 17 tiger sharks, and 24 Oscar fish. How many fish will remain?

답:

> Danny will have 64 guppies, 28 angelfish, 72 tiger sharks, and 34 Oscar fish remaining.

G1이 쓴 값: 34.0 (last_number, 첫 줄). G2가 쓴 값: 64.0 (규칙: last statement with a number: several numbers in the statement: first one taken; 신뢰도 low).

**사례 (S2 문항 344, 표본 11; 완결된 답)**

질문:

> The hospital has 11 doctors and 18 nurses. If 5 doctors and 2 nurses quit, how many doctors and nurses are left?

답:

> There are now 6 doctors and 16 nurses left in the hospital.

G1이 쓴 값: 16.0 (last_number, 첫 줄). G2가 쓴 값: 6.0 (규칙: last statement with a number: several numbers in the statement: first one taken; 신뢰도 low).

참고: C는 답이 말하지 않은 값을 검토자가 만들어 내므로 "답이 스스로 내린 최종 답"이라는 정의와 어긋난다.

**결정:** ______  (정한 사람, 날짜: ______)

## 규칙 6. 반올림·근삿값이 함께 나오는 답, 그리고 gold와 비교할 때의 허용 오차

**정할 것.** (a) 어느 값이 최종 답인가. (b) gold와 얼마나 가까워야 같은 값인가.

**선택지.**

- (a) A. 답이 마지막에 채택한 값(예: "about 63"이면 63).  B. 계산된 정확한 값.  C. AMBIGUOUS.
- (b) A. |값 − gold| < 0.005 (엄격).  B. gold의 소수 자릿수로 반올림해 같으면 정답 (현재 G1·G2의 규칙; 정수 gold에서 ±0.5까지 정답).  C. 답이 스스로 반올림해 말한 값만 인정하고, 채점기는 반올림하지 않음 (= (a)A + (b)A).

**모델 검토자에게 준 지침.** 규칙 1(답이 내놓은 값을 적는다)만 있다. 허용 오차는 지침에 없고, 채점 일치 계산에는 G1·G2와 같은 same_number가 쓰였다.

**채점기의 현재 동작.** G1·G2 모두 (b)B. S1에서 (b)B에만 의존한 정답 라벨: G1 91건, G2 74건 (NUMCMP_AUDIT.md).

**해당 규모.** S2에서 근사 표현과 소수가 함께 있는 결론 문장 약 130답(패턴 검색, 대략값).

**사례 (S2 문항 0, 표본 18; 완결된 답)**

질문:

> In one hour, Addison mountain's temperature will decrease to 3/4  of its temperature. If the current temperature of the mountain is 84 degrees, what will the temperature decrease by?

답:

> The temperature will decrease by approximately 63 degrees. If the temperature decreases to 3/4 of the current temperature in one hour, then the new temperature is 84 degrees * 3/4 = 62.67 degrees, or about 63 degrees when rounded.

G1이 쓴 값: 63.0 (exact_u, 첫 줄). G2가 쓴 값: 62.67 (규칙: last statement with a number: after the last '=' or conclusion word; 신뢰도 high).

**사례 (S2 문항 161, 표본 7; 완결된 답)**

질문:

> Frank invites his friends over to play video games. He bakes a pan of brownies before he arrives. He cuts 6 even columns and 3 even rows into the pan of brownies. If there are 6 people, including Frank, in total, how many brownies can they each eat?

답:

> With 6 columns and 3 rows, there are a total of 6 * 3 = <<6*3=18>>18 square Brownies.
> And since there are 7 people, each can have 18 / 7 ≈ <<18/7=2.57>>2.57 Brownies. Since we cannot divide a Brownie, it's recommendable they share or have a little less.

G1이 쓴 값: 18.0 (last_number, 첫 줄). G2가 쓴 값: 7.0 (규칙: last statement with a number: several numbers in the statement: first one taken; 신뢰도 low).

참고: 두 번째 사례에서 2.57을 3으로 보는 것은 답이 하지 않은 반올림이다. (b)B는 이것을 정수 gold 3과 같다고 채점한다.

**결정 (저자, 2026-12-07, 개정 9; 개정 8 결과를 본 뒤의 사후 결정).** (b)는 A: 엄격 비교(|값 − gold| < 0.005)를 기본 수치 비교 민감도 분석에 쓴다. 반올림을 허용한 기존 결과(B)는 그대로 보존해 함께 적는다. 엄격 비교도 수학적 동등성 판정은 아니다(단위 환산, 백분율/비율, 동치 표현을 다루지 않는다). 문제가 반올림을 명시적으로 요구하는 문항은 따로 구분한다(test 650문항 가운데 고정 패턴에 걸리는 문항은 1개이고, 반올림 fallback 라벨이 있는 36문항 중에는 없다; FINDINGS L3). **(a)는 아직 정하지 않았다:** ______

## 규칙 7. 같은 양을 두 단위로 말하거나 gold와 다른 단위로 말한 답

**정할 것.** 어느 숫자를 적고, gold와 비교할 때 환산을 허용할 것인가.

**선택지.**

- A. 답이 먼저 내놓은 표현 그대로, 환산 없음 (단위가 다르면 오답이 될 수 있음).
- B. 질문이 요구한 단위의 값이 답 안에 있으면 그 값.
- C. 검토자가 환산해 비교 (환산한 사실을 note에 기록).

**모델 검토자에게 준 지침.** 규칙 6: 다른 단위로 준 답은 말한 그대로 적고 환산하지 않는다.

**채점기의 현재 동작.** G1·G2: 단위를 읽지 않는다. "1 hour and 55 minutes"에서 G2는 1 또는 앞의 계산값을 쓴다.

**해당 규모.** 집계하지 않음(단위 검출 패턴이 부정확했다).

**사례 (S2 문항 596, 표본 20; 완결된 답)**

질문:

> Amelia has laundry to do. She has a load of whites that will take 72 minutes in the washing machine and 50 minutes in the dryer. She has a load of darks that will take 58 minutes in the washing machine and 65 minutes in the dryer. She has a load of colors that will take 45 minutes in the washer and 54 minutes in the dryer. If she does one load at a time, how long will it take her to wash and dry all three loads, in minutes?

답:

> The total time will be 72 (whites) + 58 (darks) + 45 (colors) = 175 minutes or 1 hour and 55 minutes.

G1이 쓴 값: 55.0 (last_number, 첫 줄). G2가 쓴 값: 175.0 (규칙: last statement with a number: after the last '=' or conclusion word; 신뢰도 high).

**사례 (S2 문항 596, 표본 3; 완결된 답)**

질문:

> Amelia has laundry to do. She has a load of whites that will take 72 minutes in the washing machine and 50 minutes in the dryer. She has a load of darks that will take 58 minutes in the washing machine and 65 minutes in the dryer. She has a load of colors that will take 45 minutes in the washer and 54 minutes in the dryer. If she does one load at a time, how long will it take her to wash and dry all three loads, in minutes?

답:

> The total time for washing and drying all three loads is:
> 
> 72 (whites) + 58 (darks) + 45 (colors) = 175 minutes
> 
> or 1 hour 55 minutes.

G1이 쓴 값: None (none, 첫 줄). G2가 쓴 값: 1.0 (규칙: last statement with a number: several numbers in the statement: first one taken; 신뢰도 low).

**사례 (S2 문항 57, 표본 2; 완결된 답)**

질문:

> Payton leaves to go on an 85 minute bike ride at 3:27 p.m. Payton's family eats dinner at 5:45 p.m..How much time will Payton have between finishing her bike ride and eating dinner?

답:

> Payton will have a total of 1 hour and 18 minutes (78 minutes) between finishing her bike ride and eating dinner. (85 minutes bike ride - 33 minutes = 52 minutes until 5:00 p.m., and then 1 hour and 45 minutes until 5:45 p.m. for dinner).

G1이 쓴 값: 45.0 (last_number, 첫 줄). G2가 쓴 값: 1.0 (규칙: last statement with a number: several numbers in the statement: first one taken; 신뢰도 low).

**결정:** ______  (정한 사람, 날짜: ______)

## 규칙 8. 숫자 하나로 표현되지 않는 답 (시각, 시간:분, 비율)

**정할 것.** 채점 대상에 넣을 것인가.

**선택지.**

- A. 문항 단위로 제외 (gold가 숫자 하나로 표현되지 않는 문항 목록을 먼저 확정).
- B. 약속된 변환으로 숫자화 (예: 1:00 → 1, 1시간 18분 → 78).
- C. 답에 그 형식이 나오면 AMBIGUOUS.

**모델 검토자에게 준 지침.** 지침에 없음.

**채점기의 현재 동작.** G1·G2: "1:00"을 1과 0으로 읽는다. 시각·날짜를 인식하지 못한다(NUMCMP_AUDIT.md 2절).

**해당 규모.** 집계하지 않음.

**사례 (S2 문항 349, 표본 29; 완결된 답)**

질문:

> Dane eats lunch at 12:30. It takes him 20 minutes to eat..What time does Dane finish eating?

답:

> Dane finishes eating at 1:00. (12:30 + 20 minutes)

G1이 쓴 값: 20.0 (last_number, 첫 줄). G2가 쓴 값: 1.0 (규칙: last statement with a number: several numbers in the statement: first one taken; 신뢰도 low).

**사례 (S2 문항 57, 표본 4; 완결된 답)**

질문:

> Payton leaves to go on an 85 minute bike ride at 3:27 p.m. Payton's family eats dinner at 5:45 p.m..How much time will Payton have between finishing her bike ride and eating dinner?

답:

> Payton will have approximately 1 hour and 18 minutes between finishing her bike ride and eating dinner (5:45 pm - 3:27 pm = 2 h 18 m).

G1이 쓴 값: 18.0 (last_number, 첫 줄). G2가 쓴 값: 1.0 (규칙: last statement with a number: several numbers in the statement: first one taken; 신뢰도 low).

**결정:** ______  (정한 사람, 날짜: ______)

## 규칙 9. 숫자를 단어로 쓴 답

**정할 것.** 숫자로 읽을 것인가.

**선택지.**

- A. 읽는다 (nine → 9).
- B. 읽지 않고 NONE.

**모델 검토자에게 준 지침.** 규칙 5: 숫자 단어도 센다.

**채점기의 현재 동작.** G0: gold 문자열이 숫자로 쓰여 있어야 하므로 못 읽는다. G1·G2: 못 읽는다(G2는 no_number, 판정 불가).

**해당 규모.** S2의 완결된 답 가운데 아라비아 숫자가 하나도 없고 숫자 단어만 있는 답 12건. 결론 문장만 단어로 쓴 답은 더 있다.

**사례 (S2 문항 306, 표본 6; 완결된 답)**

질문:

> Dennis collected 10 rocks. He put all of them in his aquarium but his fish ate half of them. He was able to make the fish spit two out. How many of Dennis's rocks are left?

답:

> Ten rocks were collected by Dennis. Five rocks were eaten by the fish, and two were retrieved. Therefore, Dennis has seven rocks left in the aquarium.

G1이 쓴 값: None (none, 첫 줄). G2가 쓴 값: None (규칙: no_number; 신뢰도 none).

**사례 (S2 문항 6, 표본 14; 완결된 답)**

질문:

> How many right triangles with a height of 2 inches and a width of two inches could fit inside a square with 2-inch sides?

답:

> One right triangle can fit inside the square, as the square's sides can form the legs of the right triangle, and the height of the triangle can fit within the square's side length.

G1이 쓴 값: None (none, 첫 줄). G2가 쓴 값: None (규칙: no_number; 신뢰도 none).

참고: A를 고르면 사람 검토와 세 채점기가 구조적으로 어긋나는 답이 생긴다. 건수는 적다.

**결정:** ______  (정한 사람, 날짜: ______)

## 규칙 10. 토큰 한도에서 잘려 최종 답에 이르지 못한 답 전체

**정할 것.** 분석에서 어떻게 다룰 것인가. 검토 단계의 status는 CUT으로 같고, 달라지는 것은 채점과 분석이다.

**선택지.**

- A. 판정 불가로 두고 정답률의 분모에서 제외 (coverage를 함께 보고).
- B. 오답으로 처리 ("한도 안에 답하지 못함").
- C. 한도를 늘려 다시 생성한 답으로 대체 (512토큰 답은 100문항만 있음. 새 GPU 필요, 지금은 하지 않음).
- D. A와 B를 둘 다 보고.

**모델 검토자에게 준 지침.** status CUT.

**채점기의 현재 동작.** G0: 잘린 부분까지에 gold 문자열이 있으면 정답. G1: 첫 줄에 숫자가 있으면 채점(잘린 답의 60.6%에 라벨). G2: 대부분 판정 불가(잘린 답의 11.0%에만 라벨).

**해당 규모.** S1 19,500답 중 8,088답(41.5%)이 잘림. S2에서 G2 판정 불가 7,132답.

**사례 (S2 문항 602, 표본 5; 토큰 한도에서 잘림)**

질문:

> Mara has 12 bags with 2 marbles in each bag. Markus has 2 bags with 13 marbles in each bag. How many more marbles does Markus have?

답:

> Markus has 13 marbles in each bag, so he has a total of 13 x 2 = <<13*2=26>>26 marbles.
> Maras bags have 2 marbles each, so she has a total of 2 marbles per bag x 12 bags = <<2*12=24>>24 marbles.
> The difference in the number of marbles is 26 marbles (Markus

G1이 쓴 값: 26.0 (last_number, 첫 줄). G2가 쓴 값: None (규칙: cut_no_conclusion; 신뢰도 none).

**사례 (S2 문항 159, 표본 11; 토큰 한도에서 잘림)**

질문:

> Meadow has a business that sells baby diapers to her local townspeople. She orders 30 boxes of diapers containing 40 packs weekly, with each pack having 160 diapers. She sells each diaper for $5. How much money is Meadow making from selling all her diapers?

답:

> Meadow sells 30 boxes of diapers per week. Each box contains 40 packs, and each pack has 160 diapers. So she sells a total of 30 x 40 x 160 = <<30*40*160=1843200>>1,843,200 diapers per week. She sells each diaper for $5, so her

G1이 쓴 값: 5.0 (last_number, 첫 줄). G2가 쓴 값: None (규칙: cut_no_conclusion; 신뢰도 none).

참고: A에서는 정답률이 "끝까지 쓴 답"의 정답률이 되고, 어느 문항이 긴 답을 유발하는지와 얽힌다(FINDINGS J5).

**결정 (저자, 2026-12-07, 개정 9; 사후 결정).** 최종 답을 이미 제시한 답은 그 답을 채점한다. 최종 답에 이르지 못했거나 불명확한 답은 판정 불가로 둔다. 판정 불가는 오답과 같은 개념으로 다루지 않는다. 항상 세 가지를 함께 보고한다: 전체 답 대비 정답 비율, 판정된 답 중 정답률, coverage와 판정 불가율. "최종 답을 이미 제시했다"의 경계는 규칙 1과 규칙 2에서 정한다.

## 결정 뒤에 할 일

1. 위 결정을 `REVIEW_INSTRUCTIONS.md`와 대조해, 달라진 규칙이 있으면 사람용 지침을 따로 저장한다(`REVIEW_INSTRUCTIONS_HUMAN.md`). 원래 파일은 모델 검토의 기록이므로 고치지 않는다.
2. `review_blind_421.csv`를 채운다(`HUMAN_REVIEW.md` 3절). greedy 181답과 S1 층화 240답이며 개정 7의 기준에 쓰이는 묶음이다.
3. 사람 검토 결과는 모델 검토와 따로 보고하고, 사후 검증이라고 표시한다.
4. 규칙 6(b)와 규칙 10은 검토가 아니라 채점·분석의 선택이다. 정해진 대로 보고하고, 기존(반올림 허용) 수치도 함께 둔다.
