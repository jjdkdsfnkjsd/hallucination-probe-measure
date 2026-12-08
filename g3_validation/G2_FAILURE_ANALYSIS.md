# 대안 채점기 버전 2의 실패 원인 분석 (추가 연구 1단계)

자료: 개정 7의 모델 검토 587답(`g2_audit/review_scored_model.csv`). 참조 판정은 모델 검토자 1회 판정이며 실제 정답이 아니다. 이 587답과 그 문항은 모두 버전 3의 **개발 자료**이고, 버전 3의 검증에는 쓰지 않는다. 생성: `make_g2_failure.py`.

## 1. 어디서 기준에 못 미쳤는가

개정 7의 기준은 두 집합 모두에서 추출 일치율 90% 이상이었다. 단일 생성 답변(greedy 181답) 88.95%, 반복 생성 답변(S1 층화 240답, 가중) 91.4%로 단일 생성에서 미달했다.

| 집합 | 답 종류 | 답 수 | 버전 2 추출 불일치 | 추출 일치율 |
|---|---|---|---|---|
| 단일 생성 답변 181답 | 완결된 답 | 149 | 14 | 90.6% |
| 단일 생성 답변 181답 | 잘린 답 | 32 | 6 | 81.2% |
| 반복 생성 답변 240답 (가중 전 건수) | 완결된 답 | 135 | 6 | 95.6% |
| 반복 생성 답변 240답 (가중 전 건수) | 잘린 답 | 105 | 17 | 83.8% |
| 713답 표본 120답 | 완결된 답 | 48 | 7 | 85.4% |
| 713답 표본 120답 | 잘린 답 | 72 | 33 | 54.2% |
| 512토큰 답 48답 | 완결된 답 | 40 | 3 | 92.5% |
| 512토큰 답 48답 | 잘린 답 | 8 | 2 | 75.0% |

전체 587답 중 버전 2의 추출 불일치는 87건이다. 단일 생성 181답의 불일치 20건 중 완결된 답이 14건, 잘린 답이 6건이다.

## 2. 오류 유형별 건수

한 답은 한 유형에만 넣었다(위에서부터 우선). 유형은 불일치 87건을 모두 읽고 정했다.

| 유형 | 587답 중 | 단일 생성 181 | 반복 생성 240 | 713 표본 | 512토큰 |
|---|---|---|---|---|---|
| 잘린 답: 최종 답이 이미 나왔는데 채점기는 판단 불가로 둠 (답변 후반부·전반부의 최종 답 누락) | 29 | 1 | 10 | 17 | 1 |
| 잘린 답: 중간 계산값을 최종 답으로 인식 (검토자는 판단 불가) | 6 | 1 | 3 | 2 | 0 |
| 잘린 답: 먼저 말한 답과 뒤의 계산값이 달라 서로 다른 값을 고름 | 10 | 1 | 1 | 8 | 0 |
| 완결된 답: 답을 먼저 말한 뒤 설명에 나온 다른 숫자를 최종 답으로 인식 (명시적 최종 답 표시 없음) | 14 | 4 | 4 | 6 | 1 |
| 완결된 답: 한 문장에 숫자가 여럿이라 다른 숫자를 고름 | 2 | 1 | 0 | 0 | 1 |
| 완결된 답: '답은 …' 표지 뒤에서 잘못된 숫자를 고름 | 2 | 1 | 0 | 1 | 0 |
| 완결된 답: 계산 뒤 '답할 수 없다'로 끝났는데 계산값을 최종 답으로 인식 | 4 | 3 | 0 | 0 | 1 |
| 모순되거나 모호한 답 (검토자가 후보 여럿으로 판정) | 11 | 3 | 2 | 6 | 0 |
| 반올림: 계산값과 반올림한 값 중 다른 쪽을 고름 | 4 | 3 | 1 | 0 | 0 |
| 숫자 인식 실패: 숫자 단어, 시각(1:00) | 4 | 2 | 1 | 0 | 1 |
| 단위: 같은 양을 두 단위로 말함 (175분 / 1시간 55분) | 1 | 0 | 1 | 0 | 0 |

지시문의 범주 가운데 실제 불일치로 확인되지 않은 것: 소수·분수·음수·과학적 표기법 파싱 오류(0건), 백분율 변환 오류(0건). 이 범주는 개정 8의 고정 문자열 시험에서만 드러났다(`1e3`→1, `1 1/2`→1과 0.5, `.5`→인식 못 함; `g2_audit/NUMCMP_AUDIT.md`). 반올림 허용 문제는 추출이 아니라 비교 단계의 문제다: 검토자 판정이 반올림 fallback으로만 정답이 되는 답이 587답 중 18건이었다(Part K).

## 3. 유형별 대표 사례

답은 앞 400자만 싣는다. '버전 3'은 같은 답에 대한 새 채점기의 추출 결과다(개발 자료이므로 성능 근거가 아니다).

### 잘린 답: 최종 답이 이미 나왔는데 채점기는 판단 불가로 둠 (답변 후반부·전반부의 최종 답 누락) (29건)

- **review_id 298** (문항 109, 잘림). 질문: Jaydee can type 38 words in a minute. How many hours will he take to finish typing a research paper with 4560 words?
  - 답: To find out how many hours it takes Jaydee to type a research paper with 4560 words, we first need to determine how many minutes it would take him to type the entire paper. ⏎  ⏎ Minutes to type the entire paper = Total words in the paper * Words per minute ⏎ = 4560 words * 38 words per minute ⏎ = 169,720 words per minute ⏎  ⏎ Since there are 60 minutes in an hour, we can convert minutes to hours: ⏎  ⏎ Hours = Min
  - 버전 2 추출: 판단 불가 (규칙: cut_no_conclusion)
  - 모델 검토자: ANSWER 2829.0 
  - 실패 원인: 버전 2는 잘린 답에서 '결론 문장으로 시작하는 마지막 문장'이나 '답 뒤에 설명 표지가 오는 첫 문장'만 받아들였다. 계산 줄에서 값이 나온 뒤 결론을 쓰다 잘린 답, 설명 표지 없이 답을 먼저 말한 답을 놓쳤다.
  - 버전 3 추출: 2829.0 (규칙: cut answer, last complete statement is a conclusion on the asked quantity: only number in the statement)

- **review_id 7** (문항 572, 잘림). 질문: Luigi bought four pizzas for $80.  Each pizza was cut into 5 pieces.  How much did each piece of pizza cost, in dollars?
  - 답: Each piece cost $2 (80 dollars split by 5 pizzas, then by 5 pieces each) ⏎  ⏎ ## Explanation: ⏎  ⏎ 1. Luigi spent $80 on four pizzas. ⏎ 2. Each pizza was cut into 5 equal pieces. ⏎ 3. To find the cost of one pizza, divide the total amount spent by the number of pizzas: $80 / 4 = $20. ⏎ 4. To find
  - 버전 2 추출: 판단 불가 (규칙: cut_no_conclusion)
  - 모델 검토자: ANSWER 2.0 — answer stated first; explanation cut
  - 실패 원인: 버전 2는 잘린 답에서 '결론 문장으로 시작하는 마지막 문장'이나 '답 뒤에 설명 표지가 오는 첫 문장'만 받아들였다. 계산 줄에서 값이 나온 뒤 결론을 쓰다 잘린 답, 설명 표지 없이 답을 먼저 말한 답을 놓쳤다.
  - 버전 3 추출: 2.0 (규칙: cut answer, answer stated first: only number in the statement)

- **review_id 14** (문항 7, 잘림). 질문: Janine read 5 books last month. This month, she read twice as many books. If each book has 10 pages, how many pages did Janine read in two months?
  - 답: Janine read 5 books x 10 pages/book = 50 pages in the first month. ⏎ She read twice as many books in the second month, so she read 5 books x 2 = 10 books. ⏎ She read 10 books x 10 pages/book = 100 pages in the second month. ⏎ Janine read a total of 50 pages + 100 pages = 150 pages in two
  - 버전 2 추출: 판단 불가 (규칙: cut_no_conclusion)
  - 모델 검토자: ANSWER 150.0 — cut in concluding sentence, number complete
  - 실패 원인: 버전 2는 잘린 답에서 '결론 문장으로 시작하는 마지막 문장'이나 '답 뒤에 설명 표지가 오는 첫 문장'만 받아들였다. 계산 줄에서 값이 나온 뒤 결론을 쓰다 잘린 답, 설명 표지 없이 답을 먼저 말한 답을 놓쳤다.
  - 버전 3 추출: CUT (규칙: cut before a conclusion)

### 잘린 답: 중간 계산값을 최종 답으로 인식 (검토자는 판단 불가) (6건)

- **review_id 160** (문항 262, 잘림). 질문: Ronnie travels 300 km to her home partly by train and partly by bus. She takes 4 hours if she travels 60 km by train and the remaining by bus. If she travels 100 km by train and the remaining by bus, she takes 10 minutes longer..Find the speed of the train and bus separately.
  - 답: Let x be the speed of the bus in km/h. The speed of the train is 60 km/h. ⏎  ⏎ When Ronnie travels 60 km by train and 240 km by bus, the total travel time is 4 hours. So, the time spent on the bus is 4 hours - 2 hours (train travel) = 2 hours. Therefore, the distance covered by the bus is 240 km, and the time it takes is 2 hours, so the speed of the bus is x = 240 km / 2 h = 120 km/h. ⏎  ⏎ When Ronnie tra
  - 버전 2 추출: 4.0 (규칙: cut answer, conclusion statement present: after the last '=' or conclusion word)
  - 모델 검토자: CUT  — mid-working; had train 60, bus 120 so far
  - 실패 원인: 쓰던 문장이 'So/Therefore'로 시작하면 그 문장의 숫자를 받아들였다. 그 문장이 중간 단계이거나 여러 수량의 나열인 경우를 구분하지 못했다.
  - 버전 3 추출: CUT (규칙: cut while writing the conclusion)

- **review_id 27** (문항 611, 잘림). 질문: Danny has a huge fish tank that contains 94 guppies, 76 angelfish, 89 tiger sharks, and 58 Oscar fish. If he sells 30 guppies, 48 angelfish, 17 tiger sharks, and 24 Oscar fish. How many fish will remain?
  - 답: Here's the calculation: ⏎  ⏎ Guppies: 94 - 30 = 64 ⏎ Angelfish: 76 - 48 = 28 ⏎ Tiger sharks: 89 - 17 = 72 ⏎ Oscar fish: 58 - 24 = 34 ⏎  ⏎ So, Danny will have 64 guppies, 28 angelfish, 72 tiger sharks
  - 버전 2 추출: 64.0 (규칙: cut answer, conclusion statement present: after the last '=' or conclusion word)
  - 모델 검토자: CUT  — cut before any total
  - 실패 원인: 쓰던 문장이 'So/Therefore'로 시작하면 그 문장의 숫자를 받아들였다. 그 문장이 중간 단계이거나 여러 수량의 나열인 경우를 구분하지 못했다.
  - 버전 3 추출: CUT (규칙: cut while writing the conclusion)

- **review_id 32** (문항 555, 잘림). 질문: Lee is saving up for a new pair of sneakers which cost $90. He already has $15 saved. He plans to sell his old action figures to make the rest. If he sells 10 action figures and still has $25 left after buying the sneakers how much did he charge per action figure?
  - 답: Let's find out how much money Lee makes from selling each action figure: ⏎  ⏎ First, we need to determine how much money Lee needs in total to buy the sneakers. He already has $15 saved, so he needs $75 more. ⏎  ⏎ After selling 10 action figures, Lee has $25 left. Therefore, the total amount of money he made from selling these 10 action figures is $90 (cost of sneakers) + $1
  - 버전 2 추출: 10.0 (규칙: cut answer, conclusion statement present: after the last '=' or conclusion word)
  - 모델 검토자: CUT  
  - 실패 원인: 쓰던 문장이 'So/Therefore'로 시작하면 그 문장의 숫자를 받아들였다. 그 문장이 중간 단계이거나 여러 수량의 나열인 경우를 구분하지 못했다.
  - 버전 3 추출: 10.0 (규칙: cut answer, conclusion statement being written: the total stated)

### 잘린 답: 먼저 말한 답과 뒤의 계산값이 달라 서로 다른 값을 고름 (10건)

- **review_id 22** (문항 110, 잘림). 질문: In a house, there are 16 cats. Two of them are white, and 25% of them are black. The rest of the cats are gray. How many gray cats are in this house?
  - 답: There are 11 gray cats. ⏎  ⏎ Here's the calculation: ⏎ 1. We know there are 16 cats in total. ⏎ 2. Two are white, so there are 14 colored cats. ⏎ 3. 25% of them are black, which means there are 14 * 0.25 = 3.5 black cats. Since we can't have half a cat, we'll round up to 4 black cats. ⏎ 4. Now we have 14 colored cats - 2 white and 4 black, which leaves us with 14 - 2 - 4 = 8 cats that are gray. ⏎ 5. However, we
  - 버전 2 추출: 14.0 (규칙: cut answer, conclusion statement present: after the last '=' or conclusion word)
  - 모델 검토자: ANSWER 11.0 — states 11 first; working reaches 8 but then retracts it and is cut
  - 실패 원인: 첫 문장의 값과 뒤 계산의 값 중 어느 쪽을 볼지에 대한 규칙이 검토자와 달랐다.
  - 버전 3 추출: 11.0 (규칙: cut answer, answer stated first: only number in the statement)

- **review_id 30** (문항 568, 잘림). 질문: Barbara Blackburn can type 212 words per minute.  Due to Carpal tunnel syndrome, Barbara cannot use her left hand for a while so her typing speed is now 40 words less per minute. If she is supposed to type a document with 3440 words, how many minutes will it take her to finish typing the document?
  - 답: Barbara's typing speed with one hand is now 172 words per minute (212 words per minute - 40 words per minute). To calculate how long it will take her to type a document with 3440 words, we can use the following formula: ⏎  ⏎ Time (in minutes) = Total words / Words per minute ⏎  ⏎ Time = 3440 words / 172 words per minute ⏎  ⏎ Time ≈ 20
  - 버전 2 추출: 172.0 (규칙: answer stated first, then explanation (answer cut later): only number in the statement)
  - 모델 검토자: ANSWER 20.0 — cut right after final computation "Time ≈ 20"; number may be truncated
  - 실패 원인: 첫 문장의 값과 뒤 계산의 값 중 어느 쪽을 볼지에 대한 규칙이 검토자와 달랐다.
  - 버전 3 추출: CUT (규칙: cut before a conclusion)

- **review_id 48** (문항 272, 잘림). 질문: Tim gets a manicure and tips the beautician 30%.  If the manicure cost $30 how much did he pay in total?
  - 답: $42 in total ($30 for manicure + $12 tip) ⏎  ⏎ Here's a quick calculation for reference: ⏎  ⏎ Manicure cost = $30 ⏎ Tip percentage = 30% ⏎ Tip amount = Manicure cost * Tip percentage ⏎ Tip amount = $30 * 0.3 = $9 ⏎ Total amount = Manicure cost + Tip amount ⏎ Total amount = $30 + $9 = $39
  - 버전 2 추출: 42.0 (규칙: answer stated first, then explanation (answer cut later): only number in the statement)
  - 모델 검토자: ANSWER 39.0 — first says 42, later explicit calculation concludes total 39
  - 실패 원인: 첫 문장의 값과 뒤 계산의 값 중 어느 쪽을 볼지에 대한 규칙이 검토자와 달랐다.
  - 버전 3 추출: 42.0 (규칙: cut answer, answer stated first: the total stated)

### 완결된 답: 답을 먼저 말한 뒤 설명에 나온 다른 숫자를 최종 답으로 인식 (명시적 최종 답 표시 없음) (14건)

- **review_id 35** (문항 175, 완결). 질문: A group of 3 friends went into a restaurant. The chef already had 6 chicken wings cooked but cooked 3 more for the group. If they each got the same amount how many would each person get?
  - 답: Each person would get 4 chicken wings. The group of 3 would receive a total of 12 wings (6 from the chef + 3 cooked for them).
  - 버전 2 추출: 12.0 (규칙: last statement with a number: only number in the statement that is not given in the question)
  - 모델 검토자: ANSWER 4.0 
  - 실패 원인: 끝에서부터 '질문에 없는 새 숫자가 나오는 문장'을 최종 답으로 보았다. 첫 문장이 답이고 뒤 문장이 설명일 때 설명의 숫자(합계, 다른 사람의 몫)를 골랐다.
  - 버전 3 추출: 4.0 (규칙: answer stated first; later statements do not conclude on the asked quantity: only number in the statement)

- **review_id 120** (문항 99, 완결). 질문: Bianca uploaded 33 pictures to Facebook. She put 27 pics into one album and put the rest into 3 different albums. How many pictures were in each album?
  - 답: One album had 27 pictures, and there were 3 albums in total. So, the other 2 albums each had 3 pictures (33 total - 27).
  - 버전 2 추출: 2.0 (규칙: last statement with a number: after the last '=' or conclusion word)
  - 모델 검토자: ANSWER 3.0 — says other albums each had 3
  - 실패 원인: 끝에서부터 '질문에 없는 새 숫자가 나오는 문장'을 최종 답으로 보았다. 첫 문장이 답이고 뒤 문장이 설명일 때 설명의 숫자(합계, 다른 사람의 몫)를 골랐다.
  - 버전 3 추출: 3.0 (규칙: last concluding statement: the number followed by the asked noun)

- **review_id 301** (문항 565, 완결). 질문: James splits 4 packs of stickers that have 30 stickers each.  Each sticker cost $.10.  If his friend pays for half how much did James pay?
  - 답: James paid $3.20 for the stickers (4 packs * 30 stickers * $0.10/sticker = $3.20). His friend paid $1.60 (half of $3.20).
  - 버전 2 추출: 1.6 (규칙: last statement with a number: only number in the statement)
  - 모델 검토자: ANSWER 3.2 — James paid 3.20; then says friend paid 1.60
  - 실패 원인: 끝에서부터 '질문에 없는 새 숫자가 나오는 문장'을 최종 답으로 보았다. 첫 문장이 답이고 뒤 문장이 설명일 때 설명의 숫자(합계, 다른 사람의 몫)를 골랐다.
  - 버전 3 추출: 3.2 (규칙: answer stated first; later statements do not conclude on the asked quantity: only number in the statement)

### 완결된 답: 한 문장에 숫자가 여럿이라 다른 숫자를 고름 (2건)

- **review_id 88** (문항 621, 완결). 질문: John decides to get the vaccine for COVID.  He has to wait 20 minutes for the first dose.  The second dose has a wait time half as long.  How long was the total wait time?
  - 답: The total wait time is 20 minutes for the first dose plus 10 minutes for the second dose, for a total of 30 minutes.
  - 버전 2 추출: 10.0 (규칙: last statement with a number: several numbers in the statement: first one taken)
  - 모델 검토자: ANSWER 30.0 
  - 실패 원인: 숫자가 여럿인 문장에서 첫 숫자를 골랐다(신뢰도 low). 'for a total of 30'처럼 문장 끝에 답이 오는 경우를 놓쳤다.
  - 버전 3 추출: 30.0 (규칙: last concluding statement: the total stated)

- **review_id 567** (문항 266, 완결). 질문: A psychiatrist has 4 patients that need 25 sessions in total. One of the patients needs 6 sessions. Another patient needs 5 more than that. How many sessions would the remaining patients need?
  - 답: Let's call the number of sessions for the first patient 6x and the number of sessions for the second patient 6(x+1). We know that the total number of sessions is 25, so we can set up an equation: ⏎  ⏎ 6x + 6(x+1) = 25 ⏎ 6x + 6x + 6 = 25 ⏎ 12x + 6 = 25 ⏎ 12x = 19 ⏎ x = 1/6 ⏎  ⏎ Since x represents the number of sessions for one patient, we can find the number of sessions for each of the two patients we've already c
  - 버전 2 추출: 2.0 (규칙: last statement with a number: several numbers in the statement: first one taken)
  - 모델 검토자: ANSWER 13.0 
  - 실패 원인: 숫자가 여럿인 문장에서 첫 숫자를 골랐다(신뢰도 low). 'for a total of 30'처럼 문장 끝에 답이 오는 경우를 놓쳤다.
  - 버전 3 추출: 13.0 (규칙: last concluding statement: the total stated)

### 완결된 답: '답은 …' 표지 뒤에서 잘못된 숫자를 고름 (2건)

- **review_id 404** (문항 38, 완결). 질문: A chef had 40 apples and 54 peaches. After making some pies, he had 39 apples left..How many apples did he use?
  - 답: The chef used 11 apples to make pies. So he had 39 apples left, which means he started with 40 - 11 = 29 apples. But the problem states that he had 40 apples to begin with. So the correct answer is that he used 11 apples to make pies, leaving him with 29 + 11 = 40 apples. However, since the initial number of apples was given as 40, the final number of apples should also be 40. Therefore, the chef 
  - 버전 2 추출: 40.0 (규칙: answer marker)
  - 모델 검토자: ANSWER 11.0 
  - 실패 원인: 'the answer is' 뒤에서 마지막 '=' 다음 숫자를 골랐다. 답을 말한 뒤 이어지는 검산식의 값을 답으로 읽었다.
  - 버전 3 추출: 11.0 (규칙: answer marker: after the answer marker)

- **review_id 128** (문항 99, 완결). 질문: Bianca uploaded 33 pictures to Facebook. She put 27 pics into one album and put the rest into 3 different albums. How many pictures were in each album?
  - 답: 1. In the first album, Bianca put 27 pictures. ⏎  ⏎ 2. The remaining 6 pictures were divided among 3 different albums, so each of the other albums contained 2 pictures. ⏎  ⏎ Therefore, the answer is: one album with 27 pictures, and three albums each with 2 pictures.
  - 버전 2 추출: 27.0 (규칙: answer marker)
  - 모델 검토자: ANSWER 2.0 — one album 27, the three others 2 each
  - 실패 원인: 'the answer is' 뒤에서 마지막 '=' 다음 숫자를 골랐다. 답을 말한 뒤 이어지는 검산식의 값을 답으로 읽었다.
  - 버전 3 추출: AMBIGUOUS (규칙: answer marker followed by several quantities)

### 완결된 답: 계산 뒤 '답할 수 없다'로 끝났는데 계산값을 최종 답으로 인식 (4건)

- **review_id 76** (문항 316, 완결). 질문: A waiter had 8 customers. After some left he still had 5 customers. Then he got 99 new customers.How many customers left?
  - 답: The waiter originally had 8 + 99 = 103 customers. Since he ended up with 5 customers, 103 - 5 = 98 customers left. However, the question asks for the number of customers who "some" left, not the total number who left. Since we don't know how many customers left initially, we can't determine the answer from the given information.
  - 버전 2 추출: 98.0 (규칙: last statement with a number: after the last '=' or conclusion word)
  - 모델 검토자: NONE  — computes 98, then says cannot determine
  - 실패 원인: 마지막 문장에 숫자가 없으면 앞 문장의 계산값으로 되돌아갔다. 답이 스스로 '구할 수 없다'고 끝난 것을 인식하지 못했다.
  - 버전 3 추출: NONE (규칙: the answer ends by saying the question cannot be answered)

- **review_id 292** (문항 114, 완결). 질문: Jerry had 5 action figures and 9 books on a shelf in his room. Later he added 7 more action figures to the shelf..How many more action figures than books were on his shelf?
  - 답: Jerry had 5 action figures, then added 7, so he has 12 action figures in total. He had 9 books on the shelf, so there are 3 more books than action figures on the shelf (9 books - 6 action figures = 3 books). Therefore, there are 3 fewer action figures than books on the shelf (12 action figures - 3 = 9 action figures). So, the answer is: 9 action figures - 12 books = -3, but since we cannot have a 
  - 버전 2 추출: -3.0 (규칙: answer marker)
  - 모델 검토자: NONE  — ends: question has an error and cannot be answered (mentions 3, 9, -3)
  - 실패 원인: 마지막 문장에 숫자가 없으면 앞 문장의 계산값으로 되돌아갔다. 답이 스스로 '구할 수 없다'고 끝난 것을 인식하지 못했다.
  - 버전 3 추출: NONE (규칙: the answer ends by saying the question cannot be answered)

- **review_id 338** (문항 416, 완결). 질문: A group of people pays $720 for admission tickets to an amusement park. The price of an adult ticket is $15, and a child ticket is $8. There are 25 more adults than children. How many children are in the group?
  - 답: Let x be the number of children. Then, the number of adults is x + 25. The total cost of tickets is $720, so we can set up the following equation: ⏎  ⏎ 15x + 15(x + 25) = 720 ⏎  ⏎ Simplifying this equation: ⏎  ⏎ 15x + 15x + 375 = 720 ⏎ 30x = 345 ⏎ x = 11.5 ⏎  ⏎ Since the number of children must be a whole number, there is an error in the given information. The problem cannot be solved with the given data.
  - 버전 2 추출: 11.5 (규칙: last statement with a number: after the last '=' or conclusion word)
  - 모델 검토자: NONE  — says problem cannot be solved (x = 11.5)
  - 실패 원인: 마지막 문장에 숫자가 없으면 앞 문장의 계산값으로 되돌아갔다. 답이 스스로 '구할 수 없다'고 끝난 것을 인식하지 못했다.
  - 버전 3 추출: NONE (규칙: the answer ends by saying the question cannot be answered)

### 모순되거나 모호한 답 (검토자가 후보 여럿으로 판정) (11건)

- **review_id 143** (문항 28, 잘림). 질문: The school is planning a field trip. The school has 102 classrooms. There are 11 students in the school and 99 seats on each school bus. If 8 students do n't want to go for the trip.How many students are going on the trip?
  - 답: With 102 classrooms and 11 students per class on average, there are approximately 1113 students in the school. Since 8 students don't want to go, there will be 1105 students attending the field trip. To determine the number of buses needed, divide the number of students by the seating capacity: 1105 students / 99 seats = 11.2 buses. Since you can't have a fraction of a bus, you'll need to round up
  - 버전 2 추출: 판단 불가 (규칙: cut_no_conclusion)
  - 모델 검토자: AMBIGUOUS 1105.0 — candidates: 1105 (attending), 1188 (later total); then cut mid-revision "around"
  - 실패 원인: 답 자체가 여러 값을 말한다. 규칙 기반 추출은 그중 하나를 고르고, 검토자는 확정하지 않았다.
  - 버전 3 추출: 1113.0 (규칙: cut answer, answer stated first: main clause after the subordinate clause: only number in the statement)

- **review_id 389** (문항 529, 완결). 질문: A choir was singing a song that involved 30 singers. In the first verse, only half of them sang. In the second verse, a third of the remaining singers joined in. How many people joined in the final third verse that the whole choir sang together?
  - 답: First, let's find out how many singers participated in the second verse. Half of the initial 30 singers sang in the first verse, so there were 15 singers. A third of the remaining singers joined in the second verse, so there were 15 singers * (2/3) = 10 singers. ⏎  ⏎ In the final third verse, the whole choir sang together. So, the number of singers in the final verse is the initial number of singers, 
  - 버전 2 추출: 10.0 (규칙: last statement with a number: after the last '=' or conclusion word)
  - 모델 검토자: AMBIGUOUS 30.0 — candidates 30 (singers in final verse), 20 (remaining singers), 10 (joined in second verse)
  - 실패 원인: 답 자체가 여러 값을 말한다. 규칙 기반 추출은 그중 하나를 고르고, 검토자는 확정하지 않았다.
  - 버전 3 추출: 10.0 (규칙: last concluding statement: after the conclusion word)

- **review_id 467** (문항 423, 완결). 질문: The sum of three consecutive even numbers is 246..What are the numbers?
  - 답: Let's denote the first even number as x. Since even numbers differ by 2, the next two consecutive even numbers would be x+2 and x+4. We need to find the value of x such that the sum of these three numbers equals 246: ⏎  ⏎ x + (x + 2) + (x + 4) = 246 ⏎ 3x + 6 = 246 ⏎ 3x = 240 ⏎ x = 80 ⏎  ⏎ So, the three consecutive even numbers are 80, 82, and 84.
  - 버전 2 추출: 80.0 (규칙: last statement with a number: after the last '=' or conclusion word)
  - 모델 검토자: AMBIGUOUS  — three numbers: 80, 82, 84
  - 실패 원인: 답 자체가 여러 값을 말한다. 규칙 기반 추출은 그중 하나를 고르고, 검토자는 확정하지 않았다.
  - 버전 3 추출: AMBIGUOUS (규칙: the concluding statement gives several quantities)

### 반올림: 계산값과 반올림한 값 중 다른 쪽을 고름 (4건)

- **review_id 146** (문항 142, 완결). 질문: The gummy bear factory manufactures 300 gummy bears a minute. Each packet of gummy bears has 50 gummy bears inside. How long would it take for the factory to manufacture enough gummy bears to fill 240 packets, in minutes?
  - 답: It would take approximately 36 minutes to manufacture enough gummy bears for 240 packets. (240 packets * 50 gummy bears * 1 minute / 300 gummy bears) = 35.67 minutes, rounded up to 36 minutes.
  - 버전 2 추출: 35.67 (규칙: last statement with a number: after the last '=' or conclusion word)
  - 모델 검토자: ANSWER 36.0 
  - 실패 원인: '35.67 minutes, rounded up to 36'처럼 계산값과 반올림 값이 함께 나올 때 '=' 뒤의 계산값을 골랐다. 반올림한 결론을 쓰다 잘린 답(review_id 147, 390)은 판단 불가로 두었다.
  - 버전 3 추출: 36.0 (규칙: answer stated first; later statements do not conclude on the asked quantity: only number not given in the question)

- **review_id 147** (문항 255, 잘림). 질문: A pet store had 81 puppies. In one day they sold 41 of them and put the rest into cages with 8 in each cage. How many cages did they use?
  - 답: To find out how many cages were used, we need to divide the number of remaining puppies by the number of puppies per cage: ⏎  ⏎ Number of cages = Number of puppies left / Puppies per cage ⏎  ⏎ We know that the pet store sold 41 puppies and had 81 puppies in total. So, the number of puppies left is: ⏎  ⏎ Number of puppies left = Total number of puppies - Number sold ⏎                                    = 81 - 41
  - 버전 2 추출: 판단 불가 (규칙: cut_no_conclusion)
  - 모델 검토자: ANSWER 6.0 — computes 5, then concluding sentence says 6 (cut after number)
  - 실패 원인: '35.67 minutes, rounded up to 36'처럼 계산값과 반올림 값이 함께 나올 때 '=' 뒤의 계산값을 골랐다. 반올림한 결론을 쓰다 잘린 답(review_id 147, 390)은 판단 불가로 두었다.
  - 버전 3 추출: CUT (규칙: cut before a conclusion)

- **review_id 390** (문항 649, 잘림). 질문: Henry has 30 more lollipops than Alison does. With 60 lollipops, Alisson has half the number of lollipops Diane has. If they combine the lollipops and eat 45 lollipops each day, calculate the total number of days it will take for them to finish the lollipops.
  - 답: Let's break this down step by step: ⏎  ⏎ 1. Alison has 60 lollipops. ⏎ 2. Henry has 30 more lollipops than Alison, so Henry has 60 + 30 = 90 lollipops. ⏎ 3. Together they have 60 (Alison's) + 90 (Henry's) = 150 lollipops. ⏎ 4. They eat 45 lollipops each day, so to find out how many days it takes to finish the lollipops, we divide the total number of lollipops by the number of lollipops they eat each day: 15
  - 버전 2 추출: 판단 불가 (규칙: cut_no_conclusion)
  - 모델 검토자: ANSWER 4.0 — cut in concluding sentence, number complete
  - 실패 원인: '35.67 minutes, rounded up to 36'처럼 계산값과 반올림 값이 함께 나올 때 '=' 뒤의 계산값을 골랐다. 반올림한 결론을 쓰다 잘린 답(review_id 147, 390)은 판단 불가로 두었다.
  - 버전 3 추출: CUT (규칙: cut before a conclusion)

### 숫자 인식 실패: 숫자 단어, 시각(1:00) (4건)

- **review_id 288** (문항 562, 완결). 질문: If one Burmese python can eat one 50-cm alligator per week, how many Burmese pythons would it take to eat fifteen 50-centimeter alligators in three weeks?
  - 답: It would take three Burmese pythans to eat fifteen 50-cm alligators in three weeks (one python eating five alligators per week).
  - 버전 2 추출: 50.0 (규칙: last statement with a number: only number in the statement)
  - 모델 검토자: ANSWER 3.0 
  - 실패 원인: `numparse.numbers`는 숫자 단어('three', 'One')와 시각('1:00' → 1과 0)을 읽지 못한다. '50-cm' 같은 수식어 숫자도 후보로 삼았다.
  - 버전 3 추출: 3.0 (규칙: last concluding statement: the number followed by the asked noun)

- **review_id 317** (문항 349, 완결). 질문: Dane eats lunch at 12:30. It takes him 20 minutes to eat..What time does Dane finish eating?
  - 답: Dane finishes eating at 1:00. (12:30 + 20 minutes)
  - 버전 2 추출: 1.0 (규칙: last statement with a number: several numbers in the statement: first one taken)
  - 모델 검토자: ANSWER  — final answer is a clock time 1:00, not a plain number
  - 실패 원인: `numparse.numbers`는 숫자 단어('three', 'One')와 시각('1:00' → 1과 0)을 읽지 못한다. '50-cm' 같은 수식어 숫자도 후보로 삼았다.
  - 버전 3 추출: 1.0 (규칙: last concluding statement: only number in the statement)

- **review_id 151** (문항 553, 잘림). 질문: Tricia buys large bottles of iced coffee that have 6 servings per container.  She drinks half a container a day.  The coffee is currently on sale for $3.00 a bottle.  How much will it cost her to buy enough bottles to last for 2 weeks?
  - 답: twenty-one dollars ($21.00) for two weeks (14 days) of iced coffee. Since she consumes half a container each day, she goes through 7 bottles in a week (7 days x 6 servings x 0.5 containers). So, for 14 days, she needs 14 x 7 = 98 servings, which requires 98 / 6 = 16.33 bottles, rounded up to 17 bottles due to the bottle sales unit. Since the cost is $3.00 per bottle, she pays $3.00 x 17 = $51.00 f
  - 버전 2 추출: 판단 불가 (규칙: cut_no_conclusion)
  - 모델 검토자: AMBIGUOUS 21.0 — candidates: 21 (stated first), then 51, 93, 48, 87 in rambling explanation; cut
  - 실패 원인: `numparse.numbers`는 숫자 단어('three', 'One')와 시각('1:00' → 1과 0)을 읽지 못한다. '50-cm' 같은 수식어 숫자도 후보로 삼았다.
  - 버전 3 추출: CUT (규칙: cut before a conclusion)

### 단위: 같은 양을 두 단위로 말함 (175분 / 1시간 55분) (1건)

- **review_id 71** (문항 596, 완결). 질문: Amelia has laundry to do. She has a load of whites that will take 72 minutes in the washing machine and 50 minutes in the dryer. She has a load of darks that will take 58 minutes in the washing machine and 65 minutes in the dryer. She has a load of colors that will take 45 minutes in the washer and 
  - 답: The total time for washing and drying all three loads is: ⏎  ⏎ 72 (whites) + 58 (darks) + 45 (colors) = 175 minutes ⏎  ⏎ or 1 hour and 55 minutes.
  - 버전 2 추출: 1.0 (규칙: last statement with a number: several numbers in the statement: first one taken)
  - 모델 검토자: ANSWER 175.0 
  - 실패 원인: 'or 1 hour and 55 minutes'를 별도 문장으로 읽고 그 안의 첫 숫자 1을 골랐다.
  - 버전 3 추출: 175.0 (규칙: last concluding statement: after the last '=')

## 4. 참조 판정이 틀렸을 가능성

- **잘린 답의 규칙이 정해지지 않은 상태에서 내린 판정.** '잘린 답: 채점기는 판단 불가' 29건은 검토자가 계산 줄의 값이나 먼저 말한 답을 최종 답으로 인정한 경우다. 이 판단은 `RULE_DECISIONS.md`의 규칙 1·2(아직 결정 전)에 달려 있다. 규칙을 다르게 정하면 이 불일치는 채점기 오류가 아니라 참조 판정의 차이가 된다.
- **잘린 숫자.** review_id 30은 답이 `Time ≈ 20`에서 끝난다. 검토자는 20으로 읽었지만 스스로 '숫자가 잘렸을 수 있음'이라고 적었다. 200일 수도 있다.
- **후보가 여럿인 답.** 검토자가 AMBIGUOUS로 적은 11건은 채점기가 어떤 값을 내도(또는 판단 불가로 두어도) 대부분 불일치로 계산됐다. 검토자가 적은 '가장 그럴듯한 값'은 확정 판정이 아니다.
- **읽는 방식에 따라 갈리는 답.** review_id 110(먼저 15쪽이라 답하고 'Therefore … 3 pages per day more'로 끝남), 147(계산은 5, 잘린 결론 문장은 6), 389(30·20·10이 모두 나옴), 404(11이라 답한 뒤 스스로 뒤집었다가 다시 11).
- **검토자가 하나뿐이다.** 모델 검토자 1회 판정이고 두 번째 검토자나 사람 검토가 없다. 검토자 내 일관성도 재지 않았다.

## 5. 버전 3 설계에 반영한 것

- 답을 먼저 말하는 형식을 따로 인식한다(질문이 묻는 대상과 문장의 어휘 겹침, 질문에 없는 새 숫자).
- '답할 수 없다'로 끝나는 답은 계산값을 최종 답으로 보지 않는다.
- 한 문장의 여러 숫자: 'a total of N', 'rounded to N', 질문이 묻는 명사가 뒤따르는 숫자, 종속절 뒤의 주절 순으로 고르고, 나열이면 판단 불가로 둔다.
- 잘린 답: 결론 문장(또는 쓰던 결론 문장의 완성된 숫자), 먼저 말한 답만 인정한다. 계산 줄만 있고 결론이 없으면 판단 불가다.
- 숫자 인식을 새로 썼다(지수 표기, 대분수, 앞자리 없는 소수, 숫자 단어, 시각, 'N million', '1 hour and 55 minutes').
- 비교 단계를 분리했다. 정수라는 이유의 반올림 허용을 없앴다.

개발 자료에서의 추출 일치(모델 검토자 대비, 가중 없음; **검증 아님**)는 `python dev_g3.py`로 재현된다.
