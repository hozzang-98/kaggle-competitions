# <대회명>

<한 줄 설명 — 어떤 데이터로 뭘 맞히나>

- **대회**: https://www.kaggle.com/competitions/<slug> (YYYY-MM-DD 종료, N팀)
- **작업 기간**: YYYY-MM-DD ~ YYYY-MM-DD (N회차)
- **태스크**: (회귀 / 이진분류 / 다중분류 / 시계열)
- **평가 지표**: **지표명 ↑ 또는 ↓** — 방향을 반드시 적는다
- **제출 결과**: Public ??? / Private ??? (제출 N건)

> ⚠️ **Late Submission 기록이다.**
> 이 대회는 **YYYY-MM-DD 에 종료**됐고, 아래 점수는 종료 후 제출해 받은 것이다.
> **대회 기간 중의 경쟁 결과가 아니다.**
> 순위는 최종 리더보드(N팀)에 우리 점수를 대입해 계산한 **참고값**이다.

<assets/*.png — 이 대회에서 본 것을 보여주는 차트 1~3장>

---

## 1. 문제 정의

데이터를 받는 법, 파일 크기, 입력·타깃, 제출 포맷, EDA 요약.

```bash
kaggle competitions download -c <slug> -p data/raw && unzip -o 'data/raw/*.zip' -d data/raw
```

| 파일 | 행 × 열 | 설명 |
|---|---|---|
| train.csv | | |
| test.csv | | |

**제출 포맷** — 추측하지 말고 sample submission 을 직접 열어서 적는다.

```
컬럼:
행 수:
ID 생성 방식:   (test 에 ID 가 없으면 행 순서가 곧 ID)
```

## 2. 평가 지표와 기준점

지표의 **방향(↑/↓)**, 기준점이 지표에 내장돼 있는지, 모델 없는 기준선의 점수.

| 전략 | 점수 |
|---|---|
| sample submission 그대로 | |
| 상수 최적 | |
| 단순 규칙 기준선 | |
| LB 중앙값 | |
| LB 1위 | |

베이스라인이 기준선보다 나쁘면 모델이 아니라 **파이프라인 버그**다.

## 3. 검증 설계

train/test 가 어떻게 갈려 있나. 그래서 어떻게 나눠서 쟀나. 왜 그 방식인가.

| 이름 | 나누는 법 | 흉내 내는 것 |
|---|---|---|

**채택 기준과 노이즈 폭** — 시드를 돌려 sd 를 먼저 재고, 그 **3배**를 채택 기준으로 잡는다.
모델이 확률적이지 않으면(lgbm·xgb 기본 설정) 시드로는 노이즈를 못 잰다.

> 검증 체계가 다른 점수는 **같은 표에 있어도 비교할 수 없다.**

## 4. 실험 로그

| exp | 구조 | 검증 방식 | 검증 점수 | Public | Private | 순위 | 제출 |
|---|---|---|---|---|---|---|---|

> `exp` 번호는 **실험 후보 ID** 다 (제출 순번이 아니다).
> 미제출 후보도 남긴다 — 왜 안 냈는지가 기록돼야 "안 해본 것"과 "해보고 버린 것"이 구별된다.

**CV − LB 갭**: (갭의 크기보다 **방향이 유지되는가**가 중요하다)

## 5. 핵심 발견

이 대회에서 본 것. 점수가 아니라 **왜 그 점수가 나왔는가**를 적는다.
교훈이 길어지면 `LEARNINGS.md` 로 뺀다.

## 6. 한계와 다음

- 못 한 것 / 시간이 없어 접은 것
- 다음 대회에 가져갈 것

## 7. 재현

```
notebooks/        marimo 노트북 (.py)
notebooks/out/    실행 결과 HTML
data/             gitignore — 캐글 API 로 받는다
eval/             실험별 점수 CSV
oof/              OOF · test 예측
submissions/      제출 CSV
assets/           README 차트
```

실행: `OMP_NUM_THREADS=1 MPLBACKEND=Agg ../.venv/bin/marimo export html <nb>.py -o out/<nb>.html`

> marimo 는 **셀이 실패해도 exit 0** 이다. HTML 에 `marimo-error` 가 있는지 매번 센다.

환경·도구에서 막힌 것은 `ISSUE.md` 에 **걸렸을 때 바로** 적는다.
