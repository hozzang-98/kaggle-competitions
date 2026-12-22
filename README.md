# Kaggle Competitions

캐글 대회를 하나씩 끝까지 풀고, **왜 그 점수가 나왔는지**를 기록으로 남기는 레포.
대회 하나당 `competitions/` 아래 폴더 하나이고, 각 폴더에 **README(실험 로그) ·
LEARNINGS(배운 것) · ISSUE(막힌 것) · 노트북 · 제출 CSV · OOF** 가 들어 있다.

> ⚠️ **전부 Late Submission 이다.**
> 여기 있는 대회는 모두 **이미 종료된 대회**이고, 점수는 종료 후에 제출해 받은 것이다.
> **대회 기간 중의 경쟁 결과가 아니며**, 적어둔 순위는 최종 리더보드에 우리 점수를
> 대입해 계산한 **참고값**이다. 각 대회 README 상단에 같은 고지를 반복해 두었다.

관심은 리더보드 등수가 아니라 **"내 검증 점수를 어디까지 믿을 수 있는가"** 다.
그래서 모든 대회에서 ① 모델 없는 기준선을 먼저 계산하고(냈으면 점수도 적는다)
② CV−LB 갭을 구조별로 재고 ③ 기각된 실험도 이유와 함께 남긴다.
네 대회 README 는 **같은 7절 구조**다 — 문제 정의 / 평가 지표와 기준점 / 검증 설계 /
실험 로그 / 핵심 발견 / 한계와 다음 / 재현.

---

## 먼저 볼 것 세 개

다 보실 필요는 없고, 아래 셋이 각각 다른 것을 보여준다.
(네 번째 [Bioresponse](competitions/bioresponse/) 도 "CV 1위가 LB 꼴찌"라는 센 사례지만,
아래 2번과 교훈이 겹쳐서 뺐다. 검증을 믿는 법만 보려면 그쪽이 더 짧다)

### 1. [Bike Sharing Demand](competitions/bike/) — CV 가 LB 를 **네 번** 틀리게 가리킨 사례
`RMSLE` · 시계열 분할 · **제출 11건, 최종 0.34754**

train 은 매월 1\~19일, test 는 20\~말일이다. 랜덤 KFold 가 누수라는 건 분명해서
**검증 체계를 셋**(랜덤 / 날짜 분할 / GroupKFold) 만들었는데, `month` 피처 실험에서
**셋이 전부 "넣어라"** 라고 했고 LB 는 **+0.038 로 악화**했다.
가장 엄격한 분할을 추가해도 안 잡혔다 — **원인은 분할 방식이 아니라 train 에
20일 이후가 없다는 것**이고, 검증 설계로 풀 수 있는 문제가 아니었다.

그래서 **CV 를 믿을 축과 못 믿을 축을 가르는 기준**을 세웠다(분할축과 겹치는가).
모델 축은 CV 개선의 **85%가 LB 로 전달**됐고, `month` 가 섞인 축은 **부호가 뒤집혔다**.
→ [LEARNINGS](competitions/bike/LEARNINGS.md) · [실험 로그](competitions/bike/README.md)

### 2. [Mercedes-Benz Greener Manufacturing](competitions/mercedes/) — AutoML 의 선택 편향을 분리한 사례
`R²` · 4,209행 × 376 익명 피처 · **Private 0.55158, 1위와 0.0039**

복잡도가 전혀 다른 구조 넷(모델 없는 기준선 \~ 15모델 평균)의 CV−LB 갭이
**+0.020 으로 똑같았다.** 유일하게 갭이 2.5배로 벌어진 것이 AutoGluon 이었고,
거기서만 다른 동작이 **"OOF 점수를 보고 46개 중 무엇을 섞을지 25바퀴 고른 것"** 이었다.
→ **CV 를 믿을 수 있는지는 모델이 아니라 검증 절차에 달려 있다.**

### 3. [Otto Group Product Classification](competitions/otto/) — 스태킹이 실제로 작동한 유일한 사례
`multi-class LogLoss` · 61,878행 · **Private 0.48272**

스태킹이 fold 평균의 5.6배(−0.037)를 벌었다. 그런데 같은 기법이 Mercedes(4,209행)에서는
**+0.0001 로 무효**였고, Bike(10,886행)에서는 다시 작동했다.
→ **교훈에는 성립 조건이 붙어 있고, 그 조건이 데이터 크기처럼 눈에 안 띄는 곳에 숨어 있다.**

---

## 전체 목록

| # | 대회 | 과제 / 지표 | 데이터 | 제출 결과 | 이 대회에서 본 것 |
|---|---|---|---|---|---|
| 5 | **[Bike Sharing Demand](competitions/bike/)** · [kaggle](https://www.kaggle.com/competitions/bike-sharing-demand) | 시계열 회귀 / **RMSLE ↓** | 10,886 × 8 | **0.34754** (11건) | 시간 분할에서 CV 가 네 번 틀렸다 · AutoML 경계는 1만 행 근처 |
| 4 | [Mercedes-Benz](competitions/mercedes/) · [kaggle](https://www.kaggle.com/competitions/mercedes-benz-greener-manufacturing) | 회귀 / **R² ↑** | 4,209 × 376 | Private **0.55158** (7건) | CV−LB 갭은 복잡도가 아니라 **선택 편향**이 벌린다 |
| 3 | [Otto Group](competitions/otto/) · [kaggle](https://www.kaggle.com/competitions/otto-group-product-classification-challenge) | 9클래스 분류 / LogLoss ↓ | 61,878 × 93 | Private **0.48272** (3,509팀 중 1,175위 상당) | 스태킹 −0.037 · AutoML 로 상한을 재는 법 |
| 2 | [Bioresponse](competitions/bioresponse/) · [kaggle](https://www.kaggle.com/competitions/bioresponse) | 이진 분류 / LogLoss ↓ | 3,751 × 1,776 | Private **0.37939** (9건) | **CV 1위가 LB 꼴찌** · Public 과 Private 이 다른 말을 한다 |
| 1 | Titanic | 이진 분류 / Accuracy | 891 × 11 | — | 전체 플로우 익히기 (이 레포에는 미포함) |

---

## 어떻게 작업하나

| | |
|---|---|
| **노트북** | [marimo](https://marimo.io) `.py` — 셀 간 의존 그래프가 강제돼서 실행 순서가 코드에 남는다. 결과 HTML 을 `notebooks/out/` 에 같이 커밋해 **다시 돌리지 않아도 숫자를 볼 수 있다** |
| **데이터** | polars. `data/` 는 gitignore — 캐글 API 로 받는다 |
| **모델** | lightgbm / xgboost / catboost / sklearn, 상한 확인용으로 AutoGluon |
| **기록** | `eval/*.csv` 에 모든 실험 점수, `oof/*.npy` 에 OOF 예측 — **재학습 없이 블렌딩·시드 곡선을 다시 돌린다** |

### 대회마다 지키는 것

1. **모델 없는 기준선을 먼저 만들고 제출한다** — 갭의 원인이 모델인지 대회 구조인지 가르는 유일한 방법
2. **검증 체계가 다른 점수를 같은 표에 놓지 않는다** — holdout 0.49 와 OOF 0.57 이 같은 모델이었던 적이 있다
3. **노이즈 폭을 먼저 재고 채택 기준을 정한다** — 시드 3개로 재면 과소추정한다 (0.0008 → 실제 0.0028)
4. **기각된 실험도 남긴다** — 왜 안 냈는지가 기록돼야 "안 해본 것"과 "해보고 버린 것"이 구별된다
5. **"전부 기각"이면 기준이 아니라 탐색 범위를 의심한다**

---

## 구조

```
competitions/
  _template/            새 대회 시작용 템플릿
  <대회>/
    README.md           개요 · 기준점 · 검증 설계 · 실험 로그 · 회고
    LEARNINGS.md        배운 것 (대회가 끝나고 정리)
    ISSUE.md            막혔던 것 (걸렸을 때 바로 적는다)
    notebooks/*.py      marimo 노트북
    notebooks/out/      실행 결과 HTML
    data/               gitignore — 캐글 API 로 받는다
    eval/               실험별 점수 CSV
    oof/                OOF · test 예측 (.npy / .npz)
    submissions/        제출 CSV
scripts/new_competition.sh   새 대회 디렉토리 생성 + 데이터 다운로드 + 제출 포맷 확인
docs/                        대회별 진행 기록 · 평가지표 정리 (별도 볼트에서 동기화)
```

## 시작하기

```bash
uv venv --python 3.11 .venv
uv pip install -r pyproject.toml --no-cache-dir     # --no-cache-dir 는 필수 (아래 참고)

mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
./scripts/new_competition.sh <kaggle-slug>
```

> **사내 맥에서는 `--no-cache-dir` 가 필수다.** uv 캐시의 `.txt` 메타데이터가 DRM 에
> 암호화돼 venv 로 복제되고, **import 는 통과하는데 `fit()` 에서 터진다.**
> → [competitions/mercedes/ISSUE.md](competitions/mercedes/ISSUE.md)

```bash
kaggle competitions submit -c <대회> -f submissions/<파일>.csv -m "exp01 모델명 cv0.xxxx"
```

## 참고 문서

- [competitions/bike/LEARNINGS.md](competitions/bike/LEARNINGS.md) — 시계열 분할에서 CV 를 믿는 범위
- [competitions/mercedes/LEARNINGS.md](competitions/mercedes/LEARNINGS.md) — CV−LB 갭과 선택 편향
- 각 대회 `ISSUE.md` — 환경·도구 함정 (DRM, marimo, AutoGluon API 변경 등)
