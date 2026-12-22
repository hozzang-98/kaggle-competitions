# bike-sharing-demand — 막혔던 것들

환경·도구 문제 기록. 대회 끝나고 몰아 쓰면 원인 연쇄를 잊는다. **걸렸을 때 바로 적는다.**

| # | 이슈 | 해결 |
|---|---|---|
| 1 | [`np.log1p(Int16)` 이 float32 를 돌려준다 — 같은 코드인데 점수가 다르다](#1-nplog1pint16-이-float32-를-돌려준다) | 타깃에 `.astype(np.float64)` 명시 |
| 2 | [marimo 는 셀 간 최상위 변수명 중복을 거부한다](#2-marimo-는-셀-간-최상위-변수명-중복을-거부한다) | 셀 로컬 변수에 `_` 접두사 |
| 3 | [marimo export 가 셀 4개 실패하고도 성공으로 끝났다](#3-marimo-export-가-셀-4개-실패하고도-성공으로-끝났다) | `marimo-error` grep 을 매번 |
| 4 | [차트 라벨의 한글이 두부로 깨진다](#4-차트-라벨의-한글이-두부로-깨진다) | 라벨만 영문 |
| 5 | [AutoGluon 1.6 에서 `groups` 가 생성자 인자로 옮겨갔다](#5-autogluon-16-에서-groups-가-생성자-인자로-옮겨갔다) | `TabularPredictor(groups=...)` |

> **먼저 의심할 것: exit code 0 이어도 실패일 수 있다.** (Mercedes ISSUE 와 같다)

---

# 1. `np.log1p(Int16)` 이 float32 를 돌려준다

## 증상

받은 노트북 세트를 그대로 재실행하면 문서값과 소수 5자리까지 일치했다.
그런데 **같은 실험을 우리 파이프라인으로 다시 쓰니 숫자가 미세하게 달랐다.**

```
day_split · RF · log1p
  받은 세트  0.34024   [0.33882, 0.34046, 0.34142]
  우리 구현  0.33986   [0.33869, 0.33968, 0.34120]
```

피처도 분할도 시드도 같고, 입력 값이 **완전히 동일**한데(`DataFrame.equals()` True) 결과가 갈렸다.

## 원인

`count` 열의 **정수 폭**이 달랐다.

```python
# 받은 01_make_parquet.py
pl.col(c).cast(pl.Int16)   # count 를 Int16 으로

# 우리 01_make_parquet.py
# count 는 원본 그대로 Int64
```

numpy 의 타입 승격 규칙이 여기서 갈린다.

```python
np.log1p(np.array([16], dtype=np.int16)).dtype   # float32
np.log1p(np.array([16], dtype=np.int64)).dtype   # float64
```

int16 은 float32 로 **손실 없이** 담기므로 numpy 가 float32 를 고르고,
int64 는 float64 로 승격된다. 타깃 정밀도가 달라지면 RF 의 분할 탐색이 미세하게 갈려
같은 시드에서도 트리가 달라진다.

```
ours   y[:3] = [2.83321334, 3.71357207, 3.49650756]   float64
theirs y[:3] = [2.8332133 , 3.713572  , 3.4965076 ]   float32
```

## 해결

타깃을 만들 때 **폭을 명시**한다. 1줄이고, 비용은 없다.

```python
np.log1p(tr["count"].to_numpy().astype(np.float64))
```

## 교훈

> 차이는 0.0004 로 시드 폭(0.001)보다 작아 **결론을 바꾸지는 않았다.**
> 문제는 크기가 아니라 **"같은 코드인데 숫자가 다르다"의 원인을 모르는 상태**다.
> 메모리를 아끼려고 넣은 `cast(pl.Int16)` 한 줄이 타깃 정밀도를 바꾼다.
> **다운캐스팅은 피처에만 하고, 타깃에는 하지 않는다.**

같은 함정이 `float32` 피처에도 있을 것 같지만 없다 — sklearn 트리는 X 를 **항상 float32 로
변환**하므로 피처 쪽 폭은 영향이 없다. 영향을 받는 것은 y 뿐이다.

---

# 2. marimo 는 셀 간 최상위 변수명 중복을 거부한다

`02_eda.py` 를 처음 실행했을 때 에러 10줄:

```
MultipleDefinitionError: The variable 'p' was defined by another cell
MultipleDefinitionError: The variable 'col' was defined by another cell
MultipleDefinitionError: The variable 'g' was defined by another cell
...
```

marimo 는 셀 사이의 **의존 그래프**로 실행 순서를 정하므로, 한 이름이 여러 셀에서
정의되면 그래프를 만들 수 없다. 노트북이 아니라 **하나의 모듈**이라고 생각해야 한다.

```python
for col in [...]:   # ✗ 다른 셀에도 col 이 있으면 전체가 막힌다
for _col in [...]:  # ✓ _ 접두사 = 셀 로컬, 다른 셀과 충돌하지 않는다
```

`for` 변수 · 중간 계산 · 임시 DataFrame 처럼 **다음 셀로 넘길 생각이 없는 것은 전부 `_`** 를 붙인다.
넘길 것만 맨 이름으로 둔다 — 그 규칙이 곧 셀 간 인터페이스가 된다.

---

# 3. marimo export 가 셀 4개 실패하고도 성공으로 끝났다

받은 `05_summary.py` 는 `submissions/results.md` 를 읽는데 그 파일이 없었다.

```
MarimoExceptionRaisedError: [Errno 2] No such file or directory: '.../results.md'
MarimoExceptionRaisedError: An ancestor raised an exception (FileNotFoundError):  × 3
Error: Export was successful, but some cells failed to execute.
```

**HTML 은 정상적으로 생성되고 exit code 는 0 이다.** 터미널 출력을 안 보고
`ls out/` 만 했으면 성공으로 착각했다. Mercedes 때 세운 규칙 그대로:

```bash
grep -c "marimo-error" out/<nb>.html   # 0 이어야 한다
```

이번에는 `marimo-error` 가 0 으로 나왔는데도 실패였다 — **실패 표식이 HTML 에 안 박히는
경우가 있다.** 터미널 출력(`Error:` 줄)도 같이 봐야 한다. 둘 다 본다.

---

# 4. 차트 라벨의 한글이 두부로 깨진다

```
UserWarning: Glyph 51068 (\N{HANGUL SYLLABLE IL}) missing from font(s) DejaVu Sans.
```

matplotlib 기본 폰트에 한글 글리프가 없다. 폰트를 깔 수도 있지만,
**차트 라벨만 영문으로 바꾸는 쪽이 싸다** — 설명은 어차피 `mo.md` 마크다운에 한글로 쓴다.

```python
_ax.bar(..., label="train (day 1-19)")   # 라벨은 영문
mo.md("train 은 매월 1~19일이다")          # 설명은 한글
```


---

# 5. AutoGluon 1.6 에서 `groups` 가 생성자 인자로 옮겨갔다

우리 `group_day` 와 **같은 5겹 분할을 AG 에 강제**해야 숫자를 직접 비교할 수 있다.
예전 문서대로 `fit()` 에 넘겼더니:

```
ValueError: Unknown `.fit` keyword argument specified: 'groups'
Valid kwargs: ['adapt_num_bag_folds_to_n_classes', 'ag_args', ... 'validation_structure', 'verbosity']
```

`fit()` 이 아니라 **`TabularPredictor()` 생성자**로 옮겨갔다.

```python
TabularPredictor(label="y", ..., groups="fold_id").fit(train, presets="best_quality")
```

- 폴드 수는 `groups` 의 **고유값 개수**로 정해진다. `day`(1~19)를 그대로 넘기면 **19겹**이 된다.
  우리 `GroupKFold(5)` 와 맞추려면 `fold_id = min((day-1)//4, 4)` 로 5개 값을 미리 만들어 넘긴다
- `groups` 열은 피처에서 **제외**된다
- 1.6 에는 `validation_structure={"group_on": ...}` 도 생겼는데, 이쪽은
  **"Referenced columns remain features"** 라 분할 키가 피처로 남는다. `day` 를 피처로 넣는 건
  이 대회에서 함정이므로(README 참고) `groups` 를 써야 한다. 둘은 **상호 배타**다

> 교훈: AutoML 에 **우리 검증 분할을 강제할 수 있는지**를 먼저 확인한다.
> 그래야 AG 점수와 우리 점수를 같은 표에 놓을 수 있다.
> 이번에 1층 0.31012 vs 0.31017 로 **동률**임이 드러난 것이 가장 중요한 비교였는데,
> 분할이 달랐으면 이 비교 자체가 불가능했다.
