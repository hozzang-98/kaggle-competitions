import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Bike | EDA")


@app.cell
def _():
    import marimo as mo
    import polars as pl
    import numpy as np
    import matplotlib.pyplot as plt

    return mo, np, pl, plt


@app.cell
def _(mo):
    mo.md("""
    # Bike Sharing Demand — EDA

    5회차. 지금까지와 다른 점이 셋이다. EDA 의 비중을 전부 거기에 둔다.

    1. **시계열이다.** train/test 가 시간으로 갈려 있다면 `KFold(shuffle=True)` 는 누수다.
       → 1절에서 분할 구조를 전수 확인한다
    2. **RMSLE 다.** 기준점이 지표에 내장돼 있지 않다(R² 의 0 같은 게 없다).
       → 2절에서 직접 계산한다
    3. **피처가 해석 가능하다.** datetime 분해가 가능하다.
       → 3·4절에서 무엇을 뽑을지 정한다

    각 절 끝에 **"그래서 무엇을 바꾸는가"** 를 적는다.
    """)
    return


@app.cell
def _(mo, pl):
    data = mo.notebook_dir().parent / "data"
    train = pl.read_parquet(data / "train.parquet")
    test = pl.read_parquet(data / "test.parquet")

    FEATS_RAW = test.columns  # datetime 포함 9개
    print("train", train.shape, "| test", test.shape)
    print("test 컬럼:", FEATS_RAW)
    print("train 에만:", [c for c in train.columns if c not in test.columns])
    return data, test, train


@app.cell
def _(mo):
    mo.md("""## 1. 시간 분할 구조 — 이번 대회의 첫 번째 결정""")
    return


@app.cell
def _(np, pl, test, train):
    def with_time(df):
        dt = pl.col("datetime")
        return df.with_columns(
            year=dt.dt.year(),
            month=dt.dt.month(),
            day=dt.dt.day(),
            hour=dt.dt.hour(),
            weekday=dt.dt.weekday(),  # 1=월 ... 7=일
            ym=dt.dt.strftime("%Y-%m"),
        )

    tr = with_time(train)
    te = with_time(test)

    print("train 일자 범위:", tr["day"].min(), "~", tr["day"].max())
    print("test  일자 범위:", te["day"].min(), "~", te["day"].max())
    print()
    print("train 기간:", tr["datetime"].min(), "~", tr["datetime"].max())
    print("test  기간:", te["datetime"].min(), "~", te["datetime"].max())
    print()
    # 전수 확인: day<=19 가 전부 train 이고 day>=20 이 전부 test 인가
    print("train 중 day>=20 인 행:", tr.filter(pl.col("day") >= 20).height)
    print("test  중 day<=19 인 행:", te.filter(pl.col("day") <= 19).height)
    print("datetime 교집합:", len(set(tr["datetime"].to_list()) & set(te["datetime"].to_list())))
    print("datetime 중복(train):", tr.height - tr["datetime"].n_unique())
    print()
    # 월별 커버리지
    cov = (
        tr.group_by("ym").len().rename({"len": "train_n"})
        .join(te.group_by("ym").len().rename({"len": "test_n"}), on="ym", how="full", coalesce=True)
        .sort("ym")
    )
    print("월 수:", cov.height, "| train 없는 월:", cov.filter(pl.col("train_n").is_null()).height,
          "| test 없는 월:", cov.filter(pl.col("test_n").is_null()).height)
    print(cov.head(4))
    print()
    # 시간 누락 — 19일*24시간 = 456 이 이론치
    print("월별 train 행수 분포:", np.percentile(cov["train_n"].to_numpy(), [0, 50, 100]))
    print("이론치(19일×24h)=456 / 말일 수에 따라 test 는 264~288")
    return cov, te, tr, with_time


@app.cell
def _(cov, plt):
    _fig, _ax = plt.subplots(figsize=(11, 3))
    _x = range(cov.height)
    _ax.bar([i - 0.2 for i in _x], cov["train_n"], width=0.4, label="train (day 1-19)")
    _ax.bar([i + 0.2 for i in _x], cov["test_n"], width=0.4, label="test (day 20-end)")
    _ax.set_xticks(list(_x))
    _ax.set_xticklabels(cov["ym"], rotation=90, fontsize=7)
    _ax.set_ylabel("rows")
    _ax.set_title("month coverage: train/test interleave every month")
    _ax.legend()
    plt.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    **그래서 무엇을 바꾸는가.**

    train 과 test 가 **매월 번갈아 나타난다**(train 1~19, test 20~말일, 24개월 전부).
    이것은 "과거로 학습해 미래를 예측"하는 구조가 **아니다**. 추정 대상은
    *미래*가 아니라 *같은 달의 뒷부분*이다.

    그래도 `KFold(shuffle=True)` 는 쓰지 않는다. 시간상 **직전/직후 1시간** 행이
    다른 fold 에 들어가면, 인접 시각의 수요가 거의 같아서 사실상 정답을 보는 것이 된다
    (test 에는 그런 이웃이 train 에 **존재하지 않는** 것이 아니라, 경계에서만 존재한다).
    → 4단계에서 **랜덤 KFold vs 월별 day 기준 분할**을 같은 모델로 재고,
    어느 쪽이 LB 를 반영하는지는 **제출로** 가른다.
    """)
    return


@app.cell
def _(mo):
    mo.md("""## 2. 타깃과 RMSLE 기준점""")
    return


@app.cell
def _(np, pl, tr):
    y = tr["count"].to_numpy().astype(float)
    ly = np.log1p(y)

    def rmsle(y_true, y_pred):
        y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
        return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))

    print("count   min/median/mean/max:", y.min(), np.median(y), round(y.mean(), 2), y.max())
    print("count   std:", round(y.std(), 2), "| skew:", round(float(pl.Series(y).skew()), 3))
    print("log1p   mean/std:", round(ly.mean(), 4), round(ly.std(), 4),
          "| skew:", round(float(pl.Series(ly).skew()), 3))
    print("count==0 인 행:", int((y == 0).sum()))
    print()
    print("== 상수 제출의 RMSLE (train 기준) ==")
    for _name, _p in [
        ("전부 0 (sampleSubmission 기본값)", 0.0),
        ("산술평균", y.mean()),
        ("중앙값", np.median(y)),
        ("log 공간 최적상수 expm1(mean(log1p))", np.expm1(ly.mean())),
    ]:
        print(f"  {_name:42s} {rmsle(y, np.full_like(y, _p)):.5f}")
    return ly, rmsle, y


@app.cell
def _(mo):
    mo.md("""
    ### RMSLE 가 "log 공간의 RMSE" 라는 말의 실제 의미

    상수 하나로 찍을 때 **최적 상수는 산술평균이 아니라 로그평균**이다.
    `expm1(mean(log1p(y)))` 가 RMSLE 를 최소화한다 — 위 표에서 산술평균보다 크게 낫다.

    이것이 `log1p` 학습 → `expm1` 복원이 정석인 이유다. 원공간에서 MSE 를 최소화하면
    모델은 **조건부 산술평균**을 맞히는데, RMSLE 가 원하는 것은 **조건부 로그평균**이다.
    """)
    return


@app.cell
def _(np, rmsle, tr):
    # 모델 없는 기준선들 — 전부 "log 공간 평균" 으로 집계한다
    import polars as _pl

    def group_baseline(df, keys):
        g = (
            df.with_columns(_ly=(_pl.col("count") + 1).log())
            .group_by(keys)
            .agg(_pl.col("_ly").mean())
            .with_columns(pred=_pl.col("_ly").exp() - 1)
        )
        return df.join(g.select(keys + ["pred"]), on=keys, how="left")["pred"].to_numpy()

    _y = tr["count"].to_numpy().astype(float)
    print("== 모델 없는 기준선 (train in-sample, 과소추정임에 주의) ==")
    for _keys in (["hour"], ["hour", "workingday"], ["hour", "weekday"],
                  ["hour", "workingday", "season"], ["hour", "weekday", "year", "month"]):
        _p = group_baseline(tr, _keys)
        print(f"  {str(_keys):46s} {rmsle(_y, _p):.5f}   (그룹 {tr.select(_keys).n_unique()}개)")
    return (group_baseline,)


@app.cell
def _(mo):
    mo.md("""
    **그래서 무엇을 바꾸는가.**

    - `sampleSubmission` 은 **전부 0** 이라 RMSLE **4.806** 짜리 바닥값이다.
      R² 때처럼 캐글이 기준점을 쥐어주지 않았다 → **로그평균 상수 1.4194 를 기준점으로 삼는다**
      (산술평균 1.5692 보다 낫다. 이 격차 자체가 지표의 성격이다)
    - **`hour` 한 열만으로 1.4194 → 0.7584** 다. 분산의 71% 가 시간대로 설명된다.
      `hour × workingday` 로 0.6030 까지 떨어진다 → **5단계 기준선(exp00)은 이 표로 한다**
    - 파이프라인에 `expm1` 복원 누락 가드를 박는다: 예측 평균이 train 평균의 1/10 미만이면
      (= log 공간 값을 그대로 냈다는 뜻) assert 로 터뜨린다
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ### 리더보드 분포 — 목표선을 어디에 둘 것인가

    | | RMSLE |
    |---|---|
    | 전부 0 (sampleSubmission) | 4.806 |
    | 로그평균 상수 | 1.419 |
    | LB 하위 10% | 1.252 |
    | LB 중앙값 | 0.496 |
    | LB 상위 25% | 0.448 |
    | LB 상위 10% | 0.409 |
    | LB 상위 5% | 0.390 |
    | LB 1위 | **0.338** (3,243팀) |

    **상위 구간은 그대로 믿지 않는다.** train 10,886 + test 6,493 = **17,379 행**이고
    이는 UCI `Bike Sharing Dataset` 의 `hour.csv` 전체 행수와 **정확히 같다**.
    즉 test 정답이 외부에 공개돼 있고, 2015년 당시 그것을 붙인 제출을 막을 방법이 없었다.
    → 천장은 1위 0.338 이 아니라 **"정직하게 푼 상위권"** 쪽이고,
    현실적 목표선은 **0.40 아래(상위 7%)**, 욕심내면 0.38 (상위 3.4%) 로 잡는다.
    """)
    return


@app.cell
def _(mo):
    mo.md("""## 3. datetime 패턴 — 무엇을 뽑을 것인가""")
    return


@app.cell
def _(np, pl, plt, tr):
    _agg = (
        tr.with_columns(ly=(pl.col("count") + 1).log())
        .group_by(["hour", "workingday"]).agg(pl.col("ly").mean().alias("m"))
        .sort(["workingday", "hour"])
    )
    _fig, _axes = plt.subplots(1, 3, figsize=(13, 3.2))
    for _wd, _lab in [(1, "workingday"), (0, "non-working")]:
        _s = _agg.filter(pl.col("workingday") == _wd)
        _axes[0].plot(_s["hour"], np.expm1(_s["m"]), marker="o", ms=3, label=_lab)
    _axes[0].set_title("hour × workingday (log-mean count)")
    _axes[0].set_xlabel("hour"); _axes[0].legend(fontsize=8)

    _wk = (tr.with_columns(ly=(pl.col("count") + 1).log())
           .group_by("weekday").agg(pl.col("ly").mean()).sort("weekday"))
    _axes[1].bar(_wk["weekday"], np.expm1(_wk["ly"]))
    _axes[1].set_title("weekday (1=Mon)"); _axes[1].set_xlabel("weekday")

    _mo = (tr.with_columns(ly=(pl.col("count") + 1).log(), ym=pl.col("datetime").dt.strftime("%y-%m"))
           .group_by("ym").agg(pl.col("ly").mean()).sort("ym"))
    _axes[2].plot(range(_mo.height), np.expm1(_mo["ly"]), marker="o", ms=3)
    _axes[2].set_xticks(range(0, _mo.height, 3))
    _axes[2].set_xticklabels(_mo["ym"][::3], rotation=45, fontsize=7)
    _axes[2].set_title("month trend (year effect?)")
    plt.tight_layout()
    _fig
    return


@app.cell
def _(np, pl, tr):
    # 각 datetime 파생 열이 단독으로 log1p(count) 의 분산을 얼마나 설명하나
    _ly = np.log1p(tr["count"].to_numpy().astype(float))
    _tot = _ly.var()
    print("단일 열의 설명력 (그룹 평균으로만 설명, log 공간 R²)")
    for _col in ["hour", "weekday", "workingday", "holiday", "season", "weather",
                 "year", "month", "day", "temp", "atemp", "humidity", "windspeed"]:
        _g = (tr.with_columns(ly=(pl.col("count") + 1).log())
              .group_by(_col).agg(pl.col("ly").mean().alias("m"), pl.len()))
        _pred = tr.join(_g.select([_col, "m"]), on=_col, how="left")["m"].to_numpy()
        _r2 = 1 - ((_ly - _pred) ** 2).mean() / _tot
        print(f"  {_col:11s} 고유값 {_g.height:4d}  log-R² {_r2: .4f}")
    return


@app.cell
def _(mo):
    mo.md("""
    **그래서 무엇을 바꾸는가.**

    - `hour` 가 압도적이고(**단독 log-R² 0.715**, 2위 `atemp` 0.165의 4배), 그 모양이 `workingday` 에 따라 **완전히 다르다**
      (평일은 8시·17~18시 쌍봉 출퇴근, 휴일은 정오~오후 단봉). → **hour × workingday 상호작용**이
      1순위 피처다. 트리 모델이 알아서 잡을 수 있지만, 명시적으로 넣는 실험을 7단계에 둔다
    - `year` 가 단독으로도 의미 있다(2012 > 2011 성장 추세). test 가 같은 24개월 안에 있으므로
      **year 는 외삽이 아니라 보간**이다 → 써도 된다
    - `day` 는 train 1~19 / test 20~31 로 **값 자체가 겹치지 않는다 → 절대 피처로 쓰면 안 된다**
    - 순환 인코딩(sin/cos)은 트리에서 보통 무용하지만, hour 를 범주로 줄지 수치로 줄지와 함께
      7단계 변수로 둔다
    """)
    return


@app.cell
def _(mo):
    mo.md("""## 4. casual / registered 구조""")
    return


@app.cell
def _(np, pl, plt, tr):
    assert (tr["casual"] + tr["registered"] - tr["count"]).abs().max() == 0
    print("casual + registered == count : 전 행 일치 ✓")
    print("casual   평균/비중:", round(tr['casual'].mean(), 1),
          round(tr['casual'].sum() / tr['count'].sum() * 100, 1), "%")
    print("registered 평균/비중:", round(tr['registered'].mean(), 1),
          round(tr['registered'].sum() / tr['count'].sum() * 100, 1), "%")
    print("casual==0 인 행:", int((tr['casual'] == 0).sum()),
          "| registered==0:", int((tr['registered'] == 0).sum()))
    print()
    _c = (tr.with_columns(lc=(pl.col("casual") + 1).log(), lr=(pl.col("registered") + 1).log())
          .group_by(["hour", "workingday"]).agg(pl.col("lc").mean(), pl.col("lr").mean())
          .sort(["workingday", "hour"]))
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for _i, _wd in enumerate([1, 0]):
        _s = _c.filter(pl.col("workingday") == _wd)
        _axes[_i].plot(_s["hour"], np.expm1(_s["lc"]), marker="o", ms=3, label="casual")
        _axes[_i].plot(_s["hour"], np.expm1(_s["lr"]), marker="o", ms=3, label="registered")
        _axes[_i].set_title(f"workingday={_wd}"); _axes[_i].legend(fontsize=8)
    plt.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md("""
    **그래서 무엇을 바꾸는가.**

    - test 에 두 열이 **없다 → 피처로 쓸 수 없다**(확정)
    - 대신 **두 타깃의 시간 패턴이 다르다**: registered 는 평일 출퇴근 쌍봉, casual 은 주말 주간 단봉.
      하나의 모델로 합계를 맞히는 것보다 **따로 예측해 합치는** 쪽이 유리할 수 있다 → 7단계 실험
    - 다만 RMSLE 는 **합계에 대해** 계산된다. `expm1(pred_casual) + expm1(pred_registered)` 로
      원공간에서 더해야 하고, 이때 각각의 로그평균 예측을 더한 값은 합계의 로그평균이 아니다.
      → 이 접근은 **이론적 보장이 없는 경험적 선택**이다. 실험으로만 판정한다
    """)
    return


@app.cell
def _(mo):
    mo.md("""## 5. 결측·이상치·분포 shift""")
    return


@app.cell
def _(pl, te, tr):
    print("null 개수 (train):", {c: v for c, v in tr.null_count().row(0, named=True).items() if v})
    print("null 개수 (test) :", {c: v for c, v in te.null_count().row(0, named=True).items() if v})
    print()
    print("== 범주형 값 분포 (train % / test %) ==")
    for _col in ["season", "holiday", "workingday", "weather"]:
        _a = tr.group_by(_col).len().sort(_col)
        _b = te.group_by(_col).len().sort(_col)
        _at = {r[0]: round(r[1] / tr.height * 100, 2) for r in _a.iter_rows()}
        _bt = {r[0]: round(r[1] / te.height * 100, 2) for r in _b.iter_rows()}
        print(f"  {_col:11s} train {_at}")
        print(f"  {'':11s} test  {_bt}")
    print()
    print("windspeed==0 비율: train", round((tr['windspeed'] == 0).mean() * 100, 1),
          "% / test", round((te['windspeed'] == 0).mean() * 100, 1), "%  ← 센서 결측 의심")
    print()
    print("== 수치형 범위 ==")
    for _c2 in ["temp", "atemp", "humidity", "windspeed"]:
        print(f"  {_c2:10s} train [{tr[_c2].min()}, {tr[_c2].max()}] "
              f"mean {tr[_c2].mean():.2f} | test [{te[_c2].min()}, {te[_c2].max()}] mean {te[_c2].mean():.2f}")
    print()
    print("weather==4 (폭우/폭설):", tr.filter(pl.col('weather') == 4).height, "행 (train),",
          te.filter(pl.col('weather') == 4).height, "행 (test)")
    return


@app.cell
def _(mo):
    mo.md("""## 6. 신호의 상한 — 같은 조건인데 수요가 다른 정도""")
    return


@app.cell
def _(np, pl, tr):
    # datetime 을 빼고 "해석 가능한 조건" 이 같은 행 그룹 안의 분산 = 그 피처집합의 설명 불가 성분
    _ly = np.log1p(tr["count"].to_numpy().astype(float))
    _tot_var = _ly.var()
    print(f"log1p(count) 전체 분산 {_tot_var:.4f} (std {np.sqrt(_tot_var):.4f})")
    print()
    for _keys in (
        ["hour", "workingday"],
        ["hour", "workingday", "season"],
        ["hour", "weekday", "season", "weather"],
        ["year", "month", "hour", "weekday"],
        ["year", "month", "hour", "weekday", "weather"],
    ):
        _g = (tr.with_columns(ly=(pl.col("count") + 1).log())
              .group_by(_keys).agg(pl.col("ly").mean().alias("m"), pl.len().alias("n")))
        _pred = tr.join(_g.select(_keys + ["m"]), on=_keys, how="left")["m"].to_numpy()
        _within = ((_ly - _pred) ** 2).mean()
        _multi = _g.filter(pl.col("n") > 1).height
        print(f"  {str(_keys):48s} 그룹 {_g.height:5d} (n>1: {_multi:5d})  "
              f"그룹내 RMSE {np.sqrt(_within):.4f}")
    return


@app.cell
def _(mo):
    mo.md("""
    **주의 — 이 숫자는 천장이 아니다.**

    Mercedes 교훈 5 의 함정이 여기 있다. 그룹을 잘게 쪼갤수록 "그룹 내 분산"은 0 에 수렴하는데,
    그건 **암기하면 맞는다**는 뜻일 뿐 일반화 가능한 상한이 아니다.
    위 표에서 `year, month, hour, weekday` 조합은 그룹당 평균 행수가 2~3 이라
    그 숫자를 천장으로 읽으면 안 된다.

    쓸 수 있는 것은 **`hour × workingday` 처럼 그룹당 행수가 충분한(수백) 조합의 그룹내 RMSE** 뿐이고,
    그것은 "이 피처만으로는 이보다 잘할 수 없다"는 **하한선**이다.
    진짜 천장은 날씨·추세를 더 쓸 수 있으므로 그보다 낮다.
    """)
    return


if __name__ == "__main__":
    app.run()
