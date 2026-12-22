import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Bike | 명절 후처리")


@app.cell
def _():
    from datetime import date

    import marimo as mo
    import numpy as np
    import polars as pl
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import GroupKFold

    return GroupKFold, RandomForestRegressor, date, mo, np, pl


@app.cell
def _(mo):
    mo.md("""
    # 명절 후처리 — train 으로 반증되는 가설을 어떻게 다룰까

    모델 밖에서 예측을 손본다. 주장은 하나다.

    > **추수감사절 · 크리스마스(이브) · 현충일은 집에 있는 날이라 자전거를 덜 탄다.**
    > 해당 날짜의 예측을 × 0.5 한다.

    이 주장에는 **train 으로 확인할 수 없다는 구조적 문제**가 있다.
    train 은 매월 1–19일인데, 저 네 날은 전부 **20일 이후**다 (5/30, 11/22·24, 12/24, 12/25).
    train 에 그 날이 아예 없다.

    그래서 두 가지를 분리해서 한다.

    1. **할 수 있는 검증을 먼저 한다** — train 에 있는 공휴일 13일로 "모델이 공휴일을 과대예측하는가"를 잰다.
       GroupKFold(day) OOF 를 쓴다. 하루가 통째로 검증 쪽에 가야 "그날을 본 적 없는 모델"이 된다
    2. **그 결과가 가설을 지지하지 않더라도, 가설이 반증된 것은 아니다**는 점을 분명히 한다.
       잰 것은 "train 공휴일"이고 주장은 "train 에 없는 특정 명절"이다. 같은 대상이 아니다
    """)
    return


@app.cell
def _(mo, pl):
    project_dir = mo.notebook_dir().parent

    def add_cols(df):
        _d = pl.col("datetime").dt
        return df.with_columns(year=_d.year(), month=_d.month(), day=_d.day(),
                               hour=_d.hour(), weekday=_d.weekday() - 1, date=_d.date())

    train = add_cols(pl.read_parquet(project_dir / "data" / "train.parquet"))
    test = add_cols(pl.read_parquet(project_dir / "data" / "test.parquet"))

    X_COLS = ["season", "holiday", "workingday", "weather", "temp", "atemp",
              "humidity", "windspeed", "year", "hour", "weekday"]
    return X_COLS, project_dir, test, train


@app.cell
def _(RandomForestRegressor, np):
    def rmsle(y, p):
        _p = np.clip(np.asarray(p, dtype=float), 0, None)
        return float(np.sqrt(np.mean((np.log1p(_p) - np.log1p(np.asarray(y, dtype=float))) ** 2)))

    def fit_predict(tr, te, cols, seed=42):
        _m = RandomForestRegressor(n_jobs=-1, random_state=seed)
        _m.fit(tr.select(cols).to_numpy(), np.log1p(tr["count"].to_numpy().astype(np.float64)))
        return np.clip(np.expm1(_m.predict(te.select(cols).to_numpy())), 0, None)

    return fit_predict, rmsle


@app.cell
def _(mo):
    mo.md("""
    ## 1. train 공휴일에서 모델이 과대예측하는가

    날짜마다 **`factor = exp(mean(log1p(y) − log1p(p)))`** 를 잰다.
    "그날 예측에 곱했으면 가장 잘 맞았을 배율"이고, log 공간 평균이라 RMSLE 와 결이 같다.
    1 보다 작으면 과대예측이다.
    """)
    return


@app.cell
def _(GroupKFold, X_COLS, fit_predict, np, pl, project_dir, rmsle, train):
    _oof = np.zeros(train.height)
    for _tr_i, _va_i in GroupKFold(n_splits=5).split(np.arange(train.height),
                                                     groups=train["day"].to_numpy()):
        _oof[_va_i] = fit_predict(train[_tr_i], train[_va_i], X_COLS)
    np.save(project_dir / "oof" / "05_rf_groupday_oof.npy", _oof)

    oof_df = train.select(["datetime", "date", "holiday", "workingday", "count"]).with_columns(
        pred=pl.Series(_oof))
    date_factor = oof_df.group_by("date").agg(
        pl.col("holiday").first(), pl.col("workingday").first(),
        ((pl.col("count").log1p() - pl.col("pred").log1p()).mean().exp()).alias("factor"),
    ).sort("date")

    print(f"전체 OOF RMSLE {rmsle(train['count'], _oof):.5f}")
    print(date_factor.group_by("holiday").agg(
        pl.len().alias("날짜 수"), pl.col("factor").median().round(3).alias("factor 중앙값"),
        pl.col("factor").quantile(0.1).round(3).alias("10%"),
        pl.col("factor").quantile(0.9).round(3).alias("90%")).sort("holiday"))
    print()
    print("train 의 공휴일 13일:")
    print(date_factor.filter(pl.col("holiday") == 1).select("date", "factor"))
    return date_factor, oof_df


@app.cell
def _(date_factor, np, oof_df, pl, project_dir, rmsle):
    _hol = oof_df.filter(pl.col("holiday") == 1)
    _y, _p = _hol["count"].to_numpy(), _hol["pred"].to_numpy()
    est = float(np.exp(np.log(date_factor.filter(pl.col("holiday") == 1)["factor"]).mean()))
    holiday_scores = pl.DataFrame([
        {"후처리": _k, "공휴일 행 RMSLE": round(rmsle(_y, _p * _f), 5)}
        for _k, _f in {"없음": 1.0, "× 0.5": 0.5, f"× {est:.3f} (train 추정)": est}.items()])

    from datetime import datetime as _dtm
    _new = pl.DataFrame({
        "time": _dtm.now().strftime("%Y-%m-%d %H:%M:%S"), "notebook": "05_postprocess.py",
        "model": ["rf_post_none", "rf_post_x0.5", "rf_post_xest"],
        "validation": "group_day_holiday_rows", "rmsle": holiday_scores["공휴일 행 RMSLE"]})
    _path = project_dir / "eval" / "scores.csv"
    (pl.concat([pl.read_csv(_path), _new]) if _path.exists() else _new).write_csv(_path)
    print(f"공휴일 행 {_hol.height}개 · train 추정 배율 {est:.3f}")
    print(holiday_scores)
    holiday_scores
    return


@app.cell
def _(mo):
    mo.md("""
    ### 읽기 — train 은 "손대지 말라"고 한다

    - 공휴일 13일의 factor 중앙값이 1 에 가깝다. **`holiday` 열이 이미 입력에 있어 모델이 반영하고 있다**
    - 그런데 **공휴일끼리 성격이 크게 갈린다** — 독립기념일은 1 을 넘고(더 탐), 노동절·새해 대체공휴일은 0.7–0.8 이다.
      공휴일 행 RMSLE 가 전체 OOF 보다 큰 것도 이 산포 때문이다
    - 그래서 **train 공휴일 전부에 × 0.5 를 하면 크게 나빠진다.** train 추정 배율은 1 근처다

    **여기서 멈추면 "후처리 기각"이다. 그런데 그건 틀린 결론이 될 수 있다.**
    잰 것은 `holiday == 1` 인 train 날짜이고, 주장은 "추수감사절·크리스마스·현충일"이다.
    train 에는 그 네 날이 **하나도 없다**. 서로 다른 모집단에 대고 물은 셈이다.

    실제로 test 의 크리스마스 이브는 `holiday == 0` 이다 — 데이터상 공휴일이 아니다.
    "공휴일이면 낮춘다"가 아니라 **"이 특정 날들은 train 의 공휴일과 성격이 다르다"** 가 주장의 내용이고,
    그것은 제출로만 판정된다.
    """)
    return


@app.cell
def _(mo):
    mo.md("""## 2. 후처리 적용""")
    return


@app.cell
def _(X_COLS, date, fit_predict, np, pl, project_dir, test, train):
    POST_DATES = {
        "현충일":        [date(2011, 5, 30), date(2012, 5, 28)],
        "추수감사절":    [date(2011, 11, 24), date(2012, 11, 22)],
        "크리스마스 이브": [date(2011, 12, 24), date(2012, 12, 24)],
        "크리스마스":     [date(2011, 12, 25), date(2012, 12, 25)],
    }
    FACTOR = 0.5

    _flat = [_d for _ds in POST_DATES.values() for _d in _ds]
    mask = test["date"].is_in(_flat).to_numpy()
    base_pred = fit_predict(train, test, X_COLS, seed=42)
    assert base_pred.mean() > train["count"].mean() * 0.3, "expm1 복원 누락 의심"
    post_pred = np.where(mask, base_pred * FACTOR, base_pred)

    pl.DataFrame({"datetime": test["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                  "count": post_pred}).write_csv(
        project_dir / "submissions" / "exp04_rf_base_holiday_x0.5.csv")
    print(f"→ submissions/exp04_rf_base_holiday_x0.5.csv")
    print(f"손댄 행 {int(mask.sum())}개 / {test.height} ({mask.mean()*100:.1f}%)")
    print(f"평균 {base_pred.mean():.2f} → {post_pred.mean():.2f}")
    print(test.filter(pl.Series(mask)).group_by("date").agg(
        pl.len().alias("행 수"), pl.col("holiday").first()).sort("date"))
    return (base_pred,)


@app.cell
def _(mo):
    mo.md("""
    ### 날짜 목록으로 고른다 — 행 번호로 고르면 안 되는 이유

    같은 후처리를 `sub.iloc[6332:6354]` 처럼 **행 번호**로 적을 수도 있다.
    그러나 **test 에는 빠진 시각이 있어 "하루 = 24행"이 성립하지 않는다**
    (예: 2012-12-25 는 23행). 행 번호로 적으면 날이 갈수록 범위가 밀린다.

    아래에서 우리 날짜 목록과, 흔히 도는 행 번호 범위를 직접 비교한다.
    """)
    return


@app.cell
def _(np, pl, test):
    ILOC_RANGES = [(1258, 1269), (4492, 4515), (6308, 6330), (3041, 3063),
                   (6332, 6354), (3065, 3087), (5992, 6015), (2771, 2794)]
    _iloc = np.zeros(test.height, dtype=bool)
    for _a, _b in ILOC_RANGES:
        _iloc[_a:_b] = True
    print("행 번호 범위가 실제로 가리키는 시각:")
    for _a, _b in ILOC_RANGES:
        print(f"  [{_a}:{_b}]  {test['datetime'][_a]} ~ {test['datetime'][_b - 1]}")
    return


@app.cell
def _(base_pred, np, pl, project_dir, test):
    _sub = pl.read_csv(project_dir / "submissions" / "exp04_rf_base_holiday_x0.5.csv")
    assert _sub.height == test.height and _sub.columns == ["datetime", "count"]
    assert _sub["datetime"].to_list() == test["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S").to_list()
    assert (_sub["count"].to_numpy() >= 0).all()
    _d = np.log1p(_sub["count"].to_numpy()) - np.log1p(base_pred)
    print("제출 포맷 검증 통과")
    print(f"후처리 전후 예측 거리(RMSLE) {np.sqrt(np.mean(_d ** 2)):.5f}")
    return


if __name__ == "__main__":
    app.run()
