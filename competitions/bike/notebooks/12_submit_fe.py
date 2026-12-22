import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Bike | 피처 추가 제출본")


@app.cell
def _():
    from datetime import date

    import marimo as mo
    import numpy as np
    import polars as pl
    from catboost import CatBoostRegressor

    return CatBoostRegressor, date, mo, np, pl


@app.cell
def _(mo):
    mo.md("""
    # exp07 · exp08 — 순환 인코딩과 "경과 개월" 함정 가르기

    `08_feature_eng.py` 에서 기준(0.002)을 넘은 후보가 둘이었다.

    | 후보 | group_day | day_split | 성격 |
    |---|---:|---:|---|
    | ② 순환 인코딩 sin/cos | −0.0060 | −0.0038 | **시간 구조와 무관** → CV 를 믿어도 된다 |
    | ⑥ 경과 개월 `elapsed` | −0.0072 | −0.0108 | **`month` 를 품고 있다** → 함정 의심 |

    ⑥ 은 exp03(`+month`)과 패턴이 같다 — CV −0.0139 였는데 LB **+0.0380**.
    모델이 배우는 것이 "2012년 3월"이 아니라 **"2012년 3월 1~19일의 수요 수준"**이기 때문이다.

    두 벌을 내서 가른다. **exp07 이 좋아지고 exp08 이 나빠지면 ⑥ 은 함정 확정**이다.

    | | 피처 | 후처리 |
    |---|---|---|
    | exp06 (현재 최선, LB 0.35233) | 기본 11 | ✓ |
    | **exp07** | 기본 11 + **순환 6** | ✓ |
    | **exp08** | 기본 11 + 순환 6 + **elapsed** | ✓ |
    """)
    return


@app.cell
def _(CatBoostRegressor, mo, np, pl):
    project_dir = mo.notebook_dir().parent

    def add_cols(df):
        _d = pl.col("datetime").dt
        _df = df.with_columns(year=_d.year(), month=_d.month(), day=_d.day(),
                              hour=_d.hour(), weekday=_d.weekday() - 1, date=_d.date())
        _h = pl.col("hour") * (2 * np.pi / 24)
        _w = pl.col("weekday") * (2 * np.pi / 7)
        _m = pl.col("month") * (2 * np.pi / 12)
        return _df.with_columns(
            hour_sin=_h.sin(), hour_cos=_h.cos(), wd_sin=_w.sin(), wd_cos=_w.cos(),
            mon_sin=_m.sin(), mon_cos=_m.cos(),
            elapsed=((pl.col("year") - 2011) * 12 + pl.col("month")).cast(pl.Int16))

    train = add_cols(pl.read_parquet(project_dir / "data" / "train.parquet"))
    test = add_cols(pl.read_parquet(project_dir / "data" / "test.parquet"))

    BASE = ["season", "holiday", "workingday", "weather", "temp", "atemp",
            "humidity", "windspeed", "year", "hour", "weekday"]
    CYC = ["hour_sin", "hour_cos", "wd_sin", "wd_cos", "mon_sin", "mon_cos"]

    def fit_predict(cols, seed=42):
        _m = CatBoostRegressor(depth=5, random_seed=seed, verbose=0, allow_writing_files=False)
        _m.fit(train.select(cols).to_numpy(),
               np.log1p(train["count"].to_numpy().astype(np.float64)))
        _p = np.clip(np.expm1(_m.predict(test.select(cols).to_numpy())), 0, None)
        assert _p.mean() > train["count"].mean() * 0.3, "expm1 복원 누락 의심"
        return _p

    pred07 = fit_predict(BASE + CYC)
    pred08 = fit_predict(BASE + CYC + ["elapsed"])
    print(f"exp07 예측 평균 {pred07.mean():.2f} · exp08 {pred08.mean():.2f}")
    return pred07, pred08, project_dir, test, train


@app.cell
def _(date, np, pl, pred07, pred08, project_dir, test, train):
    POST = {
        "현충일": [date(2011, 5, 30), date(2012, 5, 28)],
        "추수감사절": [date(2011, 11, 24), date(2012, 11, 22)],
        "크리스마스 이브": [date(2011, 12, 24), date(2012, 12, 24)],
        "크리스마스": [date(2011, 12, 25), date(2012, 12, 25)],
    }
    _flat = [_d for _ds in POST.values() for _d in _ds]
    _mask = test["date"].is_in(_flat).to_numpy()
    _dt = test["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    _sample = pl.read_csv(project_dir / "data" / "raw" / "sampleSubmission.csv")

    for _file, _p in [("exp07_cat_d5_cyclic_holiday.csv", pred07),
                      ("exp08_cat_d5_cyclic_elapsed_holiday.csv", pred08)]:
        _out = np.where(_mask, _p * 0.5, _p)
        _sub = pl.DataFrame({"datetime": _dt, "count": _out})
        assert _sub.columns == _sample.columns
        assert _sub.height == 6493
        assert _sub["datetime"].to_list() == _sample["datetime"].to_list()
        assert (_sub["count"].to_numpy() >= 0).all()
        _sub.write_csv(project_dir / "submissions" / _file)
        print(f"→ submissions/{_file} (평균 {_out.mean():.2f})")

    _prev = pl.read_csv(project_dir / "submissions" / "exp06_cat_d5_holiday_x0.5.csv")["count"].to_numpy()
    for _n, _p in [("exp07", pred07), ("exp08", pred08)]:
        _o = np.where(_mask, _p * 0.5, _p)
        _d = np.log1p(_o) - np.log1p(_prev)
        print(f"exp06 ↔ {_n} 예측 거리(RMSLE) {np.sqrt(np.mean(_d ** 2)):.5f}")
    return


if __name__ == "__main__":
    app.run()
