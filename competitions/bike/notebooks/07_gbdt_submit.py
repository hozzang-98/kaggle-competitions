import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Bike | CatBoost 제출본")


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
    # CatBoost 제출본 — exp05 · exp06

    `06_gbdt.py` 에서 CatBoost 가 가장 좋았다 (group_day 0.31062, RF 대비 **−0.0324**).
    깊이는 5 가 최적이었지만 기본값 6 과 −0.0007 차이라 사실상 동률이다 — 그래도 바닥을 쓴다.

    **한 번에 하나만 바꾼다.** exp01(RF) 대비 바뀌는 것은 모델뿐이고,
    exp06 은 exp05 에 후처리만 얹는다. 시드 평균은 쓰지 않는다 —
    그걸 같이 넣으면 "모델 이득"과 "시드 평균 이득"이 섞인다. (후보로 남겨둔다)

    | | 모델 | 후처리 | 시드 |
    |---|---|---|---|
    | exp01 | RF 기본값 | 없음 | 42 |
    | exp04 | RF 기본값 | 명절 ×0.5 | 42 |
    | **exp05** | **CatBoost depth5** | 없음 | 42 |
    | **exp06** | **CatBoost depth5** | **명절 ×0.5** | 42 |
    """)
    return


@app.cell
def _(CatBoostRegressor, mo, np, pl):
    project_dir = mo.notebook_dir().parent

    def add_cols(df):
        _d = pl.col("datetime").dt
        return df.with_columns(year=_d.year(), month=_d.month(), day=_d.day(),
                               hour=_d.hour(), weekday=_d.weekday() - 1, date=_d.date())

    train = add_cols(pl.read_parquet(project_dir / "data" / "train.parquet"))
    test = add_cols(pl.read_parquet(project_dir / "data" / "test.parquet"))
    X_COLS = ["season", "holiday", "workingday", "weather", "temp", "atemp",
              "humidity", "windspeed", "year", "hour", "weekday"]

    _m = CatBoostRegressor(depth=5, random_seed=42, verbose=0, allow_writing_files=False)
    _m.fit(train.select(X_COLS).to_numpy(),
           np.log1p(train["count"].to_numpy().astype(np.float64)))
    base_pred = np.clip(np.expm1(_m.predict(test.select(X_COLS).to_numpy())), 0, None)

    # expm1 복원 가드 — log 공간 값을 그대로 내면 평균이 한 자릿수가 된다
    assert base_pred.mean() > train["count"].mean() * 0.3, "expm1 복원 누락 의심"
    print(f"학습 완료 · 예측 평균 {base_pred.mean():.2f} (train 평균 {train['count'].mean():.2f})")
    print(f"예측 범위 [{base_pred.min():.2f}, {base_pred.max():.2f}]")
    return base_pred, project_dir, test, train


@app.cell
def _(base_pred, date, np, pl, project_dir, test, train):
    POST_DATES = {
        "현충일": [date(2011, 5, 30), date(2012, 5, 28)],
        "추수감사절": [date(2011, 11, 24), date(2012, 11, 22)],
        "크리스마스 이브": [date(2011, 12, 24), date(2012, 12, 24)],
        "크리스마스": [date(2011, 12, 25), date(2012, 12, 25)],
    }
    _flat = [_d for _ds in POST_DATES.values() for _d in _ds]
    _mask = test["date"].is_in(_flat).to_numpy()
    post_pred = np.where(_mask, base_pred * 0.5, base_pred)

    _dt = test["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    _sample = pl.read_csv(project_dir / "data" / "raw" / "sampleSubmission.csv")
    for _file, _p in [("exp05_cat_d5.csv", base_pred),
                      ("exp06_cat_d5_holiday_x0.5.csv", post_pred)]:
        _sub = pl.DataFrame({"datetime": _dt, "count": _p})
        # 제출 포맷 검증 — 컬럼명·순서·행수·음수
        assert _sub.columns == _sample.columns, _sub.columns
        assert _sub.height == _sample.height == 6493
        assert _sub["datetime"].to_list() == _sample["datetime"].to_list()
        assert (_sub["count"].to_numpy() >= 0).all()
        _sub.write_csv(project_dir / "submissions" / _file)
        print(f"→ submissions/{_file} (평균 {_p.mean():.2f})")

    print(f"\n후처리 대상 {int(_mask.sum())}행 ({_mask.mean()*100:.1f}%)")
    _d = np.log1p(post_pred) - np.log1p(base_pred)
    print(f"exp05 ↔ exp06 예측 거리(RMSLE) {np.sqrt(np.mean(_d ** 2)):.5f}")
    return


@app.cell
def _(base_pred, np, pl, project_dir):
    # 직전 최선(exp04, RF+후처리)과 얼마나 다른 예측인가 — 블렌딩 여지 확인용
    _prev = pl.read_csv(project_dir / "submissions" / "exp04_rf_base_holiday_x0.5.csv")["count"].to_numpy()
    _cur = pl.read_csv(project_dir / "submissions" / "exp06_cat_d5_holiday_x0.5.csv")["count"].to_numpy()
    _d = np.log1p(_cur) - np.log1p(_prev)
    print(f"exp04(RF) ↔ exp06(cat) 예측 거리(RMSLE) {np.sqrt(np.mean(_d ** 2)):.5f}")
    print(f"log 공간 상관 {np.corrcoef(np.log1p(_cur), np.log1p(_prev))[0, 1]:.5f}")
    print("→ 상관이 0.99 미만이면 블렌딩에 여지가 있다 (Mercedes 는 0.998 이라 안 먹혔다)")
    return


if __name__ == "__main__":
    app.run()
