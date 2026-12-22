import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Bike | 순환 인코딩 재검증")


@app.cell
def _():
    from datetime import date

    import marimo as mo
    import numpy as np
    import polars as pl
    from catboost import CatBoostRegressor
    from sklearn.model_selection import GroupKFold

    return CatBoostRegressor, GroupKFold, date, mo, np, pl


@app.cell
def _(mo):
    mo.md("""
    # 순환 인코딩 재검증 — 내 후보 설계가 틀렸다

    `08_feature_eng.py` 의 ② "순환 인코딩"을 **시간 구조와 무관한 축**으로 분류하고
    "CV 를 믿어도 된다"고 적었다. **틀렸다.** 그 후보에는 `month` 가 들어 있었다.

    ```python
    CYC = [hour_sin, hour_cos, wd_sin, wd_cos, mon_sin, mon_cos]
                                              └──────┬──────┘
                                        month 를 sin/cos 로 바꾼 것일 뿐
    ```

    `month` 는 이 대회의 대표적 함정이다 (exp03: CV −0.0139 → LB **+0.0380**).
    sin/cos 로 감싸도 담긴 정보는 같다 — 모델은 여전히 **"그 달 1~19일의 수요 수준"**을 외운다.

    제출로 확인됐다.

    | | CV group_day | LB | |
    |---|---:|---:|---|
    | exp06 기준 | 0.31017 | **0.35233** | |
    | exp07 (+순환 6개) | 0.30419 (−0.0060) | **0.35728** (+0.0050) | ✗ 뒤집힘 |
    | exp08 (+순환 +elapsed) | 0.30295 (−0.0072) | **0.37582** (+0.0235) | ✗ 크게 뒤집힘 |

    **둘 다 CV 는 좋아지고 LB 는 나빠졌다.** 공통 원인이 `month` 다.

    여기서 `month` 를 뺀 순수 순환 인코딩을 다시 잰다.
    **hour 와 weekday 는 train/test 양쪽에 같은 값이 다 있으므로 함정이 아니다.**
    """)
    return


@app.cell
def _(CatBoostRegressor, GroupKFold, mo, np, pl):
    project_dir = mo.notebook_dir().parent

    def add_cols(df):
        _d = pl.col("datetime").dt
        _df = df.with_columns(year=_d.year(), month=_d.month(), day=_d.day(),
                              hour=_d.hour(), weekday=_d.weekday() - 1, date=_d.date())
        _h = pl.col("hour") * (2 * np.pi / 24)
        _w = pl.col("weekday") * (2 * np.pi / 7)
        _m = pl.col("month") * (2 * np.pi / 12)
        return _df.with_columns(hour_sin=_h.sin(), hour_cos=_h.cos(),
                                wd_sin=_w.sin(), wd_cos=_w.cos(),
                                mon_sin=_m.sin(), mon_cos=_m.cos())

    train = add_cols(pl.read_parquet(project_dir / "data" / "train.parquet"))
    test = add_cols(pl.read_parquet(project_dir / "data" / "test.parquet"))
    BASE = ["season", "holiday", "workingday", "weather", "temp", "atemp",
            "humidity", "windspeed", "year", "hour", "weekday"]

    def split_iter(df, kind, seed):
        _idx = np.arange(df.height)
        if kind == "day_split":
            _d = df["day"].to_numpy()
            yield _idx[_d <= 14], _idx[_d >= 15]
        else:
            for _a, _b in GroupKFold(n_splits=5).split(_idx, groups=df["day"].to_numpy()):
                yield _a, _b

    def rmsle(y, p):
        _p = np.clip(np.asarray(p, dtype=float), 0, None)
        return float(np.sqrt(np.mean((np.log1p(_p) - np.log1p(np.asarray(y, dtype=float))) ** 2)))

    def fit(tr, te, cols, seed):
        _m = CatBoostRegressor(depth=5, random_seed=seed, verbose=0, allow_writing_files=False)
        _m.fit(tr.select(cols).to_numpy(), np.log1p(tr["count"].to_numpy().astype(np.float64)))
        return np.clip(np.expm1(_m.predict(te.select(cols).to_numpy())), 0, None)

    return BASE, fit, project_dir, rmsle, split_iter, test, train


@app.cell
def _(BASE, fit, np, pl, rmsle, split_iter, train):
    VARIANTS = {
        "기준 (피처 11)": [],
        "+ hour sin/cos 만": ["hour_sin", "hour_cos"],
        "+ hour · weekday sin/cos": ["hour_sin", "hour_cos", "wd_sin", "wd_cos"],
        "+ month sin/cos 만 (함정)": ["mon_sin", "mon_cos"],
        "+ 전부 6개 (= exp07)": ["hour_sin", "hour_cos", "wd_sin", "wd_cos", "mon_sin", "mon_cos"],
    }
    _rows = []
    for _name, _extra in VARIANTS.items():
        _cols = BASE + _extra
        _r = {"후보": _name}
        for _kind in ["group_day", "day_split"]:
            _s = []
            for _seed in [0, 1]:
                _oof = np.full(train.height, np.nan)
                for _tr_i, _va_i in split_iter(train, _kind, _seed):
                    _oof[_va_i] = fit(train[_tr_i], train[_va_i], _cols, _seed)
                _m = ~np.isnan(_oof)
                _s.append(rmsle(train["count"].to_numpy()[_m], _oof[_m]))
            _r[_kind] = round(float(np.mean(_s)), 5)
        _rows.append(_r)
        print(f"  {_name:28s} {_r['group_day']:.5f} / {_r['day_split']:.5f}")

    cyc_scores = pl.DataFrame(_rows)
    _b = cyc_scores.row(0, named=True)
    cyc_scores = cyc_scores.with_columns(
        [(pl.col(_k) - _b[_k]).round(5).alias(f"Δ {_k}") for _k in ["group_day", "day_split"]])
    print(f"\n{cyc_scores}")
    cyc_scores
    return (cyc_scores,)


@app.cell
def _(BASE, CatBoostRegressor, date, np, pl, project_dir, test, train):
    # exp09 — month 를 뺀 순환 인코딩 + 후처리
    COLS = BASE + ["hour_sin", "hour_cos", "wd_sin", "wd_cos"]
    _m = CatBoostRegressor(depth=5, random_seed=42, verbose=0, allow_writing_files=False)
    _m.fit(train.select(COLS).to_numpy(), np.log1p(train["count"].to_numpy().astype(np.float64)))
    _p = np.clip(np.expm1(_m.predict(test.select(COLS).to_numpy())), 0, None)
    assert _p.mean() > train["count"].mean() * 0.3

    POST = [date(2011, 5, 30), date(2012, 5, 28), date(2011, 11, 24), date(2012, 11, 22),
            date(2011, 12, 24), date(2012, 12, 24), date(2011, 12, 25), date(2012, 12, 25)]
    _mask = test["date"].is_in(POST).to_numpy()
    _out = np.where(_mask, _p * 0.5, _p)

    _sample = pl.read_csv(project_dir / "data" / "raw" / "sampleSubmission.csv")
    _sub = pl.DataFrame({"datetime": test["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S"), "count": _out})
    assert _sub.columns == _sample.columns and _sub.height == 6493
    assert _sub["datetime"].to_list() == _sample["datetime"].to_list()
    assert (_sub["count"].to_numpy() >= 0).all()
    _sub.write_csv(project_dir / "submissions" / "exp09_cat_d5_cyclic_hw_holiday.csv")
    print(f"→ submissions/exp09_cat_d5_cyclic_hw_holiday.csv (평균 {_out.mean():.2f})")
    return


@app.cell
def _(cyc_scores, pl, project_dir):
    from datetime import datetime as _dtm

    _now = _dtm.now().strftime("%Y-%m-%d %H:%M:%S")
    _new = (cyc_scores.select("후보", "group_day", "day_split")
            .unpivot(index="후보", variable_name="validation", value_name="rmsle")
            .select(pl.lit(_now).alias("time"), pl.lit("13_cyclic_nomonth.py").alias("notebook"),
                    ("cat_d5_cyc_" + pl.col("후보")).alias("model"), "validation", "rmsle"))
    _path = project_dir / "eval" / "scores.csv"
    (pl.concat([pl.read_csv(_path), _new]) if _path.exists() else _new).write_csv(_path)
    print(f"→ {_path} (+{_new.height} 행)")
    return


if __name__ == "__main__":
    app.run()
