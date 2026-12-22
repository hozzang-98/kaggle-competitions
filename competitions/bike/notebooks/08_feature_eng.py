import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Bike | 피처 엔지니어링")


@app.cell
def _():
    import time

    import marimo as mo
    import numpy as np
    import polars as pl
    from catboost import CatBoostRegressor
    from sklearn.model_selection import GroupKFold

    return CatBoostRegressor, GroupKFold, mo, np, pl, time


@app.cell
def _(mo):
    mo.md("""
    # 피처 엔지니어링 — 처음으로 실제 변수가 되는 축

    [[Mercedes]] 는 익명 피처 376개라 해석이 불가능했다. 여기는 전부 뜻이 있다.
    `02_eda.py` 에서 나온 단서로 후보를 만든다.

    | 후보 | 근거 (02_eda) |
    |---|---|
    | `hour × workingday` 교차 | `workingday` 단독 log-R² 0.0002 인데 `hour` 와 묶으면 0.758→0.603 |
    | 순환 인코딩 sin/cos | hour 23시와 0시가 트리에서 멀다. 트리엔 보통 무용하지만 확인 |
    | `windspeed==0` 플래그 | train 12.1% / test 13.4% — 센서 결측이 0 으로 들어온 것으로 의심 |
    | 날씨 조합 (체감·습도) | atemp·humidity 가 단독 log-R² 0.16 / 0.15 로 hour 다음 |
    | `weather==4` 병합 | train 에 1행뿐이라 모델이 못 배운다 → 3 으로 합친다 |
    | 연속 시간축 (경과 개월) | year+month 를 한 축으로. `month` 함정을 피하면서 추세만 |

    **규칙: 한 번에 하나만 추가한다.** 기준은 exp05 설정(CatBoost depth5 · log1p · 피처 11개).
    채택 기준은 **0.0003**(구현 노이즈 바닥선)이 아니라 **0.002** 로 둔다 —
    CV 개선분의 85%만 LB 로 넘어왔으므로, LB 에서 0.0017 이상 벌어야 의미가 있다.
    """)
    return


@app.cell
def _(GroupKFold, mo, np, pl):
    project_dir = mo.notebook_dir().parent

    def add_cols(df):
        _d = pl.col("datetime").dt
        return df.with_columns(year=_d.year(), month=_d.month(), day=_d.day(),
                               hour=_d.hour(), weekday=_d.weekday() - 1)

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

    print("기준 피처", len(BASE), "개 ·", train.height, "행")
    return BASE, project_dir, rmsle, split_iter, test, train


@app.cell
def _(pl):
    # 후보별 "열 추가" 함수. 원본은 건드리지 않는다
    def f_hour_x_working(df):
        return df.with_columns(hour_x_work=(pl.col("hour") * 2 + pl.col("workingday")).cast(pl.Int16))

    def f_cyclic(df):
        import numpy as _np
        _h = pl.col("hour") * (2 * _np.pi / 24)
        _w = pl.col("weekday") * (2 * _np.pi / 7)
        _m = pl.col("month") * (2 * _np.pi / 12)
        return df.with_columns(hour_sin=_h.sin(), hour_cos=_h.cos(),
                               wd_sin=_w.sin(), wd_cos=_w.cos(),
                               mon_sin=_m.sin(), mon_cos=_m.cos())

    def f_wind_zero(df):
        return df.with_columns(wind_zero=(pl.col("windspeed") == 0).cast(pl.Int8))

    def f_weather_mix(df):
        return df.with_columns(
            discomfort=pl.col("atemp") - 0.55 * (1 - pl.col("humidity") / 100) * (pl.col("atemp") - 14.5),
            temp_gap=pl.col("atemp") - pl.col("temp"),
            hum_x_temp=pl.col("humidity") * pl.col("atemp") / 100,
        )

    def f_weather4(df):
        return df.with_columns(weather=pl.when(pl.col("weather") == 4).then(3)
                               .otherwise(pl.col("weather")).cast(pl.Int8))

    def f_elapsed(df):
        return df.with_columns(elapsed=((pl.col("year") - 2011) * 12 + pl.col("month")).cast(pl.Int16))

    CANDIDATES = {
        "① hour × workingday 교차": (f_hour_x_working, ["hour_x_work"]),
        "② 순환 인코딩 sin/cos": (f_cyclic, ["hour_sin", "hour_cos", "wd_sin", "wd_cos", "mon_sin", "mon_cos"]),
        "③ windspeed==0 플래그": (f_wind_zero, ["wind_zero"]),
        "④ 날씨 조합 3개": (f_weather_mix, ["discomfort", "temp_gap", "hum_x_temp"]),
        "⑤ weather 4→3 병합": (f_weather4, []),
        "⑥ 경과 개월 (추세)": (f_elapsed, ["elapsed"]),
    }
    return (CANDIDATES,)


@app.cell
def _(CANDIDATES, CatBoostRegressor, BASE, np, pl, rmsle, split_iter, time, train):
    SEEDS = [0, 1]

    def _fit(tr, te, cols, seed):
        _m = CatBoostRegressor(depth=5, random_seed=seed, verbose=0, allow_writing_files=False)
        _m.fit(tr.select(cols).to_numpy(), np.log1p(tr["count"].to_numpy().astype(np.float64)))
        return np.clip(np.expm1(_m.predict(te.select(cols).to_numpy())), 0, None)

    def _score(df, cols, kind):
        _s = []
        for _seed in SEEDS:
            _oof = np.full(df.height, np.nan)
            for _tr_i, _va_i in split_iter(df, kind, _seed):
                _oof[_va_i] = _fit(df[_tr_i], df[_va_i], cols, _seed)
            _m = ~np.isnan(_oof)
            _s.append(rmsle(df["count"].to_numpy()[_m], _oof[_m]))
        return float(np.mean(_s))

    _t0 = time.time()
    _rows = [{"후보": "기준 (exp05 피처 11개)",
              "group_day": round(_score(train, BASE, "group_day"), 5),
              "day_split": round(_score(train, BASE, "day_split"), 5)}]
    print(f"  기준 완료 ({time.time() - _t0:.0f}s)")
    for _name, (_fn, _new) in CANDIDATES.items():
        _df = _fn(train)
        _cols = BASE + _new
        _rows.append({"후보": _name,
                      "group_day": round(_score(_df, _cols, "group_day"), 5),
                      "day_split": round(_score(_df, _cols, "day_split"), 5)})
        print(f"  {_name} 완료 ({time.time() - _t0:.0f}s)")

    feat_scores = pl.DataFrame(_rows)
    _b = feat_scores.row(0, named=True)
    feat_scores = feat_scores.with_columns(
        [(pl.col(_k) - _b[_k]).round(5).alias(f"Δ {_k}") for _k in ["group_day", "day_split"]])
    print(f"\n{feat_scores}")
    print(f"총 {time.time() - _t0:.0f}s")
    feat_scores
    return (feat_scores,)


@app.cell
def _(feat_scores, pl, project_dir):
    from datetime import datetime as _dtm

    _now = _dtm.now().strftime("%Y-%m-%d %H:%M:%S")
    _new = (feat_scores.select("후보", "group_day", "day_split")
            .unpivot(index="후보", variable_name="validation", value_name="rmsle")
            .select(pl.lit(_now).alias("time"), pl.lit("08_feature_eng.py").alias("notebook"),
                    ("cat_d5_" + pl.col("후보").str.slice(0, 2)).alias("model"), "validation", "rmsle"))
    _path = project_dir / "eval" / "scores.csv"
    (pl.concat([pl.read_csv(_path), _new]) if _path.exists() else _new).write_csv(_path)
    print(f"→ {_path} (+{_new.height} 행)")
    return


if __name__ == "__main__":
    app.run()
