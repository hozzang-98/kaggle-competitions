import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Bike | casual/registered 분리 예측")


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
    # casual / registered 분리 예측

    `02_eda.py` 에서 본 것:

    - `casual + registered = count` 가 **전 행 일치**
    - 비중은 registered 81.2% / casual 18.8%
    - **시간 패턴이 다르다** — registered 는 평일 출퇴근 쌍봉, casual 은 주말 주간 단봉
    - test 에 두 열이 없으므로 **피처로는 못 쓴다**. 쓸 수 있는 길은 따로 예측해 합치는 것뿐

    ## 이론적 경고를 먼저 적는다

    RMSLE 는 **합계**에 대해 계산된다. 그런데 `log1p` 로 각각 학습하면
    모델이 맞히는 것은 각 성분의 **조건부 로그평균**이고,
    `expm1(ŷ_c) + expm1(ŷ_r)` 는 합계의 로그평균이 **아니다**.

    즉 이 접근에는 **이론적 보장이 없다.** 성분별 오차가 상쇄되면 이득이고,
    두 모델의 치우침이 같은 방향이면 손해다. 실험으로만 판정한다.

    네 가지를 같은 체계로 잰다.

    | | |
    |---|---|
    | A | count 직접 (= exp05, 기준) |
    | B | casual·registered 각각 log1p → expm1 후 합 |
    | C | 각각 **raw** 로 학습 후 합 (log 변환 없이) |
    | D | B 와 A 의 평균 (섞어 보기) |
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

    return BASE, project_dir, rmsle, split_iter, test, train


@app.cell
def _(CatBoostRegressor, np):
    def fit_one(tr, te, cols, target_col, seed, log=True):
        _y = tr[target_col].to_numpy().astype(np.float64)
        _m = CatBoostRegressor(depth=5, random_seed=seed, verbose=0, allow_writing_files=False)
        _m.fit(tr.select(cols).to_numpy(), np.log1p(_y) if log else _y)
        _p = _m.predict(te.select(cols).to_numpy())
        return np.clip(np.expm1(_p) if log else _p, 0, None)

    return (fit_one,)


@app.cell
def _(BASE, fit_one, np, pl, rmsle, split_iter, time, train):
    SEEDS = [0, 1]
    _t0 = time.time()
    _rows = []
    oof_store = {}
    for _kind in ["group_day", "day_split"]:
        _acc = {k: [] for k in "ABCD"}
        for _seed in SEEDS:
            _n = train.height
            _oA = np.full(_n, np.nan); _oB = np.full(_n, np.nan); _oC = np.full(_n, np.nan)
            for _tr_i, _va_i in split_iter(train, _kind, _seed):
                _tr, _va = train[_tr_i], train[_va_i]
                _oA[_va_i] = fit_one(_tr, _va, BASE, "count", _seed)
                _oB[_va_i] = (fit_one(_tr, _va, BASE, "casual", _seed)
                              + fit_one(_tr, _va, BASE, "registered", _seed))
                _oC[_va_i] = (fit_one(_tr, _va, BASE, "casual", _seed, log=False)
                              + fit_one(_tr, _va, BASE, "registered", _seed, log=False))
            _m = ~np.isnan(_oA)
            _y = train["count"].to_numpy()[_m]
            _oD = np.expm1((np.log1p(_oA) + np.log1p(_oB)) / 2)  # log 공간 평균
            _acc["A"].append(rmsle(_y, _oA[_m])); _acc["B"].append(rmsle(_y, _oB[_m]))
            _acc["C"].append(rmsle(_y, _oC[_m])); _acc["D"].append(rmsle(_y, _oD[_m]))
            oof_store[f"{_kind}__A__s{_seed}"] = _oA
            oof_store[f"{_kind}__B__s{_seed}"] = _oB
        _rows.append({"validation": _kind,
                      **{f"{k}": round(float(np.mean(v)), 5) for k, v in _acc.items()}})
        print(f"  {_kind} 완료 ({time.time() - _t0:.0f}s)")

    split_scores = pl.DataFrame(_rows).rename({
        "A": "A count 직접", "B": "B 분리 log1p", "C": "C 분리 raw", "D": "D A+B 평균"})
    print(f"\n{split_scores}")
    print(f"총 {time.time() - _t0:.0f}s")
    split_scores
    return oof_store, split_scores


@app.cell
def _(np, oof_store, project_dir, split_scores, pl):
    from datetime import datetime as _dtm

    np.savez_compressed(project_dir / "oof" / "09_split_targets_oof.npz", **oof_store)
    _now = _dtm.now().strftime("%Y-%m-%d %H:%M:%S")
    _new = (split_scores.unpivot(index="validation", variable_name="방식", value_name="rmsle")
            .select(pl.lit(_now).alias("time"), pl.lit("09_split_targets.py").alias("notebook"),
                    ("cat_d5_split_" + pl.col("방식").str.slice(0, 1)).alias("model"),
                    "validation", "rmsle"))
    _path = project_dir / "eval" / "scores.csv"
    (pl.concat([pl.read_csv(_path), _new]) if _path.exists() else _new).write_csv(_path)
    print(f"→ {_path} (+{_new.height} 행) · oof/09_split_targets_oof.npz")
    return


@app.cell
def _(mo):
    mo.md("""
    ## 성분별로 따로 보기 — 어느 쪽이 어려운가

    합계 점수만 보면 "왜" 가 안 보인다. casual·registered 각각의 RMSLE 를 따로 잰다.
    casual 은 0 인 행이 986개(9%)라 비율 오차가 크게 튄다.
    """)
    return


@app.cell
def _(BASE, fit_one, np, pl, rmsle, split_iter, train):
    _rows = []
    for _col in ["casual", "registered", "count"]:
        _oof = np.full(train.height, np.nan)
        for _tr_i, _va_i in split_iter(train, "group_day", 0):
            _oof[_va_i] = fit_one(train[_tr_i], train[_va_i], BASE, _col, 0)
        _y = train[_col].to_numpy()
        _rows.append({"타깃": _col, "RMSLE": round(rmsle(_y, _oof), 5),
                      "0인 행": int((_y == 0).sum()),
                      "평균": round(float(_y.mean()), 1)})
    component_scores = pl.DataFrame(_rows)
    print(component_scores)
    component_scores
    return


if __name__ == "__main__":
    app.run()
