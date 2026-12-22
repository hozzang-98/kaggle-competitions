import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Bike | GBDT 비교")


@app.cell
def _():
    import time

    import marimo as mo
    import numpy as np
    import polars as pl
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import GroupKFold
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostRegressor

    return CatBoostRegressor, GroupKFold, RandomForestRegressor, lgb, mo, np, pl, time, xgb


@app.cell
def _(mo):
    mo.md("""
    # 모델 축을 연다 — RF 기본값이 천장인가

    지금까지 만진 축은 셋이다: 타깃 변환 · 날짜 피처 · 후처리.
    **모델 축은 통째로 비어 있었다** — 받은 세트가 RandomForest 기본값으로 끝냈고 우리도 따라왔다.

    여기서 두 가지를 한다.

    1. **모델 4종 비교** — RF · LightGBM · XGBoost · CatBoost 를 **전부 기본값**으로.
       피처·타깃·검증을 exp01 과 똑같이 고정한다. 바뀌는 것은 모델뿐이다
    2. **깊이 축을 모델마다 따로 연다** — Mercedes 교훈 2.
       거기서 catboost 깊이가 안 통하길래 xgb 도 그럴 거라 가정했다가 네 칸(depth 6→2)을 놓쳤다.
       **한 모델의 결론을 다른 모델로 옮기지 않는다**

    기준점: exp01 (RF 기본값) **day_split 0.33986 / group_day 0.34302 / LB 0.39430**.
    채택 기준의 바닥선은 **0.0003** — 구현 디테일만으로 LB 가 그만큼 움직인다 (ISSUE #1).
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

    X_COLS = ["season", "holiday", "workingday", "weather", "temp", "atemp",
              "humidity", "windspeed", "year", "hour", "weekday"]
    KINDS = ["random", "day_split", "group_day"]
    SEEDS = [0, 1, 2]

    def split_iter(df, kind, seed):
        _idx = np.arange(df.height)
        if kind == "day_split":
            _d = df["day"].to_numpy()
            yield _idx[_d <= 14], _idx[_d >= 15]
        elif kind == "random":
            _rng = np.random.default_rng(seed)
            _va = _rng.random(df.height) < 5 / 19
            yield _idx[~_va], _idx[_va]
        else:
            for _a, _b in GroupKFold(n_splits=5).split(_idx, groups=df["day"].to_numpy()):
                yield _a, _b

    def rmsle(y, p):
        _p = np.clip(np.asarray(p, dtype=float), 0, None)
        return float(np.sqrt(np.mean((np.log1p(_p) - np.log1p(np.asarray(y, dtype=float))) ** 2)))

    print("피처", len(X_COLS), "개 (exp01 과 동일) ·", train.height, "행")
    return KINDS, SEEDS, X_COLS, project_dir, rmsle, split_iter, test, train


@app.cell
def _(CatBoostRegressor, RandomForestRegressor, lgb, np, xgb):
    def make_model(name, seed, **kw):
        """전부 기본값. 바꾸는 것은 시드와, 2절에서 깊이 하나뿐이다."""
        if name == "rf":
            return RandomForestRegressor(n_jobs=-1, random_state=seed,
                                         **{k: v for k, v in kw.items() if k != "depth"},
                                         **({"max_depth": kw["depth"]} if kw.get("depth") else {}))
        if name == "lgbm":
            return lgb.LGBMRegressor(random_state=seed, verbose=-1, n_jobs=-1,
                                     **({"max_depth": kw["depth"]} if kw.get("depth") else {}))
        if name == "xgb":
            return xgb.XGBRegressor(random_state=seed, n_jobs=-1, verbosity=0,
                                    **({"max_depth": kw["depth"]} if kw.get("depth") else {}))
        if name == "cat":
            return CatBoostRegressor(random_seed=seed, verbose=0, allow_writing_files=False,
                                     **({"depth": kw["depth"]} if kw.get("depth") else {}))
        raise ValueError(name)

    def fit_predict(name, tr, te, cols, seed, **kw):
        _m = make_model(name, seed, **kw)
        _m.fit(tr.select(cols).to_numpy(), np.log1p(tr["count"].to_numpy().astype(np.float64)))
        return np.clip(np.expm1(_m.predict(te.select(cols).to_numpy())), 0, None)

    MODELS = ["rf", "lgbm", "xgb", "cat"]
    return MODELS, fit_predict


@app.cell
def _(mo):
    mo.md("""## 1. 모델 4종 — 전부 기본값, 피처·타깃·검증 고정""")
    return


@app.cell
def _(KINDS, MODELS, SEEDS, X_COLS, fit_predict, np, pl, project_dir, rmsle,
      split_iter, time, train):
    _t0 = time.time()
    _rows, _oof_store = [], {}
    for _name in MODELS:
        for _kind in KINDS:
            _s = []
            for _seed in SEEDS:
                _oof = np.full(train.height, np.nan)
                for _tr_i, _va_i in split_iter(train, _kind, _seed):
                    _oof[_va_i] = fit_predict(_name, train[_tr_i], train[_va_i], X_COLS, _seed)
                _m = ~np.isnan(_oof)
                _s.append(rmsle(train["count"].to_numpy()[_m], _oof[_m]))
                _oof_store[f"{_name}__{_kind}__s{_seed}"] = _oof
            _rows.append({"model": _name, "validation": _kind,
                          "rmsle": round(float(np.mean(_s)), 5),
                          "seed_sd": round(float(np.std(_s)), 5)})
        print(f"  {_name} 완료 ({time.time() - _t0:.0f}s)")

    np.savez_compressed(project_dir / "oof" / "06_gbdt_oof.npz", **_oof_store)
    model_scores = pl.DataFrame(_rows).pivot("validation", index="model", values="rmsle")
    sd_scores = pl.DataFrame(_rows).pivot("validation", index="model", values="seed_sd")
    print(f"\n== RMSLE (시드 3개 평균) ==\n{model_scores}")
    print(f"\n== 시드 간 sd ==\n{sd_scores}")
    print(f"총 {time.time() - _t0:.0f}s → oof/06_gbdt_oof.npz")
    model_scores
    return model_scores, sd_scores


@app.cell
def _(mo):
    mo.md("""
    ## 2. 깊이 축 — 모델마다 따로 연다

    Mercedes 교훈 2 그대로다. **한 모델의 깊이 결론을 다른 모델로 옮기지 않는다.**
    기본값이 모델마다 다르고(RF 는 무제한, lgbm −1, xgb 6, cat 6), 트리 구조도 다르다
    (CatBoost 는 symmetric tree 라 같은 숫자가 같은 용량을 뜻하지 않는다).

    검증은 **`group_day`** 로 한다 — 시드 sd 가 가장 작아(0.0005) 신호를 보기 좋다.
    """)
    return


@app.cell
def _(X_COLS, fit_predict, np, pl, project_dir, rmsle, split_iter, time, train):
    DEPTHS = [2, 3, 4, 5, 6, 8, 10]
    DEPTH_SEEDS = [0, 1]
    _t0 = time.time()
    _rows = []
    for _name in ["lgbm", "xgb", "cat"]:
        for _depth in DEPTHS:
            _s = []
            for _seed in DEPTH_SEEDS:
                _oof = np.full(train.height, np.nan)
                for _tr_i, _va_i in split_iter(train, "group_day", _seed):
                    _oof[_va_i] = fit_predict(_name, train[_tr_i], train[_va_i],
                                              X_COLS, _seed, depth=_depth)
                _s.append(rmsle(train["count"].to_numpy(), _oof))
            _rows.append({"model": _name, "depth": _depth,
                          "rmsle": round(float(np.mean(_s)), 5)})
        print(f"  {_name} 깊이 스윕 완료 ({time.time() - _t0:.0f}s)")
    depth_scores = pl.DataFrame(_rows).pivot("model", index="depth", values="rmsle")
    print(f"\n== group_day RMSLE (시드 0·1 평균) ==\n{depth_scores}")
    depth_scores
    return (depth_scores,)


@app.cell
def _(depth_scores, model_scores, pl, project_dir, sd_scores):
    from datetime import datetime as _dtm

    _now = _dtm.now().strftime("%Y-%m-%d %H:%M:%S")
    _a = (model_scores.unpivot(index="model", variable_name="validation", value_name="rmsle")
          .select(pl.lit(_now).alias("time"), pl.lit("06_gbdt.py").alias("notebook"),
                  pl.col("model").alias("model"), "validation", "rmsle"))
    _b = (depth_scores.unpivot(index="depth", variable_name="model", value_name="rmsle")
          .select(pl.lit(_now).alias("time"), pl.lit("06_gbdt.py").alias("notebook"),
                  (pl.col("model") + "_d" + pl.col("depth").cast(pl.String)).alias("model"),
                  pl.lit("group_day").alias("validation"), "rmsle"))
    _new = pl.concat([_a, _b])
    _path = project_dir / "eval" / "scores.csv"
    (pl.concat([pl.read_csv(_path), _new]) if _path.exists() else _new).write_csv(_path)
    print(f"→ {_path} (+{_new.height} 행)")
    print(sd_scores)
    return


if __name__ == "__main__":
    app.run()
