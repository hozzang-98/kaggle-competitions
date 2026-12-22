import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Bike | 하이퍼파라미터")


@app.cell
def _():
    import time

    import marimo as mo
    import numpy as np
    import polars as pl
    from catboost import CatBoostRegressor
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold

    return CatBoostRegressor, GroupKFold, lgb, mo, np, pl, time


@app.cell
def _(mo):
    mo.md("""
    # 하이퍼파라미터 — 깊이 말고 나머지

    `06_gbdt.py` 에서 깊이 축만 열었다. 나머지를 연다.
    **[[Mercedes]] 교훈 2: 모델마다 따로 연다.** cat 결론을 lgbm 으로 옮기지 않는다.

    | 축 | 왜 |
    |---|---|
    | `learning_rate` × `iterations` | GBDT 의 핵심 교환. 낮은 lr × 많은 반복이 보통 낫다 |
    | `l2_leaf_reg` / `reg_lambda` | 정규화. 1만 행이라 과적합 여지가 있다 |
    | `subsample` / `colsample` | **lgbm·xgb 가 시드 sd 0 이었던 원인.** 켜면 노이즈를 잴 수 있게 된다 |

    기준: cat depth5 **group_day 0.31017** / lgbm 기본 **0.31626**.
    채택 기준 **0.002** (CV 개선의 85%만 LB 로 넘어온다).
    검증은 `group_day`(시드 sd 가 가장 작다), 시드 0·1.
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
    BASE = ["season", "holiday", "workingday", "weather", "temp", "atemp",
            "humidity", "windspeed", "year", "hour", "weekday"]

    def split_iter(df, seed):
        _idx = np.arange(df.height)
        for _a, _b in GroupKFold(n_splits=5).split(_idx, groups=df["day"].to_numpy()):
            yield _a, _b

    def rmsle(y, p):
        _p = np.clip(np.asarray(p, dtype=float), 0, None)
        return float(np.sqrt(np.mean((np.log1p(_p) - np.log1p(np.asarray(y, dtype=float))) ** 2)))

    return BASE, project_dir, rmsle, split_iter, train


@app.cell
def _(BASE, CatBoostRegressor, lgb, np, rmsle, split_iter, train):
    SEEDS = [0, 1]

    def score(maker):
        _s = []
        for _seed in SEEDS:
            _oof = np.full(train.height, np.nan)
            for _tr_i, _va_i in split_iter(train, _seed):
                _tr, _va = train[_tr_i], train[_va_i]
                _m = maker(_seed)
                _m.fit(_tr.select(BASE).to_numpy(),
                       np.log1p(_tr["count"].to_numpy().astype(np.float64)))
                _oof[_va_i] = np.clip(np.expm1(_m.predict(_va.select(BASE).to_numpy())), 0, None)
            _s.append(rmsle(train["count"].to_numpy(), _oof))
        return float(np.mean(_s)), float(np.std(_s))

    def cat(**kw):
        return lambda s: CatBoostRegressor(depth=5, random_seed=s, verbose=0,
                                           allow_writing_files=False, **kw)

    def lgbm(**kw):
        return lambda s: lgb.LGBMRegressor(random_state=s, verbose=-1, n_jobs=-1, **kw)

    return cat, lgbm, score


@app.cell
def _(cat, pl, score, time):
    _t0 = time.time()
    CAT_GRID = {
        "기본 (depth5)": {},
        "lr 0.05 × 2000": dict(learning_rate=0.05, iterations=2000),
        "lr 0.03 × 3000": dict(learning_rate=0.03, iterations=3000),
        "lr 0.1 × 2000": dict(learning_rate=0.1, iterations=2000),
        "l2 1": dict(l2_leaf_reg=1),
        "l2 10": dict(l2_leaf_reg=10),
        "subsample 0.8": dict(subsample=0.8, bootstrap_type="Bernoulli"),
        "rsm 0.8 (열 샘플링)": dict(rsm=0.8),
        "lr 0.03 × 3000 + rsm 0.8": dict(learning_rate=0.03, iterations=3000, rsm=0.8),
    }
    _rows = []
    for _name, _kw in CAT_GRID.items():
        _m, _sd = score(cat(**_kw))
        _rows.append({"설정": _name, "rmsle": round(_m, 5), "seed_sd": round(_sd, 5)})
        print(f"  cat {_name:26s} {_m:.5f}  ({time.time() - _t0:.0f}s)")
    cat_scores = pl.DataFrame(_rows).with_columns(
        Δ=(pl.col("rmsle") - pl.col("rmsle").first()).round(5))
    print(f"\n{cat_scores}")
    cat_scores
    return (cat_scores,)


@app.cell
def _(lgbm, pl, score, time):
    _t0 = time.time()
    LGB_GRID = {
        "기본": {},
        "lr 0.05 × 500": dict(learning_rate=0.05, n_estimators=500),
        "lr 0.03 × 1000": dict(learning_rate=0.03, n_estimators=1000),
        "leaves 63": dict(num_leaves=63),
        "leaves 127 + lr 0.05 × 500": dict(num_leaves=127, learning_rate=0.05, n_estimators=500),
        "subsample 0.8": dict(subsample=0.8, subsample_freq=1),
        "colsample 0.8": dict(colsample_bytree=0.8),
        "lr 0.03 × 1000 + leaves 63 + 샘플링": dict(
            learning_rate=0.03, n_estimators=1000, num_leaves=63,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8),
    }
    _rows = []
    for _name, _kw in LGB_GRID.items():
        _m, _sd = score(lgbm(**_kw))
        _rows.append({"설정": _name, "rmsle": round(_m, 5), "seed_sd": round(_sd, 5)})
        print(f"  lgbm {_name:34s} {_m:.5f}  sd {_sd:.5f}  ({time.time() - _t0:.0f}s)")
    lgb_scores = pl.DataFrame(_rows).with_columns(
        Δ=(pl.col("rmsle") - pl.col("rmsle").first()).round(5))
    print(f"\n{lgb_scores}")
    lgb_scores
    return (lgb_scores,)


@app.cell
def _(cat_scores, lgb_scores, pl, project_dir):
    from datetime import datetime as _dtm

    _now = _dtm.now().strftime("%Y-%m-%d %H:%M:%S")
    _new = pl.concat([
        cat_scores.select(pl.lit(_now).alias("time"), pl.lit("10_hyperparams.py").alias("notebook"),
                          ("cat_" + pl.col("설정")).alias("model"),
                          pl.lit("group_day").alias("validation"), "rmsle"),
        lgb_scores.select(pl.lit(_now).alias("time"), pl.lit("10_hyperparams.py").alias("notebook"),
                          ("lgbm_" + pl.col("설정")).alias("model"),
                          pl.lit("group_day").alias("validation"), "rmsle"),
    ])
    _path = project_dir / "eval" / "scores.csv"
    (pl.concat([pl.read_csv(_path), _new]) if _path.exists() else _new).write_csv(_path)
    print(f"→ {_path} (+{_new.height} 행)")
    return


@app.cell
def _(mo):
    mo.md("""
    ## 샘플링을 켜면 노이즈를 잴 수 있다

    `06_gbdt.py` 에서 lgbm·xgb 의 시드 sd 가 **정확히 0** 이었다 — 기본 설정에 행·열 샘플링이
    없어 완전히 결정적이기 때문이다. `subsample`·`colsample` 을 켠 행의 `seed_sd` 를 보면
    **그 모델의 실제 노이즈 폭**이 처음으로 보인다. 채택 기준을 거기 맞춰야 한다.
    """)
    return


if __name__ == "__main__":
    app.run()
