import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Mercedes | exp CV 분할")


@app.cell
def _():
    import time
    import marimo as mo
    import numpy as np
    import polars as pl
    from sklearn.model_selection import KFold, StratifiedKFold
    from catboost import CatBoostRegressor

    return CatBoostRegressor, KFold, StratifiedKFold, mo, np, pl, time


@app.cell
def _(mo):
    mo.md("""
    # 실험 A — CV 분할 방식

    목표가 "믿을 수 있는 검증 체계"다. 지금까지 `KFold(5, shuffle)` 로 쟀는데,
    fold 하나의 R² 는 0.43~0.64 로 요동쳤고 OOF 전체로 재야 ±0.001 이었다.

    **모델은 catboost base 로 고정. 바꾸는 변수: fold 나누는 방법만.**

    | 방식 | |
    |---|---|
    | kfold5 | 현행 |
    | strat5 | y 10분위 층화 — fold 마다 y 분포가 같아진다. 이상치 행도 매번 같은 구간 |
    | kfold10 | fold 10개 (421행) |
    | strat10 | 층화 + 10 fold |

    판정 기준: **시드 간 OOF 산포**가 줄면 더 안정적인 체계다. fold 산포는 참고.
    """)
    return


@app.cell
def _(mo, np, pl):
    project_dir = mo.notebook_dir().parent
    train = pl.read_parquet(project_dir / "data" / "train.parquet")
    test = pl.read_parquet(project_dir / "data" / "test.parquet")
    CAT = [c for c in test.columns if test[c].dtype == pl.Enum]
    BIN = [c for c in test.columns if c != "ID" and c not in CAT]
    CAT_IDX = list(range(len(CAT)))
    y = train["y"].to_numpy().astype(np.float64)
    X = np.empty((train.height, len(CAT) + len(BIN)), dtype=object)
    X[:, :len(CAT)] = train.select(CAT).with_columns(pl.all().cast(pl.String)).to_numpy()
    X[:, len(CAT):] = train.select(BIN).to_numpy().astype(np.float64)
    x0 = train["X0"].to_physical().to_numpy()
    # 층화용 y 구간: 10분위
    y_bin = np.digitize(y, np.quantile(y, np.linspace(0.1, 0.9, 9)))
    {"y_bin 분포": np.bincount(y_bin).tolist()}
    return CAT_IDX, X, project_dir, x0, y, y_bin


@app.cell
def _(CAT_IDX, CatBoostRegressor, KFold, StratifiedKFold, X, np, time, x0, y, y_bin):
    import collections

    SEEDS = [0, 1, 2]

    def r2(yt, yp):
        return 1.0 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()

    def splitter(scheme, seed):
        n = 10 if scheme.endswith("10") else 5
        if scheme.startswith("strat"):
            return StratifiedKFold(n, shuffle=True, random_state=seed).split(X, y_bin)
        return KFold(n, shuffle=True, random_state=seed).split(X)

    def run_cat(scheme):
        rows = []
        for seed in SEEDS:
            t0 = time.time()
            oof = np.zeros(len(y)); folds = []
            for f, (trn, val) in enumerate(splitter(scheme, seed)):
                m = CatBoostRegressor(
                    iterations=500, learning_rate=0.05, depth=5, cat_features=CAT_IDX,
                    random_seed=seed * 100 + f, verbose=0, thread_count=1, allow_writing_files=False,
                )
                m.fit(X[trn], y[trn])
                oof[val] = m.predict(X[val])
                folds.append(r2(y[val], oof[val]))
            rows.append({"scheme": scheme, "model": "catboost", "seed": seed, "oof_r2": r2(y, oof),
                         "fold_min": min(folds), "fold_max": max(folds), "fold_sd": float(np.std(folds, ddof=1)),
                         "sec": time.time() - t0})
        return rows

    def run_x0(scheme):
        rows = []
        for seed in SEEDS:
            oof = np.zeros(len(y)); folds = []
            for trn, val in splitter(scheme, seed):
                d = collections.defaultdict(list)
                for k, v in zip(x0[trn], y[trn]):
                    d[k].append(v)
                mm = {k: np.mean(v) for k, v in d.items()}
                fb = y[trn].mean()
                oof[val] = [mm.get(k, fb) for k in x0[val]]
                folds.append(r2(y[val], oof[val]))
            rows.append({"scheme": scheme, "model": "X0_levelmean", "seed": seed, "oof_r2": r2(y, oof),
                         "fold_min": min(folds), "fold_max": max(folds), "fold_sd": float(np.std(folds, ddof=1)),
                         "sec": 0.0})
        return rows

    return run_cat, run_x0


@app.cell
def _(run_cat, run_x0):
    SCHEMES = ["kfold5", "strat5", "kfold10", "strat10"]
    all_rows = []
    for sc in SCHEMES:
        all_rows += run_x0(sc)
        all_rows += run_cat(sc)
        print(f"DONE {sc}")
    return (all_rows,)


@app.cell
def _(mo):
    mo.md("""## 결과 — 시드 간 산포와 fold 산포""")
    return


@app.cell
def _(all_rows, pl, project_dir):
    summary = (
        pl.DataFrame(all_rows).group_by("scheme", "model")
        .agg(
            pl.col("oof_r2").mean().alias("OOF 평균"),
            pl.col("oof_r2").std().alias("시드 sd"),
            (pl.col("oof_r2").max() - pl.col("oof_r2").min()).alias("시드 폭"),
            pl.col("fold_min").min().alias("fold 최저"),
            pl.col("fold_max").max().alias("fold 최고"),
            pl.col("fold_sd").mean().alias("fold sd 평균"),
            pl.col("sec").mean().alias("초/시드"),
        )
        .sort("model", "scheme")
        .with_columns(pl.all().exclude("scheme", "model").round(4))
    )
    summary.write_csv(project_dir / "eval" / "exp_cv_scheme.csv")
    pl.DataFrame(all_rows).write_csv(project_dir / "eval" / "exp_cv_scheme_raw.csv")
    summary
    return (summary,)


@app.cell
def _(all_rows, pl):
    # 같은 시드에서 catboost − X0 차이가 방식마다 얼마나 안정적인가 (모델 비교 신뢰도)
    _df = pl.DataFrame(all_rows)
    gap = (
        _df.filter(pl.col("model") == "catboost").select("scheme", "seed", pl.col("oof_r2").alias("cat"))
        .join(_df.filter(pl.col("model") == "X0_levelmean").select("scheme", "seed", pl.col("oof_r2").alias("x0")), on=["scheme", "seed"])
        .with_columns((pl.col("cat") - pl.col("x0")).alias("cat−x0"))
        .group_by("scheme").agg(pl.col("cat−x0").mean().alias("차이 평균"), pl.col("cat−x0").std().alias("차이 sd"))
        .sort("scheme").with_columns(pl.all().exclude("scheme").round(4))
    )
    gap
    return


@app.cell
def _(mo):
    mo.md("""
    ## 그래서 무엇을 바꾸는가

    | 방식 | catboost OOF | 시드 sd | fold 최저~최고 | fold sd |
    |---|---|---|---|---|
    | **kfold5 (현행)** | 0.5670 | **0.0008** | 0.456~0.640 | 0.057 |
    | strat5 | 0.5681 | 0.0011 | 0.450~0.623 | 0.058 |
    | kfold10 | 0.5680 | 0.0008 | 0.342~0.686 | 0.085 |
    | strat10 | 0.5674 | 0.0025 | 0.366~0.706 | 0.081 |

    ### 1. 층화는 도움이 안 됐다

    strat5 의 fold sd 0.058 vs kfold5 0.057 — 같다. 시드 sd 는 오히려 조금 커졌다.
    y 를 10분위로 층화해도 **이상치 행(265)은 결국 어느 한 fold 에 들어가고**,
    그 fold 의 분모가 4% 커지는 건 변하지 않는다. 층화가 고르는 건 분포 모양이지
    한 행의 무게가 아니다.

    ### 2. 10-fold 는 fold 점수를 더 흔든다

    fold 가 421행이 되니 fold sd 가 0.057 → 0.085 로 **1.5배**. 각 fold 모델은 90% 데이터로
    학습해서 OOF 전체는 +0.001 좋아지지만, 시간이 2배고 시드 sd 는 같거나 나빠진다.
    "fold 별 점수는 못 믿는다"는 결론이 더 강해질 뿐이다.

    ### 3. 결정 — kfold5 유지

    네 방식 모두 **OOF 전체 기준 시드 sd 0.001~0.0025** 로 비슷하고, 현행이 가장 작다.
    분할 방식으로 CV 신뢰도를 더 올릴 여지는 없다. 신뢰도는 분할이 아니라
    **"fold 가 아닌 OOF 전체로 잰다 + 시드 3개"** 에서 나왔고, 그건 이미 하고 있다.

    아래 표(cat−x0 차이의 시드 sd)는 "모델 간 비교가 방식마다 얼마나 안정적인가"다.
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
