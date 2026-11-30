import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Mercedes | AutoGluon")


@app.cell
def _():
    import os
    import time
    import marimo as mo
    import numpy as np
    import pandas as pd
    import polars as pl
    from autogluon.tabular import TabularPredictor

    return TabularPredictor, mo, np, os, pd, pl, time


@app.cell
def _(mo):
    mo.md("""
    # Mercedes AutoGluon — 상한 확인

    목적은 두 가지다.

    1. **상한** — catboost 0.567(OOF) 을 AutoML 이 얼마나 넘는가
    2. **구조 검증** — 베이스라인에서 "OOF 상관 0.98, 스태킹 여지 없음"이라고 결론냈다.
       AutoGluon 의 L1→L2 개선폭이 이걸 확인하는지 본다. Otto 에선 L2 가 −0.05 를 벌었다

    Otto ISSUE 반영: `OMP_NUM_THREADS=1`, `dynamic_stacking=False`, `pandas<3`, 별도 venv.
    """)
    return


@app.cell
def _(os):
    PRESETS = "best_quality"
    TIME_LIMIT = int(os.environ.get("AG_TIME_LIMIT", "900"))
    NUM_BAG_FOLDS = 5
    NUM_STACK_LEVELS = 1
    {"presets": PRESETS, "time_limit": TIME_LIMIT, "bag_folds": NUM_BAG_FOLDS,
     "stack_levels": NUM_STACK_LEVELS, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")}
    return NUM_BAG_FOLDS, NUM_STACK_LEVELS, PRESETS, TIME_LIMIT


@app.cell
def _(mo, pl):
    project_dir = mo.notebook_dir().parent
    data_dir = project_dir / "data"
    train_pl = pl.read_parquet(data_dir / "train.parquet")
    test_pl = pl.read_parquet(data_dir / "test.parquet")
    # Enum → 문자열. AutoGluon 이 범주형을 스스로 감지하게 둔다
    CAT = [c for c in test_pl.columns if test_pl[c].dtype == pl.Enum]
    train = train_pl.drop("ID").with_columns(pl.col(CAT).cast(pl.String)).to_pandas()
    test = test_pl.drop("ID").with_columns(pl.col(CAT).cast(pl.String)).to_pandas()
    test_ids = test_pl["ID"].to_numpy()
    {"train": train.shape, "test": test.shape, "cat": CAT}
    return project_dir, test, test_ids, train


@app.cell
def _(
    NUM_BAG_FOLDS,
    NUM_STACK_LEVELS,
    PRESETS,
    TIME_LIMIT,
    TabularPredictor,
    project_dir,
    time,
    train,
):
    _t0 = time.time()
    predictor = TabularPredictor(
        label="y",
        eval_metric="r2",
        path=str(project_dir / "ag_models"),
        verbosity=2,
    ).fit(
        train,
        presets=PRESETS,
        time_limit=TIME_LIMIT,
        dynamic_stacking=False,
        num_stack_levels=NUM_STACK_LEVELS,
        num_bag_folds=NUM_BAG_FOLDS,
    )
    run_time = time.time() - _t0
    print(f"FIT_DONE {run_time:.0f}s")
    return predictor, run_time


@app.cell
def _(mo):
    mo.md("""## 리더보드""")
    return


@app.cell
def _(pl, predictor, project_dir):
    leaderboard = pl.from_pandas(predictor.leaderboard(silent=True))
    leaderboard.write_csv(project_dir / "eval" / "autogluon_leaderboard.csv")
    print(f"LEADERBOARD_ROWS={leaderboard.height}")
    leaderboard.select("model", "score_val", "stack_level", "fit_time", "pred_time_val")
    return (leaderboard,)


@app.cell
def _(mo):
    mo.md("""
    ## L1 → L2 개선폭

    같은 알고리즘이 1층에서 2층으로 가며 얼마나 좋아졌는가.
    Otto 에선 LightGBMXT 가 −0.056, CatBoost 가 −0.049 였다.
    """)
    return


@app.cell
def _(leaderboard, pl):
    _lb = leaderboard.with_columns(
        pl.col("model").str.replace(r"_BAG_L\d$", "").alias("algo")
    )
    _l1 = _lb.filter(pl.col("stack_level") == 1).select("algo", pl.col("score_val").alias("L1"))
    _l2 = _lb.filter(pl.col("stack_level") == 2).select("algo", pl.col("score_val").alias("L2"))
    l1l2 = _l1.join(_l2, on="algo", how="inner").with_columns(
        (pl.col("L2") - pl.col("L1")).alias("개선")
    ).sort("개선", descending=True)
    l1l2
    return


@app.cell
def _(mo):
    mo.md("""
    ## OOF 저장 — 우리 CV 척도로 다시 잰다

    AutoGluon 의 `score_val` 은 자기 fold 분할 기준이다. 우리 OOF 와 **같은 4,209행**으로
    R² 를 다시 계산하고, catboost OOF 와의 상관도 본다.
    """)
    return


@app.cell
def _(np, predictor, project_dir, train):
    y = train["y"].to_numpy().astype(np.float64)
    oof_ag = predictor.predict_oof().to_numpy().astype(np.float64)
    r2_ag = 1 - ((y - oof_ag) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    np.save(project_dir / "oof" / "autogluon_oof.npy", oof_ag)

    oof_cb = np.mean([np.load(project_dir / "oof" / f"catboost_seed{s}_oof.npy") for s in [0, 1, 2]], axis=0)
    oof_x0 = np.mean([np.load(project_dir / "oof" / f"X0_levelmean_seed{s}_oof.npy") for s in [0, 1, 2]], axis=0)
    r2_cb = 1 - ((y - oof_cb) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    corr_cb = float(np.corrcoef(oof_ag, oof_cb)[0, 1])
    corr_x0 = float(np.corrcoef(oof_ag, oof_x0)[0, 1])
    blend = 1 - ((y - (oof_ag + oof_cb) / 2) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"OOF_R2 ag={r2_ag:.4f} cb={r2_cb:.4f} corr={corr_cb:.4f}")
    {"autogluon OOF R²": round(r2_ag, 4), "catboost OOF R²": round(r2_cb, 4),
     "ag–catboost 상관": round(corr_cb, 4), "ag–X0기준선 상관": round(corr_x0, 4),
     "ag+catboost 평균 R²": round(blend, 4)}
    return


@app.cell
def _(mo):
    mo.md("""## 제출 파일""")
    return


@app.cell
def _(np, pd, predictor, project_dir, test, test_ids):
    pred = predictor.predict(test).to_numpy().astype(np.float64)
    np.save(project_dir / "oof" / "autogluon_test.npy", pred)
    sub = pd.DataFrame({"ID": test_ids.astype(int), "y": pred})
    sub.to_csv(project_dir / "submissions" / "exp02_autogluon.csv", index=False)
    print(f"SUBMISSION_WRITTEN rows={len(sub)} mean={pred.mean():.3f} std={pred.std():.3f}")
    sub.describe()
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
