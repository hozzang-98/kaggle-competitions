import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Mercedes | exp 시드 수 곡선")


@app.cell
def _():
    import time
    import marimo as mo
    import numpy as np
    import polars as pl
    from sklearn.model_selection import KFold
    from catboost import CatBoostRegressor

    return CatBoostRegressor, KFold, mo, np, pl, time


@app.cell
def _(mo):
    mo.md("""
    # 실험 B — 시드 평균은 얼마를 벌고 어디서 포화되나

    ④ 에서 catboost 변형끼리 섞는 건 상관 0.998 이라 "시드를 더 돌린 것"과 같았다.
    그럼 시드 자체를 늘리면 얼마나 오르는지 직접 잰다.

    catboost base 를 시드 0~9 로 10번 돌리고, **k 개 평균의 OOF R²** 를 k=1..10 에서 본다.
    k 개를 고르는 조합이 여러 개라 각 k 마다 무작위 부분집합 50개의 평균 ± sd.
    """)
    return


@app.cell
def _(mo, np, pl):
    project_dir = mo.notebook_dir().parent
    oof_dir = project_dir / "oof"
    train = pl.read_parquet(project_dir / "data" / "train.parquet")
    test = pl.read_parquet(project_dir / "data" / "test.parquet")
    CAT = [c for c in test.columns if test[c].dtype == pl.Enum]
    BIN = [c for c in test.columns if c != "ID" and c not in CAT]
    CAT_IDX = list(range(len(CAT)))
    y = train["y"].to_numpy().astype(np.float64)

    def to_cb(df):
        X = np.empty((df.height, len(CAT) + len(BIN)), dtype=object)
        X[:, :len(CAT)] = df.select(CAT).with_columns(pl.all().cast(pl.String)).to_numpy()
        X[:, len(CAT):] = df.select(BIN).to_numpy().astype(np.float64)
        return X

    X_tr, X_te = to_cb(train), to_cb(test)
    return CAT_IDX, X_te, X_tr, oof_dir, project_dir, y


@app.cell
def _(CAT_IDX, CatBoostRegressor, KFold, X_te, X_tr, np, oof_dir, time, y):
    SEEDS = list(range(10))

    def r2(yt, yp):
        return 1.0 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()

    def one_seed(seed):
        oof = np.zeros(len(y)); te = np.zeros(len(X_te))
        for f, (trn, val) in enumerate(KFold(5, shuffle=True, random_state=seed).split(y)):
            m = CatBoostRegressor(
                iterations=500, learning_rate=0.05, depth=5, cat_features=CAT_IDX,
                random_seed=seed * 100 + f, verbose=0, thread_count=1, allow_writing_files=False,
            )
            m.fit(X_tr[trn], y[trn])
            oof[val] = m.predict(X_tr[val])
            te += m.predict(X_te) / 5
        return oof, te

    OOF, TE = {}, {}
    for s in SEEDS:
        p_oof, p_te = oof_dir / f"catboost_seed{s}_oof.npy", oof_dir / f"catboost_seed{s}_test.npy"
        if p_oof.exists():
            OOF[s], TE[s] = np.load(p_oof), np.load(p_te)
        else:
            t0 = time.time()
            OOF[s], TE[s] = one_seed(s)
            np.save(p_oof, OOF[s]); np.save(p_te, TE[s])
            print(f"DONE seed{s} oof={r2(y, OOF[s]):.4f} {time.time() - t0:.0f}s")
    return OOF, SEEDS, TE, r2


@app.cell
def _(mo):
    mo.md("""## 시드별 단독 점수""")
    return


@app.cell
def _(OOF, SEEDS, pl, r2, y):
    singles = pl.DataFrame({"seed": SEEDS, "oof_r2": [round(r2(y, OOF[s]), 4) for s in SEEDS]})
    singles
    return


@app.cell
def _(mo):
    mo.md("""## k 개 평균의 OOF R² — 무작위 부분집합 50개""")
    return


@app.cell
def _(OOF, SEEDS, np, pl, project_dir, r2, y):
    rng = np.random.default_rng(0)
    rows = []
    for k in range(1, len(SEEDS) + 1):
        if k == len(SEEDS):
            scores = [r2(y, np.mean([OOF[s] for s in SEEDS], axis=0))]
        else:
            scores = []
            for _ in range(50):
                pick = rng.choice(SEEDS, size=k, replace=False)
                scores.append(r2(y, np.mean([OOF[s] for s in pick], axis=0)))
        rows.append({"k": k, "mean": float(np.mean(scores)), "sd": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
                     "min": float(np.min(scores)), "max": float(np.max(scores))})
    curve = pl.DataFrame(rows).with_columns(pl.all().exclude("k").round(4)).with_columns(
        (pl.col("mean") - pl.col("mean").shift(1)).round(4).alias("증분")
    )
    curve.write_csv(project_dir / "eval" / "exp_seed_curve.csv")
    curve
    return (curve,)


@app.cell
def _(curve, mo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _k = curve["k"].to_numpy(); _m = curve["mean"].to_numpy(); _sd = curve["sd"].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(_k, _m, yerr=_sd, fmt="o-", capsize=3)
    ax.set_xlabel("시드 수 k"); ax.set_ylabel("k개 평균 OOF R²"); ax.set_xticks(_k)
    ax.axhline(0.5613, ls="--", c="gray", lw=0.8); ax.text(10, 0.5613, "X0 기준선", va="bottom", ha="right", fontsize=8, c="gray")
    ax.grid(alpha=0.3)
    mo.mpl.interactive(fig) if hasattr(mo, "mpl") else fig
    return


@app.cell
def _(SEEDS, TE, np, pl, project_dir):
    _test = pl.read_parquet(project_dir / "data" / "test.parquet")
    _pred = np.mean([TE[s] for s in SEEDS], axis=0)
    pl.DataFrame({"ID": _test["ID"].cast(pl.Int64), "y": _pred}).write_csv(
        project_dir / "submissions" / "exp04_catboost_seed10.csv"
    )
    print(f"SUBMISSION_WRITTEN seed10 mean={_pred.mean():.3f} std={_pred.std():.3f}")
    return


@app.cell
def _(mo):
    mo.md("""
    ## 그래서 무엇을 바꾸는가

    | k | k개 평균 OOF | sd | 증분 |
    |---|---|---|---|
    | 1 | 0.5652 | 0.0028 | — |
    | 2 | 0.5682 | 0.0018 | +0.0030 |
    | 3 | 0.5689 | 0.0014 | +0.0007 |
    | 5 | 0.5698 | 0.0009 | +0.0004 |
    | 6 | 0.5701 | 0.0007 | +0.0003 |
    | 10 | 0.5702 | — | 0 |

    ### 1. 시드 하나의 산포는 생각보다 크다 — 0.5613 ~ 0.5726

    시드 10개 단독 점수 폭이 **0.011**. 가장 나쁜 시드(5번, 0.5613)는 **X0 기준선과 정확히
    같다.** 운 나쁜 시드 하나로 재면 "catboost 는 기준선과 차이 없다"는 결론이 나온다.

    베이스라인(03)에서 시드 0·1·2 의 sd 가 0.0008 이었던 건 **그 세 개가 우연히 가까웠던 것**이다.
    10개로 재면 단독 sd 0.0028, 3개 평균 sd 0.0014. 지금까지 "노이즈 폭 ±0.001" 로 말한 건
    과소추정이었고, **±0.0015** 가 맞다. 채택 기준 +0.005 는 여전히 그 3배 이상이라 판정은 안 바뀐다.

    ### 2. 시드 평균의 이득은 k=1→2 에서 거의 다 나온다

    +0.0030 (1→2), 그 뒤 k=3 까지 +0.0007, k=6 이후 0. **3시드가 합리적 지점**이고
    10시드는 +0.0013 더 — 비용 3배에 노이즈 폭 수준이다.

    ### 3. ④ 블렌딩 결과와 맞물린다

    ④ 에서 "base+drop 2개 평균 +0.0012" 가 나왔는데, 이건 **시드 3→6 증분(+0.0012)과 같다.**
    변형을 섞은 효과가 아니라 모델을 6개 평균 낸 효과였다. 상관 0.998 이 그 증거다.

    ### 결정

    - 실험 판정 기준은 유지. 다만 LEARNINGS 에 "시드 3개 sd 는 10개로 재야 믿을 수 있다"를 적는다
    - `exp04` (10시드 평균, CV 0.5702) 는 제출 후보 — Private 갭이 +0.021 에 머무는지 마지막 확인
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
