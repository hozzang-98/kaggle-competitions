import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Mercedes | exp 이상치")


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
    # 실험 ② — 이상치 y=265.32

    EDA: 이 한 행이 SST 의 4.0%. 베이스라인: 전 모델이 92~94 로 예측, 아무도 못 맞힌다.

    **질문은 "이 행을 맞힐 수 있나"가 아니다.** 못 맞힌다. 질문은
    **"이 행이 학습을 왜곡해서 나머지 4,208행 예측을 나쁘게 만드나"**다.

    | 조건 | 학습 | 평가 |
    |---|---|---|
    | base | 4,209행 | 4,209행 OOF |
    | drop | 그 행 제외 4,208행 | 4,209행 OOF — 제외된 행도 fold 모델이 예측 |
    | clip170 | 265.32 → 170 (2등값 근처) | 4,209행 OOF |

    평가 집합은 바꾸지 않는다. 캐글 test 는 우리가 못 건드리니까.
    모델은 catboost native, 03 과 동일 하이퍼파라미터. **바꾸는 변수: 학습 타깃만.**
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

    def to_cb(df):
        X = np.empty((df.height, len(CAT) + len(BIN)), dtype=object)
        X[:, :len(CAT)] = df.select(CAT).with_columns(pl.all().cast(pl.String)).to_numpy()
        X[:, len(CAT):] = df.select(BIN).to_numpy().astype(np.float64)
        return X

    X_tr, X_te = to_cb(train), to_cb(test)
    OUT = int(np.argmax(y))
    {"outlier_idx": OUT, "y": float(y[OUT]), "2nd": float(np.sort(y)[-2])}
    return CAT_IDX, OUT, X_te, X_tr, project_dir, y


@app.cell
def _(CAT_IDX, CatBoostRegressor, KFold, OUT, X_te, X_tr, np, time, y):
    SEEDS = [0, 1, 2]

    def r2(yt, yp):
        return 1.0 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()

    def make(seed):
        return CatBoostRegressor(
            iterations=500, learning_rate=0.05, depth=5, cat_features=CAT_IDX,
            random_seed=seed, verbose=0, thread_count=1, allow_writing_files=False,
        )

    def run(y_fit, drop_idx=None):
        """y_fit: 학습 타깃(변형본). drop_idx: 학습에서 뺄 행. 평가는 항상 원본 y 4,209행."""
        oofs, tests, rows = {}, {}, []
        for seed in SEEDS:
            t0 = time.time()
            oof = np.zeros(len(y)); te = np.zeros(len(X_te))
            for f, (trn, val) in enumerate(KFold(5, shuffle=True, random_state=seed).split(y)):
                trn_use = trn if drop_idx is None else trn[trn != drop_idx]
                m = make(seed * 100 + f)
                m.fit(X_tr[trn_use], y_fit[trn_use])
                oof[val] = m.predict(X_tr[val])
                te += m.predict(X_te) / 5
            oofs[seed], tests[seed] = oof, te
            rows.append({"seed": seed, "oof_r2": r2(y, oof), "sec": time.time() - t0})
        return oofs, tests, rows

    y_clip = y.copy(); y_clip[OUT] = 170.0
    CONDS = {
        "base": (y, None),
        "drop": (y, OUT),
        "clip170": (y_clip, None),
    }
    return CONDS, r2, run


@app.cell
def _(CONDS, np, project_dir, run):
    results, all_rows = {}, []
    for name, (y_fit, drop) in CONDS.items():
        oofs, tests, rows = run(y_fit, drop)
        results[name] = (oofs, tests)
        for r in rows:
            all_rows.append({"cond": name, **r})
        for s in oofs:
            np.save(project_dir / "oof" / f"catboost_{name}_seed{s}_oof.npy", oofs[s])
            np.save(project_dir / "oof" / f"catboost_{name}_seed{s}_test.npy", tests[s])
        print(f"DONE {name:8s} oof={np.mean([r['oof_r2'] for r in rows]):.4f}")
    return all_rows, results


@app.cell
def _(mo):
    mo.md("""## 결과""")
    return


@app.cell
def _(OUT, all_rows, np, pl, project_dir, r2, results, y):
    _mask = np.ones(len(y), bool); _mask[OUT] = False
    _rows = []
    for cond in results:
        _oof = np.mean([results[cond][0][s] for s in results[cond][0]], axis=0)
        _rows.append({
            "cond": cond,
            "OOF R² (4209행, 시드평균)": r2(y, _oof),
            "시드별 평균": float(np.mean([r["oof_r2"] for r in all_rows if r["cond"] == cond])),
            "시드 sd": float(np.std([r["oof_r2"] for r in all_rows if r["cond"] == cond], ddof=1)),
            "이상치 제외 4208행 R²": r2(y[_mask], _oof[_mask]),
            "이상치 행 예측": float(_oof[OUT]),
        })
    scores = pl.DataFrame(_rows).with_columns(pl.all().exclude("cond").round(4))
    scores.write_csv(project_dir / "eval" / "exp_outlier.csv")
    scores
    return


@app.cell
def _(mo):
    mo.md("""
    ## 그래서 무엇을 바꾸는가

    | cond | 시드별 평균 | base 대비 | 시드별 차이 |
    |---|---|---|---|
    | base | 0.5670 | — | — |
    | **drop** | 0.5692 | **+0.0022** | +0.0036 / +0.0013 / +0.0015 (3/3 양수) |
    | clip170 | 0.5675 | +0.0005 | +0.0022 / −0.0003 / −0.0007 |

    ### 1. 판정 — 채택 기준(+0.005) 미달. 채택하지 않는다

    drop 이 3시드 전부 양수라 방향은 일관되지만, 크기가 0.0022 로 기준의 절반이다.
    실험 전에 못박은 임계값을 결과 보고 낮추면 기준을 둔 의미가 없다.

    ### 2. 왜 효과가 작은가

    이상치 행이 학습에 들어가는 fold 는 5개 중 4개이고, 그 4개 fold 에서 모델이 받는
    왜곡은 "y=265 인 샘플 1개 / 3,367개" 다. catboost 의 손실은 RMSE 라 이 한 행이
    그래디언트를 크게 당기지만, 트리 깊이 5·500 라운드에서 한 행이 바꿀 수 있는
    리프 값은 제한적이다. 4,208행 R² 가 0.5976 → 0.5992 로 +0.0016 — 이게 전부다.

    clip 이 drop 보다 못한 건, 170 도 여전히 평균에서 5.5σ 떨어진 값이라 왜곡이 남기 때문이다.

    ### 3. 결정

    - **학습 데이터는 4,209행 그대로 둔다** (변수 고정)
    - 단, drop 이 "비용 0 + 방향 일관" 이라 마지막 제출 직전에 **단독이 아닌 시드 평균 재료로**
      넣을지 ④ 에서 다시 본다 — 그때도 +0.005 기준은 유지
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
