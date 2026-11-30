import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Mercedes | exp 인코딩")


@app.cell
def _():
    import time
    import marimo as mo
    import numpy as np
    import polars as pl
    from sklearn.model_selection import KFold

    return KFold, mo, np, pl, time


@app.cell
def _(mo):
    mo.md("""
    # 실험 ① — 범주형 인코딩

    베이스라인에서 catboost 만 X0 기준선을 넘었다(+0.0057). 나머지는 정수 코드(ordinal)를
    받아서 X0 의 47개 레벨에 없는 순서가 생겼다. catboost 는 범주형을 네이티브로 받았다.

    **바꾸는 변수: 인코딩만.** 모델·하이퍼파라미터·CV 체계는 베이스라인과 동일.

    | 인코딩 | 처리 |
    |---|---|
    | ordinal | Enum 정수 코드 (베이스라인) |
    | onehot | 레벨마다 0/1 열. 레벨 목록은 train∪test |
    | target | 레벨별 y 평균. **fold 안에서** inner 5-fold 로 만들어 누수 차단. smoothing m=10 |

    target encoding 은 y 를 쓰므로 fold 바깥에서 만들면 val 에 정답이 샌다.
    """)
    return


@app.cell
def _(mo, np, pl):
    project_dir = mo.notebook_dir().parent
    train = pl.read_parquet(project_dir / "data" / "train.parquet")
    test = pl.read_parquet(project_dir / "data" / "test.parquet")
    CAT = [c for c in test.columns if test[c].dtype == pl.Enum]
    BIN = [c for c in test.columns if c != "ID" and c not in CAT]

    y = train["y"].to_numpy().astype(np.float64)
    C_tr = train.select(CAT).with_columns(pl.all().to_physical()).to_numpy().astype(np.int64)
    C_te = test.select(CAT).with_columns(pl.all().to_physical()).to_numpy().astype(np.int64)
    B_tr = train.select(BIN).to_numpy().astype(np.float64)
    B_te = test.select(BIN).to_numpy().astype(np.float64)
    n_levels = [len(train[c].dtype.categories) for c in CAT]
    {"cat": len(CAT), "levels": dict(zip(CAT, n_levels)), "onehot 열 수": sum(n_levels)}
    return B_te, B_tr, C_te, C_tr, n_levels, project_dir, y


@app.cell
def _(KFold, np, n_levels):
    def enc_ordinal(C_fit, y_fit, C_apply_list):
        return [c.astype(np.float64) for c in C_apply_list]

    def enc_onehot(C_fit, y_fit, C_apply_list):
        out = []
        for C in C_apply_list:
            cols = [np.eye(n)[C[:, j]] for j, n in enumerate(n_levels)]
            out.append(np.hstack(cols))
        return out

    def _te_table(C, y, m):
        """레벨별 smoothed 평균 표. (n_cat, max_levels)"""
        prior = y.mean()
        tbl = np.full((C.shape[1], max(n_levels)), prior)
        for j in range(C.shape[1]):
            for lv in np.unique(C[:, j]):
                mask = C[:, j] == lv
                tbl[j, lv] = (y[mask].sum() + m * prior) / (mask.sum() + m)
        return tbl

    def _te_apply(C, tbl):
        return np.column_stack([tbl[j, C[:, j]] for j in range(C.shape[1])])

    def enc_target(C_fit, y_fit, C_apply_list, m=10, inner=5, seed=0):
        """C_apply_list[0] 은 학습 부분 자신 → inner OOF 로. 나머지는 전체 fit 표로."""
        out = []
        # 학습 부분: inner fold OOF
        te_fit = np.zeros((len(C_fit), C_fit.shape[1]))
        for a, b in KFold(inner, shuffle=True, random_state=seed).split(C_fit):
            te_fit[b] = _te_apply(C_fit[b], _te_table(C_fit[a], y_fit[a], m))
        out.append(te_fit)
        full = _te_table(C_fit, y_fit, m)
        for C in C_apply_list[1:]:
            out.append(_te_apply(C, full))
        return out

    ENCODERS = {"ordinal": enc_ordinal, "onehot": enc_onehot, "target": enc_target}
    return (ENCODERS,)


@app.cell
def _():
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostRegressor

    # 베이스라인 03 과 동일한 하이퍼파라미터. catboost 는 cat_features 없이 (숫자 취급)
    def m_lgbm(seed):
        return lgb.LGBMRegressor(
            n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=30,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
            random_state=seed, n_jobs=1, verbose=-1,
        )

    def m_xgb(seed):
        return xgb.XGBRegressor(
            n_estimators=500, learning_rate=0.03, max_depth=4, min_child_weight=10,
            subsample=0.8, colsample_bytree=0.6, random_state=seed, n_jobs=1, verbosity=0,
        )

    def m_cat_numeric(seed):
        return CatBoostRegressor(
            iterations=500, learning_rate=0.05, depth=5,
            random_seed=seed, verbose=0, thread_count=1, allow_writing_files=False,
        )

    MODELS = {"lgbm": m_lgbm, "xgb": m_xgb, "catboost": m_cat_numeric}
    return (MODELS,)


@app.cell
def _(B_te, B_tr, C_te, C_tr, KFold, np, time, y):
    SEEDS = [0, 1, 2]

    def r2(yt, yp):
        return 1.0 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()

    def run(encoder, make_model):
        oofs, tests, rows = {}, {}, []
        for seed in SEEDS:
            t0 = time.time()
            oof = np.zeros(len(y)); te_pred = np.zeros(len(C_te))
            for f, (trn, val) in enumerate(KFold(5, shuffle=True, random_state=seed).split(y)):
                E_trn, E_val, E_te = encoder(C_tr[trn], y[trn], [C_tr[trn], C_tr[val], C_te])
                X_trn = np.hstack([E_trn, B_tr[trn]])
                X_val = np.hstack([E_val, B_tr[val]])
                X_te = np.hstack([E_te, B_te])
                m = make_model(seed * 100 + f)
                m.fit(X_trn, y[trn])
                oof[val] = m.predict(X_val)
                te_pred += m.predict(X_te) / 5
            oofs[seed], tests[seed] = oof, te_pred
            rows.append({"seed": seed, "oof_r2": r2(y, oof), "sec": time.time() - t0})
        return oofs, tests, rows

    return r2, run


@app.cell
def _(ENCODERS, MODELS, np, project_dir, run):
    GRID = [
        ("onehot", "lgbm"), ("onehot", "xgb"), ("onehot", "catboost"),
        ("target", "lgbm"), ("target", "xgb"), ("target", "catboost"),
        ("ordinal", "catboost"),  # native 끈 catboost. lgbm/xgb ordinal 은 03 에 있음
    ]
    all_rows = []
    for enc, mdl in GRID:
        oofs, tests, rows = run(ENCODERS[enc], MODELS[mdl])
        for r in rows:
            all_rows.append({"encoding": enc, "model": mdl, **r})
        for s in oofs:
            np.save(project_dir / "oof" / f"{mdl}_{enc}_seed{s}_oof.npy", oofs[s])
            np.save(project_dir / "oof" / f"{mdl}_{enc}_seed{s}_test.npy", tests[s])
        print(f"DONE {enc:8s} {mdl:9s} oof={np.mean([r['oof_r2'] for r in rows]):.4f}")
    f"{len(GRID)}개 조합 완료"
    return (all_rows,)


@app.cell
def _(mo):
    mo.md("""## 결과 — 베이스라인(03) 과 같은 표에서""")
    return


@app.cell
def _(all_rows, pl, project_dir):
    new = pl.DataFrame(all_rows).group_by("encoding", "model").agg(
        pl.col("oof_r2").mean().alias("oof_r2"), pl.col("oof_r2").std().alias("seed_sd")
    )
    base = pl.read_csv(project_dir / "eval" / "baseline_scores.csv").select(
        pl.col("model"), pl.col("OOF R² 평균").alias("oof_r2"), pl.col("시드 표준편차").alias("seed_sd")
    ).filter(pl.col("model").is_in(["lgbm", "xgb", "catboost"])).with_columns(
        pl.when(pl.col("model") == "catboost").then(pl.lit("native")).otherwise(pl.lit("ordinal")).alias("encoding")
    ).select("encoding", "model", "oof_r2", "seed_sd")
    scores = pl.concat([base, new]).sort("oof_r2", descending=True).with_columns(
        pl.col("oof_r2").round(4), pl.col("seed_sd").round(4),
        (pl.col("oof_r2") - 0.5613).round(4).alias("vs_X0기준선"),
    )
    scores.write_csv(project_dir / "eval" / "exp_encoding.csv")
    scores
    return (scores,)


@app.cell
def _(pl, scores):
    pivot = scores.pivot(on="encoding", index="model", values="oof_r2").select(
        "model", *[c for c in ["ordinal", "onehot", "target", "native"] if c in scores["encoding"].unique().to_list()]
    )
    pivot
    return


@app.cell
def _(mo):
    mo.md("""
    ## 그래서 무엇을 바꾸는가

    | model | ordinal | onehot | target | native |
    |---|---|---|---|---|
    | catboost | 0.5583 | 0.5592 | 0.5627 | **0.5670** |
    | xgb | 0.5531 | 0.5555 | 0.5535 | — |
    | lgbm | 0.5472 | 0.5482 | 0.5481 | — |

    ### 1. 가설 기각 — xgb·lgbm 이 진 건 인코딩 탓이 아니다

    세 인코딩 전부 **0.002 안**이다. 시드 표준편차와 같은 크기. 정수 코드의 "가짜 순서"는
    트리가 알아서 쪼개서 극복한다 — 레벨이 47개여도 분기 몇 번이면 된다.

    ### 2. catboost 우위의 정체 — 알고리즘 절반, native 절반

    ```
    catboost ordinal 0.5583  vs  xgb ordinal 0.5531   → 같은 입력, 알고리즘 차이  +0.005
    catboost native  0.5670  vs  catboost ordinal 0.5583 → 같은 알고리즘, native 효과  +0.009
    ```

    native 가 하는 일은 **ordered target statistics** — 각 행을 "그 행보다 앞에 온 행들만의"
    레벨 평균으로 인코딩한다. 내가 만든 target encoding(inner 5-fold, m=10)은 그 효과의
    절반(+0.0044)을 재현했다. 나머지 절반은 catboost 가 부스팅 **매 라운드** 다른 순열로
    통계를 다시 내는 데서 온다. 손으로 재현할 수 있는 것이 아니다.

    ### 3. 결정

    - **catboost native 로 간다.** 인코딩 실험은 여기서 닫는다
    - xgb·lgbm 은 인코딩을 바꿔도 X0 기준선(0.5613)을 못 넘는다 → **블렌딩 후보에서 제외**
    - 7단계 ④ 블렌딩은 "catboost 시드/설정 변형끼리 단순 평균"으로 범위를 좁힌다
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
