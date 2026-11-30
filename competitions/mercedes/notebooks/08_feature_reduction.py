import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Mercedes | exp 피처 축소")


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
    # 실험 ③ — 피처 축소

    베이스라인: 376개 전부 쓴 xgb·lgbm·rf·ridge 가 X0 레벨평균(0.5613)에 졌다.
    열 375개가 신호보다 노이즈를 더 줬다는 뜻이다. catboost 는 넘었지만(0.5670),
    **걷어내면 더 오르는지** 본다.

    | 조건 | 피처 |
    |---|---|
    | base | 376개 전부 |
    | cat8 | 범주형 8개만 |
    | cat8+top20 | 범주형 8 + y 상관 상위 이진 20 |
    | cat8+top50 | 범주형 8 + 상위 50 |
    | nodup | 상수 12 + 중복 40 제거 → 328 |

    상관 상위 선택은 y 를 쓰므로 **fold 의 학습 부분에서만** 계산한다.
    모델은 catboost native, 03 과 동일. **바꾸는 변수: 피처 집합만.**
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
    C_tr = train.select(CAT).with_columns(pl.all().cast(pl.String)).to_numpy()
    C_te = test.select(CAT).with_columns(pl.all().cast(pl.String)).to_numpy()
    B_tr = train.select(BIN).to_numpy().astype(np.float64)
    B_te = test.select(BIN).to_numpy().astype(np.float64)

    # nodup: train+test 합쳐 상수 / 동일·반전 중복 열 제거 (EDA 5절과 동일 로직)
    _both = np.vstack([B_tr, B_te]).astype(np.int8)
    _seen, _keep = {}, []
    for i in range(len(BIN)):
        col = _both[:, i]
        if col.min() == col.max():
            continue
        k1, k2 = col.tobytes(), (1 - col).astype(np.int8).tobytes()
        if k1 in _seen or k2 in _seen:
            continue
        _seen[k1] = i
        _keep.append(i)
    NODUP_IDX = np.array(_keep)
    {"bin": len(BIN), "nodup": len(NODUP_IDX)}
    return B_te, B_tr, C_te, C_tr, NODUP_IDX, project_dir, y


@app.cell
def _(B_te, B_tr, C_te, C_tr, CatBoostRegressor, KFold, NODUP_IDX, np, time, y):
    SEEDS = [0, 1, 2]
    N_CAT = C_tr.shape[1]

    def r2(yt, yp):
        return 1.0 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()

    def make(seed):
        return CatBoostRegressor(
            iterations=500, learning_rate=0.05, depth=5, cat_features=list(range(N_CAT)),
            random_seed=seed, verbose=0, thread_count=1, allow_writing_files=False,
        )

    def top_k_idx(B, yy, k):
        """학습 부분에서 |corr(y)| 상위 k 이진 열 인덱스"""
        sd = B.std(axis=0)
        corr = np.zeros(B.shape[1])
        ok = sd > 0
        corr[ok] = [abs(np.corrcoef(B[:, j], yy)[0, 1]) for j in np.where(ok)[0]]
        return np.argsort(-corr)[:k]

    def build(C, B, idx):
        X = np.empty((C.shape[0], N_CAT + len(idx)), dtype=object)
        X[:, :N_CAT] = C
        X[:, N_CAT:] = B[:, idx]
        return X

    def run(selector):
        """selector(B_trn, y_trn) -> 사용할 이진 열 인덱스"""
        oofs, tests, rows, n_feats = {}, {}, [], []
        for seed in SEEDS:
            t0 = time.time()
            oof = np.zeros(len(y)); te = np.zeros(len(C_te))
            for f, (trn, val) in enumerate(KFold(5, shuffle=True, random_state=seed).split(y)):
                idx = selector(B_tr[trn], y[trn])
                n_feats.append(N_CAT + len(idx))
                m = make(seed * 100 + f)
                m.fit(build(C_tr[trn], B_tr[trn], idx), y[trn])
                oof[val] = m.predict(build(C_tr[val], B_tr[val], idx))
                te += m.predict(build(C_te, B_te, idx)) / 5
            oofs[seed], tests[seed] = oof, te
            rows.append({"seed": seed, "oof_r2": r2(y, oof), "sec": time.time() - t0})
        return oofs, tests, rows, int(np.mean(n_feats))

    ALL = np.arange(B_tr.shape[1])
    CONDS = {
        "base": lambda B, yy: ALL,
        "cat8": lambda B, yy: np.array([], dtype=int),
        "cat8+top20": lambda B, yy: top_k_idx(B, yy, 20),
        "cat8+top50": lambda B, yy: top_k_idx(B, yy, 50),
        "nodup": lambda B, yy: NODUP_IDX,
    }
    return CONDS, r2, run


@app.cell
def _(CONDS, np, project_dir, run):
    results, all_rows = {}, []
    for name, sel in CONDS.items():
        oofs, tests, rows, nf = run(sel)
        results[name] = (oofs, tests)
        for r in rows:
            all_rows.append({"cond": name, "n_feats": nf, **r})
        for s in oofs:
            tag = name.replace("+", "_")
            np.save(project_dir / "oof" / f"catboost_feat_{tag}_seed{s}_oof.npy", oofs[s])
            np.save(project_dir / "oof" / f"catboost_feat_{tag}_seed{s}_test.npy", tests[s])
        print(f"DONE {name:12s} feats={nf:3d} oof={np.mean([r['oof_r2'] for r in rows]):.4f}")
    return all_rows, results


@app.cell
def _(mo):
    mo.md("""## 결과""")
    return


@app.cell
def _(all_rows, np, pl, project_dir, r2, results, y):
    _rows = []
    for cond in results:
        _oof = np.mean([results[cond][0][s] for s in results[cond][0]], axis=0)
        _r = [r for r in all_rows if r["cond"] == cond]
        _rows.append({
            "cond": cond,
            "n_feats": _r[0]["n_feats"],
            "시드별 평균": float(np.mean([r["oof_r2"] for r in _r])),
            "시드 sd": float(np.std([r["oof_r2"] for r in _r], ddof=1)),
            "시드평균 OOF R²": r2(y, _oof),
            "초/시드": float(np.mean([r["sec"] for r in _r])),
        })
    scores = pl.DataFrame(_rows).with_columns(
        pl.all().exclude("cond", "n_feats").round(4),
        (pl.col("시드별 평균") - 0.5670).round(4).alias("base 대비"),
    )
    scores.write_csv(project_dir / "eval" / "exp_feature_reduction.csv")
    scores
    return


@app.cell
def _(mo):
    mo.md("""
    ## 그래서 무엇을 바꾸는가

    | cond | 피처 수 | OOF R² | base 대비 |
    |---|---|---|---|
    | **base** | 376 | **0.5670** | — |
    | nodup | 336 | 0.5669 | −0.0001 |
    | cat8+top20 | 28 | 0.5599 | −0.0071 |
    | cat8+top50 | 58 | 0.5596 | −0.0074 |
    | cat8 | 8 | 0.5558 | **−0.0112** |

    ### 1. 가설 기각 — catboost 는 이진 368개에서 신호를 꺼내고 있다

    걷어낼수록 떨어진다. 8개만 주면 −0.011 로 **X0 레벨평균(0.5613)보다도 낮다.**
    베이스라인에서 xgb 가 376개를 받고 X0 평균에 진 것과 정반대다.

    같은 열 368개가 xgb 에겐 노이즈였고 catboost 에겐 +0.011 의 신호였다.
    차이는 열이 아니라 **모델이 열을 다루는 방식**이다 — catboost 의 ordered boosting 과
    symmetric tree 가 작은 데이터에서 과적합을 덜 한다는 알려진 성질이 여기서 그대로 나왔다.

    ### 2. 상관 상위 선택이 전체보다 못한 이유

    top20 이 top50 과 같다(0.5599 vs 0.5596). 상관 상위 열은 X0 와 겹치는 열
    (X314, X261 — X0 의 특정 레벨과 동행)이라 새 정보가 적고, 정작 catboost 가 쓰는 건
    **단독 상관은 낮지만 조합으로 의미 있는 열**이다. 단변량 상관으로는 못 고른다.

    ### 3. nodup 은 정확히 같다

    상수·중복 52개를 빼도 0.0001 차이. 트리가 알아서 무시한다는 EDA 예측 그대로다.
    차원축소(PCA 등)를 할 거면 nodup 이 전제지만, 지금은 할 이유가 없다.

    ### 4. 결정

    - **376개 전부 쓴다.** 피처 축소 변수는 닫는다
    - ①②③ 세 실험 모두 베이스라인 설정이 최선이었다. 남은 건 ④ 블렌딩과 하이퍼파라미터
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
