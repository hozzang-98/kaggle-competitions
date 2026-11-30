import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Mercedes | Baseline")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import polars as pl
    import time
    from sklearn.model_selection import KFold

    return KFold, mo, np, pl, time


@app.cell
def _(mo):
    mo.md("""
    # Mercedes 베이스라인

    EDA 결론을 그대로 설계에 옮긴다.

    | EDA 발견 | 설계 결정 |
    |---|---|
    | fold별 R² 가 0.46~0.61 로 요동 | **fold 평균이 아니라 OOF 전체로 평가** (분모 고정) |
    | 시드 바꾸면 OOF 가 ±0.002 | **시드 3개 반복.** 이 폭보다 작은 차이는 개선이 아니다 |
    | X0 레벨평균만으로 OOF 0.561 | **이걸 기준선으로.** 못 이기는 모델은 폐기 |
    | 평균 찍기 = R² 0 | 파이프라인 버그 탐지선 |
    | 이진 368개 중 상수 12 / 중복 40 | 트리는 무시하므로 **베이스라인에선 제거하지 않는다** (변수 고정) |

    전처리는 최소로 한다. 인코딩 방식·이상치 처리·차원축소는 전부 7단계 실험 변수다.
    """)
    return


@app.cell
def _(mo, np, pl):
    data_dir = mo.notebook_dir().parent / "data"
    oof_dir = mo.notebook_dir().parent / "oof"
    eval_dir = mo.notebook_dir().parent / "eval"
    oof_dir.mkdir(exist_ok=True)
    eval_dir.mkdir(exist_ok=True)

    train = pl.read_parquet(data_dir / "train.parquet")
    test = pl.read_parquet(data_dir / "test.parquet")

    CAT = [c for c in test.columns if test[c].dtype == pl.Enum]
    BIN = [c for c in test.columns if c != "ID" and c not in CAT]

    y = train["y"].to_numpy().astype(np.float64)
    # 범주형은 Enum 의 물리 코드(정수)로. 레벨 목록이 train∪test 라 코드가 양쪽에서 일치한다.
    Xc_tr = train.select(CAT).with_columns(pl.all().to_physical()).to_numpy().astype(np.float64)
    Xc_te = test.select(CAT).with_columns(pl.all().to_physical()).to_numpy().astype(np.float64)
    Xb_tr = train.select(BIN).to_numpy().astype(np.float64)
    Xb_te = test.select(BIN).to_numpy().astype(np.float64)

    X_tr = np.hstack([Xc_tr, Xb_tr])
    X_te = np.hstack([Xc_te, Xb_te])
    FEAT_NAMES = CAT + BIN
    CAT_IDX = list(range(len(CAT)))

    {"X_tr": X_tr.shape, "X_te": X_te.shape, "cat_idx": CAT_IDX}
    return (
        BIN,
        CAT,
        CAT_IDX,
        FEAT_NAMES,
        X_te,
        X_tr,
        eval_dir,
        oof_dir,
        test,
        train,
        y,
    )


@app.cell
def _(mo):
    mo.md("""
    ## 평가 함수

    `run_cv` 는 시드마다 5-fold 를 돌려 **OOF 전체 R²** 와 **test 예측(fold 평균)** 을 만든다.
    fold별 점수도 같이 남기되, **비교에는 쓰지 않는다** — 분모가 fold마다 다르기 때문이다.
    """)
    return


@app.cell
def _(KFold, np, time):
    SEEDS = [0, 1, 2]
    N_FOLDS = 5

    def r2(y_true, y_pred):
        y_true = np.asarray(y_true, dtype=np.float64)
        y_pred = np.asarray(y_pred, dtype=np.float64)
        return 1.0 - ((y_true - y_pred) ** 2).sum() / ((y_true - y_true.mean()) ** 2).sum()

    def run_cv(make_model, X, y, X_test, seeds=SEEDS, n_folds=N_FOLDS):
        """시드별로 OOF·test예측을 만든다. 반환: (oof[seed], test[seed], 기록)"""
        oofs, tests, rows = {}, {}, []
        for seed in seeds:
            t0 = time.time()
            oof = np.zeros(len(y))
            te_pred = np.zeros(len(X_test))
            fold_scores = []
            kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
            for f, (trn, val) in enumerate(kf.split(X)):
                model = make_model(seed * 100 + f)
                model.fit(X[trn], y[trn])
                oof[val] = model.predict(X[val])
                te_pred += model.predict(X_test) / n_folds
                fold_scores.append(r2(y[val], oof[val]))
            oofs[seed], tests[seed] = oof, te_pred
            rows.append({
                "seed": seed,
                "oof_r2": r2(y, oof),
                "fold_min": min(fold_scores),
                "fold_max": max(fold_scores),
                "sec": time.time() - t0,
            })
        return oofs, tests, rows

    return SEEDS, r2, run_cv


@app.cell
def _(mo):
    mo.md("""
    ## 기준선 2개

    모델이 아니다. 넘어야 할 선이다.
    """)
    return


@app.cell
def _(KFold, SEEDS, np, pl, r2, test, train, y):
    import collections

    x0_tr = train["X0"].to_physical().to_numpy()
    x0_te = test["X0"].to_physical().to_numpy()

    ref_oof, ref_test, ref_rows = {}, {}, []
    for _seed in SEEDS:
        _oof = np.zeros(len(y))
        _te = np.zeros(len(x0_te))
        _kf = KFold(n_splits=5, shuffle=True, random_state=_seed)
        for _trn, _val in _kf.split(x0_tr):
            _d = collections.defaultdict(list)
            for _k, _v in zip(x0_tr[_trn], y[_trn]):
                _d[_k].append(_v)
            _m = {_k: float(np.mean(_v)) for _k, _v in _d.items()}
            _fallback = float(y[_trn].mean())
            _oof[_val] = [_m.get(_k, _fallback) for _k in x0_tr[_val]]
            _te += np.array([_m.get(_k, _fallback) for _k in x0_te]) / 5
        ref_oof[_seed], ref_test[_seed] = _oof, _te
        ref_rows.append({"seed": _seed, "oof_r2": r2(y, _oof)})

    baseline_tbl = pl.DataFrame({
        "기준선": ["평균 찍기", "X0 레벨평균"],
        "OOF R²": [0.0, float(np.mean([r["oof_r2"] for r in ref_rows]))],
        "의미": ["이보다 낮으면 파이프라인 버그", "이보다 낮으면 모델이 쓸모없다"],
    }).with_columns(pl.col("OOF R²").round(4))
    baseline_tbl
    return ref_oof, ref_rows, ref_test


@app.cell
def _(mo):
    mo.md("""
    ## 모델 정의

    하이퍼파라미터는 거의 기본값이다. **지금은 튜닝이 아니라 서열 확인**이 목적이다.
    """)
    return


@app.cell
def _(CAT_IDX, np):
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.compose import ColumnTransformer

    def m_ridge(seed):
        # 범주형은 one-hot, 이진은 그대로. 선형 모델에 정수 코드를 그냥 주면 안 된다.
        pre = ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_IDX)],
            remainder="passthrough",
        )
        return make_pipeline(pre, Ridge(alpha=10.0, random_state=seed))

    def m_rf(seed):
        return RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, n_jobs=1, random_state=seed
        )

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

    def m_cat(seed):
        return CatBoostRegressor(
            iterations=500, learning_rate=0.05, depth=5,
            cat_features=CAT_IDX, random_seed=seed, verbose=0, thread_count=1,
            allow_writing_files=False,
        )

    MODELS = {
        "ridge": m_ridge,
        "rf": m_rf,
        "lgbm": m_lgbm,
        "xgb": m_xgb,
        "catboost": m_cat,
    }
    np.seterr(all="ignore")
    MODELS
    return (MODELS,)


@app.cell
def _(mo):
    mo.md("""
    ## 학습

    catboost 는 범주형을 **정수 코드가 아니라 문자열**로 받아야 해서 입력을 따로 만든다.
    """)
    return


@app.cell
def _(CAT_IDX, MODELS, X_te, X_tr, np, oof_dir, run_cv, y):
    results = {}
    all_rows = []
    for _name, _maker in MODELS.items():
        if _name == "catboost":
            _Xtr = X_tr.astype(object).copy()
            _Xte = X_te.astype(object).copy()
            for _i in CAT_IDX:
                _Xtr[:, _i] = X_tr[:, _i].astype(int).astype(str)
                _Xte[:, _i] = X_te[:, _i].astype(int).astype(str)
        else:
            _Xtr, _Xte = X_tr, X_te
        _oofs, _tests, _rows = run_cv(_maker, _Xtr, y, _Xte)
        results[_name] = (_oofs, _tests)
        for _r in _rows:
            _r["model"] = _name
            all_rows.append(_r)
        for _seed in _oofs:
            np.save(oof_dir / f"{_name}_seed{_seed}_oof.npy", _oofs[_seed])
            np.save(oof_dir / f"{_name}_seed{_seed}_test.npy", _tests[_seed])
    f"학습 완료: {len(results)}개 모델 × 3시드 = {len(all_rows)}회"
    return all_rows, results


@app.cell
def _(mo):
    mo.md("""## 결과""")
    return


@app.cell
def _(all_rows, np, pl, ref_rows):
    _ref = float(np.mean([r["oof_r2"] for r in ref_rows]))
    scores = (
        pl.DataFrame(all_rows)
        .group_by("model")
        .agg(
            pl.col("oof_r2").mean().alias("OOF R² 평균"),
            pl.col("oof_r2").std().alias("시드 표준편차"),
            pl.col("oof_r2").min().alias("최소"),
            pl.col("oof_r2").max().alias("최대"),
            pl.col("fold_min").min().alias("fold 최저"),
            pl.col("fold_max").max().alias("fold 최고"),
            pl.col("sec").mean().alias("초/시드"),
        )
        .sort("OOF R² 평균", descending=True)
        .with_columns((pl.col("OOF R² 평균") - _ref).alias("X0기준선 대비"))
        .with_columns(pl.all().exclude("model").round(4))
    )
    scores
    return (scores,)


@app.cell
def _(eval_dir, pl, ref_rows, scores):
    _ref_row = pl.DataFrame({
        "model": ["X0_levelmean"],
        "OOF R² 평균": [sum(r["oof_r2"] for r in ref_rows) / len(ref_rows)],
    })
    scores.write_csv(eval_dir / "baseline_scores.csv")
    pl.concat([scores.select("model", "OOF R² 평균"), _ref_row]).sort("OOF R² 평균", descending=True)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 시드 산포 vs 모델 간 차이

    **이 비교가 이번 대회의 핵심이다.** 모델 간 차이가 시드 산포보다 작으면,
    그 순위는 측정 노이즈다.
    """)
    return


@app.cell
def _(mo, scores):
    _max_sd = float(scores["시드 표준편차"].max())
    _top = scores.row(0, named=True)
    _second = scores.row(1, named=True)
    _gap = _top["OOF R² 평균"] - _second["OOF R² 평균"]
    mo.md(f"""
    - 시드 표준편차 최대: **{_max_sd:.4f}**
    - 1위({_top["model"]}) − 2위({_second["model"]}) 차이: **{_gap:.4f}**
    - 판정: **{"유의미하다" if _gap > 2 * _max_sd else "노이즈와 구분 불가 — 1·2위를 가를 수 없다"}**

    fold 최저~최고 폭도 같이 볼 것. OOF 전체로 재면 안정적인데
    fold 하나로 재면 요동친다는 게 숫자로 보인다.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## OOF 상관 — 스태킹 여지가 있는가

    모델끼리 예측이 너무 닮았으면 앙상블해도 안 는다.
    """)
    return


@app.cell
def _(np, pl, ref_oof, results, y):
    _names = list(results.keys()) + ["X0_levelmean"]
    _mat = np.column_stack(
        [np.mean([results[n][0][s] for s in results[n][0]], axis=0) for n in results]
        + [np.mean([ref_oof[s] for s in ref_oof], axis=0)]
    )
    _corr = np.corrcoef(_mat.T)
    corr_tbl = pl.DataFrame(
        {"model": _names, **{n: _corr[:, i].round(4) for i, n in enumerate(_names)}}
    )
    resid_tbl = pl.DataFrame({
        "model": _names,
        "잔차와_y_상관": [float(np.corrcoef(y - _mat[:, i], y)[0, 1]) for i in range(len(_names))],
    }).with_columns(pl.col("잔차와_y_상관").round(4))
    corr_tbl
    return (resid_tbl,)


@app.cell
def _(resid_tbl):
    resid_tbl
    return


@app.cell
def _(mo):
    mo.md("""
    ## 그래서 무엇을 바꾸는가

    ### 1. 5개 중 4개가 기준선에 졌다

    | 모델 | OOF R² | X0 기준선(0.5613) 대비 |
    |---|---|---|
    | **catboost** | **0.5670** | **+0.0057** |
    | xgb | 0.5531 | −0.0082 |
    | ridge | 0.5495 | −0.0118 |
    | lgbm | 0.5472 | −0.0141 |
    | rf | 0.5464 | −0.0149 |

    **376개 피처를 전부 쓴 부스팅이, X0 한 열의 평균값에 졌다.**
    피처를 더 준 것이 오히려 해가 됐다는 뜻이다 — 나머지 375개는
    신호보다 노이즈를 더 많이 들고 있다.

    catboost 만 이긴 이유는 **범주형을 네이티브로 처리**하기 때문으로 보인다.
    다른 모델엔 정수 코드로 줘서 X0 의 47개 레벨이 순서가 있는 것처럼 취급됐다.
    → **인코딩 방식이 모델 선택보다 중요하다.** 7단계 1순위 실험 변수.

    ### 2. 모델 간 차이가 시드 산포보다는 크다

    - 시드 표준편차: 0.0004 ~ 0.0021
    - catboost − xgb = 0.0139 → **유의미**
    - catboost − X0기준선 = 0.0057, catboost 시드 sd 0.0008 → **유의미**

    단 fold 하나로 재면 0.43~0.64 로 요동친다. **OOF 전체로 재는 결정이 옳았다.**

    ### 3. 스태킹 여지가 거의 없다 — Otto 와 정반대

    OOF 상관이 **0.969 ~ 0.995**. 전부 같은 말을 하고 있다.

    | 블렌딩 | OOF R² |
    |---|---|
    | catboost 단독 (시드평균) | 0.5698 |
    | catboost + X0기준선 | **0.5699** |
    | 6개 전체 평균 | 0.5663 |

    **최적 조합이 단독 대비 +0.0001 이다.** Otto 에서 스태킹이 −0.037 을 벌었던 것과
    정반대다. 거기선 1층이 서로 다른 말을 했고, 여기선 전부 X0 만 보고 있다.

    > **앙상블 구조에 시간을 쓰지 않는다.** 이 대회에서 벌 수 있는 곳이 아니다.

    ### 4. 이상치 한 행이 모든 모델에게서 4.4%를 떼간다

    y=265.32 행에 대한 예측: 전 모델이 **92~94** 를 찍는다. 아무도 못 맞힌다.

    | 모델 | 예측 | 이 한 행이 먹는 R² |
    |---|---|---|
    | catboost | 93.03 | **4.39%p** |
    | rf | 92.50 | 4.41%p |

    즉 **그 행만 없으면 전원 R² 가 0.044 올라간다.** 그리고 아무도 못 맞히므로
    실력 차이가 아니다. 이 행을 학습에서 뺄지는 7단계 실험 변수로 둔다.

    ### 다음 단계 결정

    - 1층 모델: **catboost 로 간다.** 시드 3개 평균이 0.5698
    - 앙상블·스태킹: **하지 않는다** (상관 0.98+)
    - 7단계 실험 순서: ① 범주형 인코딩(one-hot / target) ② 이상치 처리
      ③ 피처 선택(X0+소수만) ④ ID 피처
    - 5단계에서 **catboost 와 X0기준선 두 개를 제출**해 CV−LB 갭을 잰다.
      기준선 자체를 제출하는 게 핵심이다 — 갭이 모델 탓인지 대회 탓인지 가른다
    """)
    return


@app.cell
def _(np, oof_dir, ref_oof, ref_test):
    for _s in ref_oof:
        np.save(oof_dir / f"X0_levelmean_seed{_s}_oof.npy", ref_oof[_s])
        np.save(oof_dir / f"X0_levelmean_seed{_s}_test.npy", ref_test[_s])
    sorted(p.name for p in oof_dir.glob("*.npy"))
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
