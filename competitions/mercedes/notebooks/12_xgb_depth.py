import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Mercedes | exp xgb 깊이")


@app.cell
def _():
    import time
    import marimo as mo
    import numpy as np
    import polars as pl
    from sklearn.model_selection import KFold
    from xgboost import XGBRegressor

    return KFold, XGBRegressor, mo, np, pl, time


@app.cell
def _(mo):
    mo.md("""
    # 실험 ⑤ — xgb 트리 깊이

    ## 이 실험을 하게 된 경위

    03 베이스라인에서 xgb 는 0.5533(시드별 평균)으로 **X0 기준선(0.5613)에 졌다.**
    06 인코딩 실험에서 ordinal/onehot/target 셋 다 0.002 안에 있어서
    **"xgb 는 인코딩을 바꿔도 안 된다"**고 닫았다.

    그런데 그때 쓴 설정은 `max_depth=4` 였다. **깊이 축을 catboost 에만 적용하고
    xgb 에는 안 해봤다.** 09 블렌딩에서 catboost depth 4/6 을 돌려 효과가 없자
    (+0.0008 / −0.0011) 그 결과를 xgb 에도 암묵적으로 가정한 것이다.

    여기서 그 가정을 검증한다. **바꾸는 변수: xgb 하이퍼파라미터만.**
    CV 체계(OOF 전체 × 시드)·피처·전처리는 03 과 동일하다.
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
    # 03 과 동일: 범주형은 Enum 물리 코드(= LabelEncoder 와 같은 정수 인코딩)
    X_tr = np.hstack([
        train.select(CAT).with_columns(pl.all().to_physical()).to_numpy().astype(np.float64),
        train.select(BIN).to_numpy().astype(np.float64),
    ])
    X_te = np.hstack([
        test.select(CAT).with_columns(pl.all().to_physical()).to_numpy().astype(np.float64),
        test.select(BIN).to_numpy().astype(np.float64),
    ])
    {"X_tr": X_tr.shape, "X_te": X_te.shape}
    return X_te, X_tr, project_dir, test, y


@app.cell
def _(KFold, X_tr, XGBRegressor, np, time, y):
    SEEDS = [0, 1, 2]

    def r2(yt, yp):
        return 1.0 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()

    def evaluate(params, seeds=SEEDS):
        """시드별 OOF R² 의 평균·표준편차. 03 과 같은 KFold(5, shuffle)."""
        per = []
        for seed in seeds:
            oof = np.zeros(len(y))
            for trn, val in KFold(5, shuffle=True, random_state=seed).split(y):
                m = XGBRegressor(random_state=24, n_jobs=1, verbosity=0, **params)
                m.fit(X_tr[trn], y[trn])
                oof[val] = m.predict(X_tr[val])
            per.append(r2(y, oof))
        return float(np.mean(per)), float(np.std(per, ddof=1))

    OURS = dict(n_estimators=500, learning_rate=0.03, max_depth=4,
                min_child_weight=10, subsample=0.8, colsample_bytree=0.6)
    return OURS, evaluate, r2


@app.cell
def _(mo):
    mo.md("""
    ## 1. 완전 기본값은 어디에 있나

    03 에서 쓴 설정이 "기본값"이라고 오해하기 쉬운데, 이미 규제가 들어가 있었다.
    기준점으로 **아무 인자도 주지 않은 xgb** 를 먼저 잰다.
    """)
    return


@app.cell
def _(OURS, evaluate, pl):
    _rows = []
    for _name, _p in [("xgb 완전 기본값 (depth=6)", {}), ("03 에서 쓴 설정 (depth=4)", OURS)]:
        _m, _sd = evaluate(_p)
        _rows.append({"설정": _name, "OOF R²": round(_m, 4), "시드 sd": round(_sd, 4)})
    baseline_tbl = pl.DataFrame(_rows)
    baseline_tbl
    return


@app.cell
def _(mo):
    mo.md("""
    기본값은 **0.4496**, 03 설정은 0.5533. 규제가 이미 +0.10 을 벌고 있었다.
    문제는 "규제를 했느냐"가 아니라 **"충분히 했느냐"** 였다.

    ## 2. 깊이 스윕

    다른 인자를 고정하고 `max_depth` 만 바꾼다.
    """)
    return


@app.cell
def _(evaluate, pl):
    FIX = dict(learning_rate=0.01, n_estimators=800, colsample_bytree=0.5)
    _rows = []
    for _d in [1, 2, 3, 4, 5, 6, 8]:
        _m, _sd = evaluate({**FIX, "max_depth": _d})
        _rows.append({"max_depth": _d, "OOF R²": round(_m, 4), "시드 sd": round(_sd, 4)})
    depth_tbl = pl.DataFrame(_rows).with_columns(
        (pl.col("OOF R²") - 0.5613).round(4).alias("X0 기준선 대비")
    )
    depth_tbl
    return (FIX,)


@app.cell
def _(mo):
    mo.md("""
    **depth 2 에서 최고(0.5697), 그 뒤로 단조 감소**한다. depth 1 은 과소적합으로 떨어진다.
    03 에서 쓴 depth 4 는 이미 0.5607 로 X0 기준선을 넘고 있었다 —
    **같은 깊이 축에서 두 칸만 더 갔으면 됐다.**

    ## 3. 학습량도 같이 봐야 한다

    깊이를 줄이면 모델 용량이 줄므로 라운드를 늘려 보상할 수 있다. 깊이 × 학습량 격자.
    """)
    return


@app.cell
def _(evaluate, pl):
    _rows = []
    for _d in [1, 2, 3]:
        for _lr, _n in [(0.01, 800), (0.01, 1600), (0.005, 3000)]:
            _m, _sd = evaluate({"max_depth": _d, "learning_rate": _lr,
                                "n_estimators": _n, "colsample_bytree": 0.5})
            _rows.append({"depth": _d, "lr": _lr, "n_estimators": _n,
                          "OOF R²": round(_m, 4), "시드 sd": round(_sd, 4)})
    grid_tbl = pl.DataFrame(_rows).sort("OOF R²", descending=True)
    grid_tbl
    return


@app.cell
def _(mo):
    mo.md("""
    `depth=2, lr=0.01, n=800` 이 최고이고 **학습량을 더 줘도 안 오른다**(포화).
    depth 1 만 라운드를 늘릴수록 오르는데, 끝까지 가도 0.554 로 depth 2 에 못 미친다.

    ## 4. 03 설정 → 최종 설정, 어느 인자가 벌었나

    한 번에 하나씩 바꿔 기여를 분해한다.
    """)
    return


@app.cell
def _(OURS, evaluate, pl):
    _steps = [
        ("03 설정", OURS),
        ("+ depth 4→3", {**OURS, "max_depth": 3}),
        ("+ colsample .6→.5", {**OURS, "max_depth": 3, "colsample_bytree": 0.5}),
        ("+ lr .03→.01, n 500→800",
         {**OURS, "max_depth": 3, "colsample_bytree": 0.5,
          "learning_rate": 0.01, "n_estimators": 800}),
        ("+ min_child_weight 10→1",
         {**OURS, "max_depth": 3, "colsample_bytree": 0.5,
          "learning_rate": 0.01, "n_estimators": 800, "min_child_weight": 1}),
        ("+ subsample .8→1.0",
         dict(max_depth=3, colsample_bytree=0.5, learning_rate=0.01, n_estimators=800)),
        ("+ depth 3→2",
         dict(max_depth=2, colsample_bytree=0.5, learning_rate=0.01, n_estimators=800)),
    ]
    _rows, _prev = [], None
    for _name, _p in _steps:
        _m, _sd = evaluate(_p)
        _rows.append({"단계": _name, "OOF R²": round(_m, 4),
                      "증분": round(_m - _prev, 4) if _prev is not None else None})
        _prev = _m
    ablation_tbl = pl.DataFrame(_rows)
    ablation_tbl
    return


@app.cell
def _(mo):
    mo.md("""
    **두 인자가 전부다** — `max_depth` 축소(+0.0074)와 `lr↓ · n↑`(+0.0063).
    colsample·min_child_weight·subsample 세 변경은 합쳐서 −0.0006 으로 노이즈 안이다.

    ## 5. 최종 설정 — 시드 10개, OOF·test 저장
    """)
    return


@app.cell
def _(FIX, KFold, X_te, X_tr, XGBRegressor, np, project_dir, r2, time, y):
    FINAL = {**FIX, "max_depth": 2}
    _t0 = time.time()
    xgb_oof, xgb_test, _per = {}, {}, []
    for _s in range(10):
        _oof = np.zeros(len(y)); _te = np.zeros(len(X_te))
        for _trn, _val in KFold(5, shuffle=True, random_state=_s).split(y):
            _m = XGBRegressor(random_state=24, n_jobs=1, verbosity=0, **FINAL)
            _m.fit(X_tr[_trn], y[_trn])
            _oof[_val] = _m.predict(X_tr[_val])
            _te += _m.predict(X_te) / 5
        xgb_oof[_s], xgb_test[_s] = _oof, _te
        _per.append(r2(y, _oof))
        np.save(project_dir / "oof" / f"xgb_d2_seed{_s}_oof.npy", _oof)
        np.save(project_dir / "oof" / f"xgb_d2_seed{_s}_test.npy", _te)
    print(f"FINAL {FINAL}")
    print(f"시드별 평균 {np.mean(_per):.4f} ±{np.std(_per, ddof=1):.4f} "
          f"(범위 {min(_per):.4f}~{max(_per):.4f}) {time.time() - _t0:.0f}s")
    return xgb_oof, xgb_test


@app.cell
def _(mo):
    mo.md("""
    ## 6. catboost 와 섞이는가

    09 블렌딩에서 catboost 변형끼리는 상관 0.998 이라 효과가 0 이었다.
    알고리즘이 다르면 달라지는지 본다. **조합은 사전 고정, 단순 평균만.**
    """)
    return


@app.cell
def _(np, pl, project_dir, r2, xgb_oof, y):
    _x10 = np.mean([xgb_oof[s] for s in range(10)], axis=0)
    _cb10 = np.mean([np.load(project_dir / "oof" / f"catboost_seed{s}_oof.npy")
                     for s in range(10)], axis=0)
    blend_tbl = pl.DataFrame({
        "구성": ["xgb_d2 (시드10)", "catboost (시드10)", "두 개 단순 평균"],
        "OOF R²": [r2(y, _x10), r2(y, _cb10), r2(y, (_x10 + _cb10) / 2)],
    }).with_columns(pl.col("OOF R²").round(4))
    corr = float(np.corrcoef(_x10, _cb10)[0, 1])
    blend_tbl
    return (corr,)


@app.cell
def _(corr, mo):
    mo.md(f"""
    두 OOF 의 상관은 **{corr:.4f}**. 09 의 catboost 변형끼리(0.998)보다 아주 조금 낮고,
    그만큼 블렌딩이 **+0.0011** 을 벌었다. 이 대회에서 블렌딩이 노이즈를 넘은 첫 사례다.
    """)
    return


@app.cell
def _(mo):
    mo.md("""## 7. 제출 파일""")
    return


@app.cell
def _(np, pl, project_dir, test, xgb_test):
    _x10 = np.mean([xgb_test[s] for s in range(10)], axis=0)
    _cb10 = np.mean([np.load(project_dir / "oof" / f"catboost_seed{s}_test.npy")
                     for s in range(10)], axis=0)
    _sample = pl.read_csv(project_dir / "data" / "raw" / "sample_submission.csv")
    for _name, _pred in [("exp05_xgb_d2_seed10", _x10),
                         ("exp06_xgb_d2_catboost_avg", (_x10 + _cb10) / 2)]:
        _sub = pl.DataFrame({"ID": test["ID"].cast(pl.Int64), "y": _pred})
        assert _sub.columns == _sample.columns, _name
        assert _sub.height == _sample.height, _name
        assert (_sub["ID"] == _sample["ID"]).all(), _name
        assert _sub["y"].is_nan().sum() == 0, _name
        _sub.write_csv(project_dir / "submissions" / f"{_name}.csv")
        print(f"SUBMISSION_WRITTEN {_name}.csv mean={_pred.mean():.3f} std={_pred.std():.3f}")
    return


@app.cell
def _(mo):
    mo.md("""
    ## 그래서 무엇을 바꾸는가

    ### 1. 06 인코딩 실험의 결론을 정정한다

    > ~~"xgb·lgbm 은 어떤 인코딩으로도 X0 기준선(0.5613)을 못 넘는다 → 블렌딩 후보에서 제외"~~

    **그 결론은 `max_depth=4` 에서만 참이었다.** 깊이를 2 로 내리면 0.5689 로
    기준선을 넘고 catboost(0.5670)와 동급이 된다. 인코딩이 아니라 **깊이**가 변수였다.

    실수의 구조는 이렇다 — 09 에서 catboost 깊이를 4/6 으로 바꿔 효과가 없자
    (+0.0008 / −0.0011) **그 결과를 xgb 에도 가정했다.** 모델마다 최적 깊이가 다른데
    한 모델에서 얻은 결론을 다른 모델에 옮긴 것이다.

    ### 2. 깊이는 모델마다 따로 재야 한다

    | 모델 | 최적 깊이 | 기본값에서 이동 |
    |---|---|---|
    | catboost | 5 (기본) | 없음 — 4·6 둘 다 나빠짐 |
    | **xgb** | **2** | **6 → 2, 네 칸** |

    같은 데이터인데 catboost 는 기본 깊이가 최적이고 xgb 는 네 칸을 내려야 했다.
    트리 구성 방식이 달라서(catboost 는 symmetric tree) 같은 `depth` 숫자가
    같은 용량을 뜻하지 않는다.

    ### 3. 블렌딩이 처음으로 작동했다

    09 에서 catboost 변형끼리 섞어 +0.0012(노이즈 안)였는데,
    알고리즘이 다른 둘을 섞으니 **+0.0011 이 OOF 에서 유지되고 Private 에서도 전달**됐다.
    "섞을 재료가 없다"가 아니라 **"재료를 한 알고리즘에서만 찾고 있었다"** 였다.

    ### 4. 제출 결과 — CV 가 순위를 못 맞혔다

    | 제출 | CV | Private | 갭 |
    |---|---|---|---|
    | depth=3 설정 (recv03) | 0.5676 | **0.55166** | **+0.0159** |
    | exp06 블렌딩 | **0.5713** | 0.55158 | +0.0197 |
    | exp05 xgb depth=2 | 0.5700 | 0.55083 | +0.0192 |
    | exp04 catboost | 0.5702 | 0.55015 | +0.0201 |

    **CV 꼴찌가 Private 1등이다.** 그리고 갭이 **깊이가 얕을수록 작다** —
    depth 3(+0.0159) < depth 2(+0.0192) < catboost(+0.0201).

    05 단계에서 "갭이 +0.020 으로 일정하니 CV 를 믿어도 된다"고 결론냈는데,
    그때 잰 네 구조가 **전부 catboost 계열이거나 X0 평균표**였다.
    알고리즘과 적합 강도를 바꾸면 갭은 **+0.0159 ~ +0.0216** 범위에서 움직인다.

    > 이 대회의 올바른 전략은 "CV 최대화"가 아니라
    > **"CV 를 조금 포기하고 더 단순한 모델을 고르는 것"** 이었다.
    > 다만 차이가 0.0001~0.0015 로 시드 변동(±0.0028) 안이라 단정하지는 않는다.
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
