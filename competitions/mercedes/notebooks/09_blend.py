import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Mercedes | exp 블렌딩")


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
    # 실험 ④ — catboost 변형 단순 평균 블렌딩

    AutoGluon 교훈: 4,209행에서 "OOF 보고 가중치 고르기"는 CV 를 부풀린다(0.592 → Private 0.541).
    그래서 여기선 **조합을 미리 정하고 단순 평균만** 한다. 가중치 탐색 없음.

    재료는 catboost native 변형이다. ①③ 에서 xgb·lgbm 은 기준선도 못 넘어 제외했다.
    하이퍼파라미터 변형 5개를 재료로 추가하면서, 각각의 단독 점수로 **튜닝 방향**도 같이 본다.

    | 재료 | 설정 |
    |---|---|
    | base | it500 lr0.05 d5 — 03 에서 재활용 |
    | drop | base + y=265 학습 제외 — 07 에서 재활용 |
    | d4 / d6 | depth 4 / 6 |
    | it1000 | iterations 1000, lr 0.03 |
    | l2_10 | l2_leaf_reg 10 (기본 3) |
    | rsm50 | rsm 0.5 — 라운드마다 피처 50% 만 |

    **사전 고정 블렌딩**: base+drop / base+d4+d6 / 전체 7개.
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
    SEEDS = [0, 1, 2]
    BASE = dict(iterations=500, learning_rate=0.05, depth=5)
    VARIANTS = {
        "d4": {**BASE, "depth": 4},
        "d6": {**BASE, "depth": 6},
        "it1000": {**BASE, "iterations": 1000, "learning_rate": 0.03},
        "l2_10": {**BASE, "l2_leaf_reg": 10},
        "rsm50": {**BASE, "rsm": 0.5},
    }

    def r2(yt, yp):
        return 1.0 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()

    def run(params):
        oofs, tests, rows = {}, {}, []
        for seed in SEEDS:
            t0 = time.time()
            oof = np.zeros(len(y)); te = np.zeros(len(X_te))
            for f, (trn, val) in enumerate(KFold(5, shuffle=True, random_state=seed).split(y)):
                m = CatBoostRegressor(
                    **params, cat_features=CAT_IDX, random_seed=seed * 100 + f,
                    verbose=0, thread_count=1, allow_writing_files=False,
                )
                m.fit(X_tr[trn], y[trn])
                oof[val] = m.predict(X_tr[val])
                te += m.predict(X_te) / 5
            oofs[seed], tests[seed] = oof, te
            rows.append({"seed": seed, "oof_r2": r2(y, oof), "sec": time.time() - t0})
        return oofs, tests, rows

    # 재활용: base(03), drop(07)
    def load(name):
        return (
            {s: np.load(oof_dir / f"{name}_seed{s}_oof.npy") for s in SEEDS},
            {s: np.load(oof_dir / f"{name}_seed{s}_test.npy") for s in SEEDS},
        )

    return SEEDS, VARIANTS, load, r2, run


@app.cell
def _(VARIANTS, load, np, oof_dir, r2, run, y):
    ING = {"base": load("catboost"), "drop": load("catboost_drop")}
    single_rows = []
    for name in ["base", "drop"]:
        for s, o in ING[name][0].items():
            single_rows.append({"ingredient": name, "seed": s, "oof_r2": r2(y, o)})
    for name, params in VARIANTS.items():
        oofs, tests, rows = run(params)
        ING[name] = (oofs, tests)
        for r in rows:
            single_rows.append({"ingredient": name, **{k: r[k] for k in ("seed", "oof_r2")}})
        for s in oofs:
            np.save(oof_dir / f"catboost_{name}_seed{s}_oof.npy", oofs[s])
            np.save(oof_dir / f"catboost_{name}_seed{s}_test.npy", tests[s])
        print(f"DONE {name:8s} oof={np.mean([r['oof_r2'] for r in rows]):.4f}")
    return ING, single_rows


@app.cell
def _(mo):
    mo.md("""## 재료 단독 점수 — 하이퍼파라미터 방향""")
    return


@app.cell
def _(pl, single_rows):
    singles = (
        pl.DataFrame(single_rows).group_by("ingredient")
        .agg(pl.col("oof_r2").mean().alias("시드별 평균"), pl.col("oof_r2").std().alias("시드 sd"))
        .sort("시드별 평균", descending=True)
        .with_columns(pl.all().exclude("ingredient").round(4), (pl.col("시드별 평균") - 0.5670).round(4).alias("base 대비"))
    )
    singles
    return (singles,)


@app.cell
def _(mo):
    mo.md("""
    ## 블렌딩 — 사전 고정 조합

    각 재료는 시드 3개 평균(fold 15개 평균)을 쓴다. 그 위에 재료 간 단순 평균.
    """)
    return


@app.cell
def _(ING, SEEDS, np, pl, project_dir, r2, y):
    def seed_avg(name, which):
        return np.mean([ING[name][which][s] for s in SEEDS], axis=0)

    BLENDS = {
        "base (시드평균, 참고)": ["base"],
        "base+drop": ["base", "drop"],
        "base+d4+d6": ["base", "d4", "d6"],
        "전체 7개": list(ING.keys()),
    }
    blend_rows, blend_test = [], {}
    for bname, members in BLENDS.items():
        oof = np.mean([seed_avg(m, 0) for m in members], axis=0)
        te = np.mean([seed_avg(m, 1) for m in members], axis=0)
        blend_test[bname] = te
        blend_rows.append({"blend": bname, "n": len(members), "OOF R²": r2(y, oof)})
    blends = pl.DataFrame(blend_rows).with_columns(
        pl.col("OOF R²").round(4), (pl.col("OOF R²") - 0.5698).round(4).alias("base 시드평균 대비")
    )
    blends.write_csv(project_dir / "eval" / "exp_blend.csv")
    blends
    return blend_test, blends


@app.cell
def _(ING, SEEDS, np, pl):
    _names = list(ING.keys())
    _M = np.column_stack([np.mean([ING[n][0][s] for s in SEEDS], axis=0) for n in _names])
    _C = np.corrcoef(_M.T)
    corr = pl.DataFrame({"": _names, **{n: _C[:, i].round(4) for i, n in enumerate(_names)}})
    corr
    return


@app.cell
def _(mo):
    mo.md("""
    ## 그래서 무엇을 바꾸는가

    ### 재료 단독 — 하이퍼파라미터는 포화됐다

    | 재료 | 시드별 평균 | base 대비 |
    |---|---|---|
    | l2_10 | 0.5694 | +0.0024 |
    | drop | 0.5692 | +0.0022 |
    | d4 | 0.5678 | +0.0008 |
    | rsm50 | 0.5675 | +0.0005 |
    | **base** | 0.5670 | — |
    | it1000 | 0.5661 | −0.0009 |
    | d6 | 0.5659 | −0.0011 |

    7개 전부 **0.566~0.569 안**이다. 방향은 일관된다 — 규제를 세게(l2↑, depth↓, 이상치 제거)
    하면 아주 조금 오르고, 용량을 키우면(depth 6, 1000라운드) 아주 조금 내린다.
    하지만 최대 +0.0024 로 채택 기준(+0.005) 미달. **튜닝으로 벌 게 없다.**

    ### 블렌딩 — 상관 0.998 이라 섞어도 같은 것

    | 블렌딩 | OOF R² | base 시드평균 대비 |
    |---|---|---|
    | base+drop | 0.5710 | +0.0012 |
    | 전체 7개 | 0.5707 | +0.0009 |
    | base+d4+d6 | 0.5700 | +0.0002 |

    재료 간 상관이 **0.9981~0.9994**. 베이스라인 때 모델 간 0.97~0.99 였던 것보다 더 닮았다.
    같은 catboost 의 변형이니 당연하다. 섞어봤자 시드를 더 돌린 것과 같다.

    ### 결정

    - ④ 도 기각. **①②③④ 네 실험 전부 베이스라인 설정이 최선이거나 노이즈 안.**
    - catboost native, 기본 하이퍼파라미터, 376피처, 4,209행 — 이게 이 대회의 답이다.
      더 짜낼 곳이 없다는 게 네 실험의 결론이고, 천장(0.597)·Private 1위(0.5555)·우리(0.5496)
      사이의 간격이 그걸 뒷받침한다
    - 최종 제출은 CV 최선이 아니라 **"구조별 Private 갭" 한 점을 더 찍는 용도**로 고른다
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
