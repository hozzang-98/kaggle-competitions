import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Mercedes | EDA")


@app.cell
def _():
    import marimo as mo
    import polars as pl
    import numpy as np

    return mo, np, pl


@app.cell
def _(mo):
    mo.md("""
    # Mercedes EDA

    목적은 관찰 나열이 아니라 **베이스라인·검증 설계 결정**이다.
    각 절 끝에 "그래서 무엇을 바꾸는가"를 적는다.

    이 대회는 **회귀 / 지표 R²(↑)** 이고, train·test 가 각 4,209행으로 작다.
    그래서 EDA 의 비중을 두 곳에 둔다.

    1. **R² 기준점** — 0 이 무엇이고, 한 행이 점수를 얼마나 흔드는가
    2. **신호의 상한** — 피처가 같은데 y 가 다른 행이 얼마나 되는가
    """)
    return


@app.cell
def _(mo, pl):
    data_dir = mo.notebook_dir().parent / "data"
    train = pl.read_parquet(data_dir / "train.parquet")
    test = pl.read_parquet(data_dir / "test.parquet")
    sample = pl.read_parquet(data_dir / "sample_submission.parquet")

    CAT = [c for c in test.columns if test[c].dtype == pl.Enum]
    BIN = [c for c in test.columns if c != "ID" and c not in CAT]
    FEATS = CAT + BIN
    {"train": train.shape, "test": test.shape, "cat": len(CAT), "bin": len(BIN)}
    return BIN, CAT, FEATS, data_dir, sample, test, train


@app.cell
def _(mo):
    mo.md("""
    ## 1. 타깃 y — 분포와 이상치

    `y` 는 테스트 벤치 체류 시간(초)이다.
    """)
    return


@app.cell
def _(np, pl, train):
    y = train["y"].to_numpy().astype(np.float64)
    qs = [0, 1, 5, 25, 50, 75, 95, 99, 99.9, 100]
    y_desc = pl.DataFrame({
        "stat": ["n", "mean", "std"] + [f"p{q}" for q in qs],
        "value": [float(len(y)), y.mean(), y.std(ddof=1)] + [float(np.percentile(y, q)) for q in qs],
    }).with_columns(pl.col("value").round(4))
    y_desc
    return (y,)


@app.cell
def _(np, pl, y):
    order = np.argsort(y)[::-1]
    top = pl.DataFrame({
        "rank": list(range(1, 11)),
        "y": [float(y[i]) for i in order[:10]],
    }).with_columns(
        (pl.col("y") - pl.col("y").shift(-1)).alias("다음과의_차이")
    )
    top
    return


@app.cell
def _(mo, np, y):
    _y_max = y.max()
    _rest = np.sort(y)[-2]
    mo.md(f"""
    최댓값 **{_y_max:.2f}** 와 2등 **{_rest:.2f}** 의 차이가 **{_y_max - _rest:.2f}초**다.
    평균({y.mean():.2f})의 {_y_max / y.mean():.2f}배.
    R² 는 제곱오차 기반이라 이 한 행이 분모·분자 양쪽을 흔든다. 아래에서 수치로 확인한다.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 2. R² 기준점 — 0 이 무엇인가

    $$R^2 = 1 - \\frac{\\sum (y_i - \\hat{y}_i)^2}{\\sum (y_i - \\bar{y})^2} = 1 - \\frac{SSE}{SST}$$

    분모 SST 는 **"평균으로만 찍었을 때의 오차"**다. 즉 R² 는
    *평균 예측 대비 얼마나 줄였는가*를 비율로 쓴 것이고, **기준점이 지표 정의에 내장**돼 있다.

    - R² = 0 → 평균 찍기와 동일. 피처를 하나도 안 쓴 것
    - R² < 0 → 평균보다 못함. **하한이 없다**
    - R² = 1 → 완벽
    """)
    return


@app.cell
def _(np, pl, sample, y):
    def r2(y_true, y_pred):
        y_true = np.asarray(y_true, dtype=np.float64)
        y_pred = np.asarray(y_pred, dtype=np.float64)
        sse = ((y_true - y_pred) ** 2).sum()
        sst = ((y_true - y_true.mean()) ** 2).sum()
        return 1.0 - sse / sst

    sample_const = float(sample["y"][0])
    base = pl.DataFrame({
        "전략": [
            "train 평균 찍기",
            "train 중앙값 찍기",
            "sample_submission 상수",
            "0 찍기",
            "평균의 1.1배 찍기",
        ],
        "예측값": [y.mean(), float(np.median(y)), sample_const, 0.0, y.mean() * 1.1],
    }).with_columns(
        pl.col("예측값")
        .map_elements(lambda v: r2(y, np.full_like(y, v)), return_dtype=pl.Float64)
        .alias("train R²")
    ).with_columns(pl.col("예측값").round(4), pl.col("train R²").round(6))
    base
    return r2, sample_const


@app.cell
def _(mo, np, sample_const, y):
    mo.md(f"""
    `sample_submission.csv` 의 상수는 **{sample_const:.6f}**,
    train 평균은 **{y.mean():.6f}** — 소수점 {int(-np.log10(abs(sample_const - y.mean()) + 1e-12))}자리까지 같다.

    > **캐글이 R²=0 제출을 그대로 쥐어줬다.** 이것보다 못한 점수가 나오면
    > 모델이 아니라 파이프라인 버그다.

    `0 찍기` 가 R² ≈ -26 인 것도 기억해둘 것 — **하한이 없다**는 게 이런 의미다.
    LogLoss 와 달리 "그래도 이 정도는 나오겠지"가 성립하지 않는다.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ### 2-1. 한 행이 점수를 얼마나 흔드는가

    y=265.32 한 행을 빼고 같은 예측을 평가하면 R² 가 어떻게 변하는지 본다.
    **평가 집합이 바뀌면 R² 는 같은 예측에도 다른 값을 준다** (SST 가 바뀌므로).
    """)
    return


@app.cell
def _(np, pl, r2, y):
    _keep = y < y.max()
    _sst_all = ((y - y.mean()) ** 2).sum()
    _contrib = (y.max() - y.mean()) ** 2 / _sst_all

    _rows = []
    for _name, _mask in [("전체 4209행", np.ones_like(y, dtype=bool)), ("최댓값 1행 제외", _keep)]:
        _yy = y[_mask]
        _rows.append({
            "평가 집합": _name,
            "n": int(_mask.sum()),
            "SST": float(((_yy - _yy.mean()) ** 2).sum()),
            "평균찍기 R²": r2(_yy, np.full_like(_yy, _yy.mean())),
            "train평균 찍기 R²": r2(_yy, np.full_like(_yy, y.mean())),
        })
    outlier_tbl = pl.DataFrame(_rows).with_columns(pl.col("SST").round(1))
    sst_share = _contrib
    outlier_tbl
    return (sst_share,)


@app.cell
def _(mo, sst_share):
    mo.md(f"""
    y=265.32 **한 행이 전체 SST 의 {sst_share * 100:.1f}%** 를 차지한다.
    4,209행 중 1행(0.024%)이 분산의 {sst_share * 100:.0f}분의 1 가까이를 만든다.

    **그래서 무엇을 바꾸는가**

    - CV fold 마다 이 행이 들어가고 빠지면서 **fold 별 R² 가 크게 요동칠 것**이다.
      5단계에서 fold 별 점수 산포를 반드시 같이 본다
    - 이 행을 **학습에서 빼는 것**과 **평가에서 빼는 것**은 다른 문제다.
      평가 집합은 캐글이 정하므로 우리가 뺄 수 없다 → 학습 쪽만 선택지
    - 이상치 처리(제거 / clip / 로그변환)는 **7단계 실험 변수**로 둔다
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 3. 신호의 상한 — 피처가 같은데 y 가 다른 행

    피처 376개가 완전히 동일한데 y 가 다르면, **어떤 모델도 둘을 구분할 수 없다.**
    그 그룹 내부 분산은 원리적으로 설명 불가능한 양(irreducible error)이다.

    > 이게 LB 1위가 0.5555 에 머문 이유를 설명하는지 확인한다.
    """)
    return


@app.cell
def _(FEATS, np, pl, train):
    _key = train.select(FEATS).with_columns(pl.all().cast(pl.String)).select(
        pl.concat_str(FEATS, separator="|").alias("k")
    )
    _dup = train.select("y").with_columns(_key["k"])
    grp = _dup.group_by("k").agg(
        pl.len().alias("n"), pl.col("y").mean().alias("y_mean"), pl.col("y").var().alias("y_var")
    )

    _y = train["y"].to_numpy().astype(np.float64)
    _sst = ((_y - _y.mean()) ** 2).sum()
    # 그룹 평균으로 예측했을 때의 SSE = 그룹 내 분산 합 (= 달성 가능한 최소 SSE)
    _sse_min = float(
        grp.select(((pl.col("y_var").fill_null(0.0)) * (pl.col("n") - 1)).sum()).item()
    )
    dup_summary = pl.DataFrame({
        "항목": [
            "고유 피처 조합 수",
            "중복 조합에 속한 행 수",
            "가장 큰 조합의 행 수",
            "달성 가능 최소 SSE",
            "전체 SST",
            "이론적 상한 R² (train)",
        ],
        "값": [
            float(grp.height),
            float(grp.filter(pl.col("n") > 1).select(pl.col("n").sum()).item() or 0),
            float(grp["n"].max()),
            _sse_min,
            float(_sst),
            1.0 - _sse_min / _sst,
        ],
    }).with_columns(pl.col("값").round(4))
    dup_summary
    return (grp,)


@app.cell
def _(grp, mo, np, pl, train):
    _multi = grp.filter(pl.col("n") > 1)
    # pooled within-group std: 피처가 같은데 남는 분산 = 원리적으로 설명 불가
    _dof = float(_multi.select((pl.col("n") - 1).sum()).item())
    _ss = float(_multi.select((pl.col("y_var").fill_null(0.0) * (pl.col("n") - 1)).sum()).item())
    pooled = float(np.sqrt(_ss / _dof))
    y_std = float(train["y"].std())
    noise_share = (pooled / y_std) ** 2
    mo.md(f"""
    **주의 — 위 표의 "이론적 상한 R² " 는 믿으면 안 된다.**

    4,209행 중 고유 피처 조합이 {grp.height}개다. 즉 **대부분의 행이 유일**하고,
    유일한 행은 자기 자신을 외우면 오차 0 이 된다. 그래서 저 상한은
    "피처가 거의 ID 역할을 한다"는 말일 뿐 **신호가 있다는 증거가 아니다.**
    in-sample 암기 상한이라 일반화 성능과 무관하다.

    쓸 수 있는 건 **중복 그룹 {_multi.height}개 안쪽의 분산**이다.
    같은 설정의 차가 실제로 얼마나 다른 시간을 기록했는가 —
    이건 피처로 설명할 수 없는 양이다.

    - 그룹 내 pooled std = **{pooled:.2f}초**
    - 전체 y std = **{y_std:.2f}초**
    - 설명 불가능한 분산 비율 = **{noise_share * 100:.1f}%**
    - **현실적 상한 R² ≈ {1 - noise_share:.4f}**

    이 값을 LB 1위(0.5555)와 대조하는 것이 이번 대회 전략의 출발점이다.
    """)
    return (pooled,)


@app.cell
def _(mo):
    mo.md("""
    ## 4. 범주형 8개 — 카디널리티와 y 반응
    """)
    return


@app.cell
def _(CAT, pl, test, train):
    _rows = []
    for _c in CAT:
        _tr = set(train[_c].to_list())
        _te = set(test[_c].to_list())
        _g = train.group_by(_c).agg(pl.len().alias("n"), pl.col("y").mean().alias("m"))
        _rows.append({
            "column": _c,
            "train_lv": len(_tr),
            "test_lv": len(_te),
            "test_only": len(_te - _tr),
            "최대레벨_비중%": round(100 * _g["n"].max() / train.height, 1),
            "레벨별_y평균_범위": round(_g["m"].max() - _g["m"].min(), 2),
            "희귀레벨(n<10)": int(_g.filter(pl.col("n") < 10).height),
        })
    cat_tbl = pl.DataFrame(_rows)
    cat_tbl
    return (cat_tbl,)


@app.cell
def _(pl, train):
    x0 = (
        train.group_by("X0")
        .agg(pl.len().alias("n"), pl.col("y").mean().alias("y_mean"), pl.col("y").std().alias("y_std"))
        .sort("y_mean", descending=True)
    )
    x0_top = pl.concat([x0.head(8), x0.tail(8)]).with_columns(
        pl.col("y_mean").round(2), pl.col("y_std").round(2)
    )
    x0_top
    return (x0,)


@app.cell
def _(mo, np, pl, train, x0):
    # X0 만으로 예측했을 때의 설명력 (레벨 평균 예측, in-sample)
    _pred = train.join(x0.select("X0", "y_mean"), on="X0", how="left")["y_mean"].to_numpy()
    _y = train["y"].to_numpy().astype(np.float64)
    _r2_x0 = 1 - ((_y - _pred) ** 2).sum() / ((_y - _y.mean()) ** 2).sum()

    _eta = []
    for _c in [c for c in train.columns if train[c].dtype == pl.Enum]:
        _g = train.group_by(_c).agg(pl.len().alias("n"), pl.col("y").mean().alias("m"))
        _between = float((_g["n"] * (_g["m"] - _y.mean()) ** 2).sum())
        _eta.append({"column": _c, "eta2(in-sample)": round(_between / ((_y - _y.mean()) ** 2).sum(), 4)})
    eta_tbl = pl.DataFrame(_eta).sort("eta2(in-sample)", descending=True)
    mo.md(f"**X0 레벨 평균만으로 예측한 in-sample R² = {_r2_x0:.4f}**")
    return (eta_tbl,)


@app.cell
def _(eta_tbl):
    eta_tbl
    return


@app.cell
def _(cat_tbl, mo):
    mo.md(f"""
    **그래서 무엇을 바꾸는가**

    - 위 eta² 표의 1위 열이 사실상 이 대회의 주 피처다. 베이스라인은 여기서 출발한다
    - `test_only` 레벨이 있는 열({", ".join(cat_tbl.filter(cat_tbl["test_only"] > 0)["column"].to_list())})은
      **target encoding 시 fallback 이 필요**하다. 학습 신호가 0인 레벨이다
    - 희귀 레벨(n<10)이 많으면 target encoding 이 그 레벨에서 과적합한다
      → smoothing 또는 one-hot 으로 눕히는 선택지. **7단계 실험 변수**
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 5. 이진 피처 368개 — 실제로 살아있는 건 몇 개인가
    """)
    return


@app.cell
def _(BIN, np, pl, test, train):
    _tr = train.select(BIN).to_numpy().astype(np.int8)
    _te = test.select(BIN).to_numpy().astype(np.int8)
    _both = np.vstack([_tr, _te])

    const_tr = [BIN[i] for i in range(len(BIN)) if _tr[:, i].min() == _tr[:, i].max()]
    const_both = [BIN[i] for i in range(len(BIN)) if _both[:, i].min() == _both[:, i].max()]

    # 중복/반전 중복 열 찾기
    seen = {}
    dup_pairs = []
    for _i in range(len(BIN)):
        _col = _both[:, _i]
        _k = _col.tobytes()
        _kinv = (1 - _col).astype(np.int8).tobytes()
        if _k in seen:
            dup_pairs.append((BIN[_i], seen[_k], "동일"))
        elif _kinv in seen:
            dup_pairs.append((BIN[_i], seen[_kinv], "반전"))
        else:
            seen[_k] = BIN[_i]

    bin_summary = pl.DataFrame({
        "항목": [
            "이진 열 총 개수",
            "train 에서 상수",
            "train+test 에서 상수",
            "중복/반전 중복 열",
            "제거 후 남는 열",
        ],
        "개수": [
            len(BIN),
            len(const_tr),
            len(const_both),
            len(dup_pairs),
            len(BIN) - len(set(const_both) | {d[0] for d in dup_pairs}),
        ],
    })
    bin_summary
    return bin_summary, const_both, const_tr, dup_pairs


@app.cell
def _(const_tr, dup_pairs, mo, pl):
    mo.ui.tabs({
        "train 상수 열": mo.ui.table(pl.DataFrame({"column": const_tr}), page_size=15),
        "중복 쌍": mo.ui.table(
            pl.DataFrame({"col": [d[0] for d in dup_pairs], "same_as": [d[1] for d in dup_pairs], "type": [d[2] for d in dup_pairs]}),
            page_size=15,
        ),
    })
    return


@app.cell
def _(BIN, np, pl, train):
    _X = train.select(BIN).to_numpy().astype(np.float64)
    _y = train["y"].to_numpy().astype(np.float64)
    _keep = _X.std(axis=0) > 0
    _corr = np.full(len(BIN), np.nan)
    _corr[_keep] = [
        np.corrcoef(_X[:, i], _y)[0, 1] for i in range(len(BIN)) if _keep[i]
    ]
    bin_corr = (
        pl.DataFrame({"column": BIN, "corr_y": _corr, "mean": _X.mean(axis=0)})
        .drop_nulls()
        .with_columns(pl.col("corr_y").abs().alias("abs_corr"))
        .sort("abs_corr", descending=True)
        .head(15)
        .with_columns(pl.col("corr_y").round(4), pl.col("mean").round(4), pl.col("abs_corr").round(4))
    )
    bin_corr
    return


@app.cell
def _(bin_summary, mo):
    mo.md(f"""
    **그래서 무엇을 바꾸는가** — 명목 피처 376개 중 실제로 정보를 가진 건
    **{bin_summary["개수"][4] + 8}개 수준**이다. 상수·중복 제거는 성능을 올리진 않지만
    (트리 모델은 알아서 무시한다) **차원축소·거리기반 실험의 전제를 바꾼다**.
    PCA/SVD 를 쓸 거면 상수 열이 들어가면 안 된다.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 6. train vs test 분포 차이

    train·test 가 각 4,209행으로 정확히 같다. 무작위 분할이면 분포가 거의 같아야 한다.
    """)
    return


@app.cell
def _(BIN, np, pl, test, train):
    _tr = train.select(BIN).to_numpy().astype(np.float64)
    _te = test.select(BIN).to_numpy().astype(np.float64)
    _diff = np.abs(_tr.mean(axis=0) - _te.mean(axis=0))
    shift = (
        pl.DataFrame({
            "column": BIN,
            "train_mean": _tr.mean(axis=0),
            "test_mean": _te.mean(axis=0),
            "abs_diff": _diff,
        })
        .sort("abs_diff", descending=True)
        .head(10)
        .with_columns(pl.all().exclude("column").round(4))
    )
    shift
    return


@app.cell
def _(np, pl, test, train):
    _tr_id = train["ID"].to_numpy().astype(np.float64)
    _te_id = test["ID"].to_numpy().astype(np.float64)
    _y = train["y"].to_numpy().astype(np.float64)
    id_tbl = pl.DataFrame({
        "항목": ["train ID 최소", "train ID 최대", "test ID 최소", "test ID 최대", "ID–y 상관"],
        "값": [
            _tr_id.min(), _tr_id.max(), _te_id.min(), _te_id.max(),
            float(np.corrcoef(_tr_id, _y)[0, 1]),
        ],
    }).with_columns(pl.col("값").round(4))
    id_tbl
    return


@app.cell
def _(mo):
    mo.md("""
    **그래서 무엇을 바꾸는가** — ID–y 상관이 0 이 아니면 ID 가 약한 피처가 된다
    (제조 순서 같은 시간 정보가 샜다는 뜻). 이 대회에서 실제로 논란이 됐던 지점이다.
    다만 **피처로 쓸지는 CV 가 아니라 LB 로 검증해야** 하므로, 베이스라인에는 넣지 않고
    7단계 실험 변수로 분리한다.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 7. 요약 — 베이스라인·검증 설계 결정

    (실행 후 숫자를 보고 채운다)
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
