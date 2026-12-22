import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Bike | 블렌딩 제출본")


@app.cell
def _():
    import itertools
    from datetime import date

    import marimo as mo
    import numpy as np
    import polars as pl
    import lightgbm as lgb
    from catboost import CatBoostRegressor

    return CatBoostRegressor, date, itertools, lgb, mo, np, pl


@app.cell
def _(mo):
    mo.md("""
    # exp10 — lgbm + cat 블렌딩

    모델·하이퍼파라미터·피처 축이 전부 닫힌 뒤 남은 마지막 후보다.

    `11_autogluon.py` 에서 AG 1층 최선(0.31012)이 우리 cat(0.31017)과 **동률**이었고,
    차이는 2층(−0.0032)에서 났다. 그래서 우리도 섞어본다.

    **가중치를 데이터로 고르지 않는다.** log 공간 단순평균이다 —
    [[Mercedes]] 교훈 1: OOF 를 보고 조합을 고르는 단계가 끼면 그 이후 CV 는 out-of-sample 이 아니다.

    | | CV group_day |
    |---|---:|
    | cat 단독 (시드 3개 평균) | 0.30949 |
    | lgbm 단독 | 0.31626 |
    | **lgbm + cat 단순평균** | **0.30793** (−0.0016) |

    시드는 **3개 평균**을 쓴다 (단일 시드 0.31017 → 3개 평균 0.30949, −0.0007).
    exp06 은 시드 하나였으므로 이 변경도 같이 들어간다 — **두 변화가 섞인다는 점을 기록해 둔다.**
    """)
    return


@app.cell
def _(CatBoostRegressor, lgb, mo, np, pl):
    project_dir = mo.notebook_dir().parent

    def add_cols(df):
        _d = pl.col("datetime").dt
        return df.with_columns(year=_d.year(), month=_d.month(), day=_d.day(),
                               hour=_d.hour(), weekday=_d.weekday() - 1, date=_d.date())

    train = add_cols(pl.read_parquet(project_dir / "data" / "train.parquet"))
    test = add_cols(pl.read_parquet(project_dir / "data" / "test.parquet"))
    BASE = ["season", "holiday", "workingday", "weather", "temp", "atemp",
            "humidity", "windspeed", "year", "hour", "weekday"]
    SEEDS = [0, 1, 2]

    _X, _y = train.select(BASE).to_numpy(), np.log1p(train["count"].to_numpy().astype(np.float64))
    _Xt = test.select(BASE).to_numpy()

    def _avg(maker):
        return np.mean([maker(_s).fit(_X, _y).predict(_Xt) for _s in SEEDS], axis=0)

    log_cat = _avg(lambda s: CatBoostRegressor(depth=5, random_seed=s, verbose=0,
                                               allow_writing_files=False))
    log_lgb = _avg(lambda s: lgb.LGBMRegressor(random_state=s, verbose=-1, n_jobs=-1))
    log_blend = (log_cat + log_lgb) / 2

    pred = {k: np.clip(np.expm1(v), 0, None)
            for k, v in [("cat", log_cat), ("lgbm", log_lgb), ("blend", log_blend)]}
    for _k, _v in pred.items():
        assert _v.mean() > train["count"].mean() * 0.3, _k
        print(f"{_k:6s} 예측 평균 {_v.mean():.2f}")
    print(f"log 공간 상관 cat↔lgbm {np.corrcoef(log_cat, log_lgb)[0, 1]:.5f}")
    return pred, project_dir, test, train


@app.cell
def _(date, np, pl, pred, project_dir, test, train):
    POST = [date(2011, 5, 30), date(2012, 5, 28), date(2011, 11, 24), date(2012, 11, 22),
            date(2011, 12, 24), date(2012, 12, 24), date(2011, 12, 25), date(2012, 12, 25)]
    mask = test["date"].is_in(POST).to_numpy()
    _sample = pl.read_csv(project_dir / "data" / "raw" / "sampleSubmission.csv")
    _dt = test["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")

    _out = np.where(mask, pred["blend"] * 0.5, pred["blend"])
    _sub = pl.DataFrame({"datetime": _dt, "count": _out})
    assert _sub.columns == _sample.columns and _sub.height == 6493
    assert _sub["datetime"].to_list() == _sample["datetime"].to_list()
    assert (_sub["count"].to_numpy() >= 0).all()
    _sub.write_csv(project_dir / "submissions" / "exp10_blend_cat_lgbm_holiday.csv")
    print(f"→ submissions/exp10_blend_cat_lgbm_holiday.csv (평균 {_out.mean():.2f})")

    _prev = pl.read_csv(project_dir / "submissions" / "exp06_cat_d5_holiday_x0.5.csv")["count"].to_numpy()
    _d = np.log1p(_out) - np.log1p(_prev)
    print(f"exp06 ↔ exp10 예측 거리(RMSLE) {np.sqrt(np.mean(_d ** 2)):.5f}")
    return (mask,)


@app.cell
def _(mask, np, pl, project_dir, test):
    # exp11 — AutoGluon 예측 (.venv-ag 가 만든 파일을 읽어서 후처리만 얹는다)
    _ag = project_dir / "submissions" / "_ag_raw_pred.csv"
    if _ag.exists():
        _p = pl.read_csv(_ag)["count"].to_numpy()
        _out = np.where(mask, _p * 0.5, _p)
        _sub = pl.DataFrame({"datetime": test["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                             "count": _out})
        _sub.write_csv(project_dir / "submissions" / "exp11_autogluon_holiday.csv")
        print(f"→ submissions/exp11_autogluon_holiday.csv (평균 {_out.mean():.2f})")
    else:
        print("_ag_raw_pred.csv 없음 — 11_autogluon_predict.py 를 먼저 돌린다")
    return


if __name__ == "__main__":
    app.run()
