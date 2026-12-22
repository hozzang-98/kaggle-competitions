import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Bike | 날짜 열과 분할축")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import polars as pl
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import GroupKFold

    return GroupKFold, RandomForestRegressor, mo, np, pl


@app.cell
def _(mo):
    mo.md("""
    # 날짜 열 — 분할축과 겹치는 피처

    `02_eda.py` 에서 확인한 것: **train 은 매월 1–19일, test 는 20–말일.**
    이 갈림과 겹치는 열이 둘 있다.

    | 열 | 왜 위험한가 |
    |---|---|
    | `day` | train 1–19 · test 20–31 로 **값이 하나도 안 겹친다**. 모델이 본 적 없는 값을 받는다 |
    | `month` | 값(1–12)은 겹치지만 모델이 배우는 것은 **"그 달 초·중순의 수준"** 이다 |

    `day` 는 직관적으로 위험하다. **`month` 가 함정인 이유는 한 겹 더 들어가야 보인다** —
    train/test 가 매월 번갈아 나오므로 `month` 는 "계절"이 아니라 "그 달 앞부분"을 가리키게 된다.

    여기서 재는 것은 **검증 체계가 이 위험을 잡아내는가**다.
    세 체계 전부 train 안에 있고, train 에는 20일 이후가 없다. 못 잡으면 그것이 결론이다.
    """)
    return


@app.cell
def _(GroupKFold, np, pl, mo):
    project_dir = mo.notebook_dir().parent
    data_dir = project_dir / "data"

    def add_cols(df):
        _d = pl.col("datetime").dt
        return df.with_columns(year=_d.year(), month=_d.month(), day=_d.day(),
                               hour=_d.hour(), weekday=_d.weekday() - 1)

    train = add_cols(pl.read_parquet(data_dir / "train.parquet"))
    test = add_cols(pl.read_parquet(data_dir / "test.parquet"))

    BASE_COLS = ["season", "holiday", "workingday", "weather",
                 "temp", "atemp", "humidity", "windspeed"]
    COMBOS = {
        "기본 (year·hour·weekday)": ["year", "hour", "weekday"],
        "+ day": ["year", "hour", "weekday", "day"],
        "+ month": ["year", "hour", "weekday", "month"],
        "+ month + day": ["year", "hour", "weekday", "month", "day"],
    }
    SEEDS = [0, 1, 2]
    KINDS = ["random", "day_split", "group_day"]

    def split_iter(df, kind, seed):
        _idx = np.arange(df.height)
        if kind == "day_split":
            _d = df["day"].to_numpy()
            yield _idx[_d <= 14], _idx[_d >= 15]
        elif kind == "random":
            _rng = np.random.default_rng(seed)
            _va = _rng.random(df.height) < 5 / 19
            yield _idx[~_va], _idx[_va]
        else:
            for _a, _b in GroupKFold(n_splits=5).split(_idx, groups=df["day"].to_numpy()):
                yield _a, _b

    def rmsle(y, p):
        _p = np.clip(np.asarray(p, dtype=float), 0, None)
        return float(np.sqrt(np.mean((np.log1p(_p) - np.log1p(np.asarray(y, dtype=float))) ** 2)))

    print("train/test 의 day 값 교집합:",
          sorted(set(train["day"].unique()) & set(test["day"].unique())))
    print("train/test 의 month 값 교집합:",
          sorted(set(train["month"].unique()) & set(test["month"].unique())))
    return (BASE_COLS, COMBOS, KINDS, SEEDS, project_dir, rmsle, split_iter,
            test, train)


@app.cell
def _(RandomForestRegressor, np):
    def fit_predict(tr, te, cols, seed):
        """타깃은 03 에서 고른 log1p 고정. y 를 명시적으로 float64 로 둔다 (아래 주의 참고)."""
        _m = RandomForestRegressor(n_jobs=-1, random_state=seed)
        _m.fit(tr.select(cols).to_numpy(), np.log1p(tr["count"].to_numpy().astype(np.float64)))
        return np.clip(np.expm1(_m.predict(te.select(cols).to_numpy())), 0, None)

    return (fit_predict,)


@app.cell
def _(mo):
    mo.md("""
    > **주의 — `count` 의 정수 폭이 점수를 바꾼다.**
    > `np.log1p(Int16 배열)` 은 numpy 타입 승격 규칙에 따라 **float32** 를 돌려준다
    > (Int64 면 float64). 타깃 정밀도가 달라지면 RF 트리가 미세하게 갈려
    > 같은 시드에서도 RMSLE 가 0.0004 쯤 움직인다. 시드 폭(0.001)보다 작지만,
    > **"같은 코드인데 숫자가 다르다"의 원인**이 되므로 `.astype(np.float64)` 를 박아둔다.
    """)
    return


@app.cell
def _(BASE_COLS, COMBOS, KINDS, SEEDS, fit_predict, np, pl, rmsle, split_iter, train):
    _rows = []
    for _name, _dt in COMBOS.items():
        _cols = BASE_COLS + _dt
        for _kind in KINDS:
            _s = []
            for _seed in SEEDS:
                _oof = np.full(train.height, np.nan)
                for _tr_i, _va_i in split_iter(train, _kind, _seed):
                    _oof[_va_i] = fit_predict(train[_tr_i], train[_va_i], _cols, _seed)
                _m = ~np.isnan(_oof)
                _s.append(rmsle(train["count"].to_numpy()[_m], _oof[_m]))
            _rows.append({"조합": _name, "validation": _kind,
                          "rmsle": round(float(np.mean(_s)), 5),
                          "seed_sd": round(float(np.std(_s)), 5)})
    combo_long = pl.DataFrame(_rows)
    combo_scores = combo_long.pivot("validation", index="조합", values="rmsle")
    _base = combo_scores.filter(pl.col("조합") == "기본 (year·hour·weekday)").row(0, named=True)
    combo_delta = combo_scores.with_columns(
        [(pl.col(_k) - _base[_k]).round(5).alias(f"Δ {_k}") for _k in KINDS])
    print(combo_delta)
    combo_delta
    return combo_delta, combo_long


@app.cell
def _(combo_long, pl, project_dir):
    from datetime import datetime as _dtm

    _now = _dtm.now().strftime("%Y-%m-%d %H:%M:%S")
    _key = {"기본 (year·hour·weekday)": "rf_orig", "+ day": "rf_orig_day",
            "+ month": "rf_orig_month", "+ month + day": "rf_orig_month_day"}
    _new = combo_long.select(
        pl.lit(_now).alias("time"), pl.lit("04_datetime_cols.py").alias("notebook"),
        pl.col("조합").replace_strict(_key).alias("model"), "validation", "rmsle")
    _path = project_dir / "eval" / "scores.csv"
    (pl.concat([pl.read_csv(_path), _new]) if _path.exists() else _new).write_csv(_path)
    print(f"→ {_path} (+{_new.height} 행)")
    return


@app.cell
def _(mo):
    mo.md("""
    ## 제출 CSV — 판정은 LB 로만 난다

    세 검증 체계가 전부 train 안에 있고, train 에는 20일 이후가 없다.
    **`day`·`month` 의 위험은 train 안에서 측정할 수 없을 가능성이 높다.**
    그래서 기본·`+day`·`+month` 세 벌을 전부 CSV 로 남긴다.
    """)
    return


@app.cell
def _(BASE_COLS, COMBOS, fit_predict, pl, project_dir, test, train):
    _outs = {"exp02_rf_base.csv": "기본 (year·hour·weekday)",
             "exp03_rf_day.csv": "+ day",
             "exp04_rf_month.csv": "+ month"}
    preds = {}
    for _file, _combo in _outs.items():
        _p = fit_predict(train, test, BASE_COLS + COMBOS[_combo], seed=42)
        assert _p.mean() > train["count"].mean() * 0.3, "expm1 복원 누락 의심"
        preds[_file] = _p
        pl.DataFrame({"datetime": test["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                      "count": _p}).write_csv(project_dir / "submissions" / _file)
        print(f"→ submissions/{_file} (평균 {_p.mean():.2f})")
    return (preds,)


@app.cell
def _(np, preds):
    import itertools as _it

    print("제출본끼리의 RMSLE 거리 (얼마나 다른 예측인가):")
    for _a, _b in _it.combinations(preds, 2):
        _d = np.log1p(preds[_a]) - np.log1p(preds[_b])
        print(f"  {_a:22s} ↔ {_b:22s} {np.sqrt(np.mean(_d ** 2)):.5f}")
    return


@app.cell
def _(combo_delta, mo):
    _r = {r["조합"]: r for r in combo_delta.iter_rows(named=True)}

    def _c(name, kind):
        return f'{_r[name][kind]:.5f}'

    def _d(name, kind):
        _v = _r[name][f"Δ {kind}"]
        return "기준" if name.startswith("기본") else f"{_v:+.4f}".replace("-", "−")

    mo.md(f"""
    ### 읽기

    | 조합 | random | Δ | day_split | Δ | group_day | Δ |
    |---|---:|---:|---:|---:|---:|---:|
    | 기본 | {_c("기본 (year·hour·weekday)","random")} | 기준 | {_c("기본 (year·hour·weekday)","day_split")} | 기준 | {_c("기본 (year·hour·weekday)","group_day")} | 기준 |
    | + day | {_c("+ day","random")} | {_d("+ day","random")} | {_c("+ day","day_split")} | {_d("+ day","day_split")} | {_c("+ day","group_day")} | {_d("+ day","group_day")} |
    | + month | {_c("+ month","random")} | {_d("+ month","random")} | {_c("+ month","day_split")} | {_d("+ month","day_split")} | {_c("+ month","group_day")} | {_d("+ month","group_day")} |
    | + month + day | {_c("+ month + day","random")} | {_d("+ month + day","random")} | {_c("+ month + day","day_split")} | {_d("+ month + day","day_split")} | {_c("+ month + day","group_day")} | {_d("+ month + day","group_day")} |

    **세 검증 체계가 입을 모아 "`month` 를 넣어라"고 말한다.** `day` 는 셋 다 "영향 없음"이다.

    `group_day` 는 하루 24시간을 통째로 들어내는 분할이라 "날짜를 못 본다"는 조건은 가장 세게 걸지만,
    그래도 **검증일이 1–19일 안에 있다.** test 가 있는 20–말일과의 거리는 어떤 체계로도 만들 수 없다.

    → 이 네 줄은 LB 와 맞춰 봐야 의미가 생긴다. `README.md` 실험 로그에서 이어 본다.
    """)
    return


if __name__ == "__main__":
    app.run()
