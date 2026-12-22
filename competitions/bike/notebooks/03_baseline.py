import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Bike | 베이스라인과 타깃 변환")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import polars as pl
    from sklearn.ensemble import RandomForestRegressor

    return RandomForestRegressor, mo, np, pl


@app.cell
def _(mo):
    mo.md("""
    # 베이스라인 — 기준선 · 타깃 변환 · 검증 체계

    세 가지를 **한 번에** 깐다. 나중에 따로 재면 비교할 수 없기 때문이다.

    1. **모델 없는 기준선** — `hour × workingday` 로그평균 표.
       [[Mercedes]] 교훈 3: 기준선이 있어야 CV−LB 갭의 원인을 모델/대회로 가를 수 있다
    2. **타깃 변환 4종** — `raw` / `sqrt` / `log` / `log1p`.
       RMSLE 가 log 공간 지표라 `log1p` 가 정석이라고들 하는데,
       **`sqrt` 를 대조군으로 넣어** "분포를 편 효과"와 "손실을 지표에 맞춘 효과"를 가른다
    3. **검증 체계 3종** — 랜덤 / 월내 날짜분할 / GroupKFold(day).
       `02_eda.py` 에서 train 1–19 · test 20–말일을 확인했으므로 랜덤 분할은 쓸 수 없다.
       다만 **어느 대안이 LB 를 반영하는지는 제출로만 가려진다** — 여기서는 숫자만 만들어 둔다

    모델은 **RandomForest 기본값** 하나로 고정한다. 이 노트북에서 재는 것은 모델이 아니라
    **위 세 축**이고, 모델까지 같이 움직이면 무엇이 효과인지 알 수 없다.

    OOF 는 처음부터 `oof/` 에 저장한다 ([[Mercedes]] 교훈 6 — 재학습 없이 블렌딩·시드곡선에 재활용).
    """)
    return


@app.cell
def _(mo, pl):
    project_dir = mo.notebook_dir().parent
    data_dir = project_dir / "data"

    def add_cols(df):
        _d = pl.col("datetime").dt
        return df.with_columns(
            year=_d.year(), month=_d.month(), day=_d.day(), hour=_d.hour(),
            weekday=_d.weekday() - 1,  # 월=0 (pandas 관례)
        )

    train = add_cols(pl.read_parquet(data_dir / "train.parquet"))
    test = add_cols(pl.read_parquet(data_dir / "test.parquet"))

    # day·month 는 train/test 를 가른 축과 겹친다 → 04 에서 따로 판정한다. 여기서는 제외
    BASE_COLS = ["season", "holiday", "workingday", "weather",
                 "temp", "atemp", "humidity", "windspeed"]
    DATE_COLS = ["year", "hour", "weekday"]
    X_COLS = BASE_COLS + DATE_COLS

    print("train", train.shape, "| test", test.shape)
    print("피처", len(X_COLS), "개:", X_COLS)
    return X_COLS, project_dir, test, train


@app.cell
def _(np, pl):
    def rmsle(y, p):
        """예측은 0 으로 clip 한다 (RMSLE 는 음수를 받지 못한다)."""
        _p = np.clip(np.asarray(p, dtype=float), 0, None)
        return float(np.sqrt(np.mean((np.log1p(_p) - np.log1p(np.asarray(y, dtype=float))) ** 2)))

    def guard_restored(pred, ref_mean):
        """expm1 복원 누락 가드. log 공간 값을 그대로 내면 평균이 한 자릿수가 된다."""
        _m = float(np.mean(pred))
        assert _m > ref_mean * 0.3, f"예측 평균 {_m:.2f} 가 train 평균 {ref_mean:.2f} 대비 너무 작다 — expm1 복원을 빠뜨렸나?"
        return pred

    def group_logmean(tr, te, keys):
        """모델 없는 기준선: 키별 log1p 평균 → expm1. 못 본 조합은 전체 로그평균으로."""
        _g = (tr.with_columns(_ly=(pl.col("count") + 1).log())
              .group_by(keys).agg(pl.col("_ly").mean().alias("_m")))
        _fallback = float((tr["count"] + 1).log().mean())
        return (te.join(_g, on=keys, how="left")["_m"].fill_null(_fallback).exp() - 1).to_numpy()

    return group_logmean, guard_restored, rmsle


@app.cell
def _(mo):
    mo.md("""
    ## 1. 검증 체계 3종

    | 이름 | 나누는 법 | 무엇을 흉내 내나 |
    |---|---|---|
    | `random` | 무작위 5/19 | **아무것도.** 인접 시각이 양쪽에 갈려 사실상 정답을 본다 |
    | `day_split` | day 1–14 학습 → 15–19 검증 | "학습 때 못 본 날짜" — 다만 검증일이 학습일 **바로 옆**이다 |
    | `group_day` | GroupKFold(5), 묶음 = day | 하루 24시간이 통째로 검증 쪽. 날짜를 5등분해 전 구간을 쓴다 |

    셋 다 **test(매월 20–말일)와의 거리는 흉내 내지 못한다.** train 에 20일 이후가 없기 때문이다.
    이 한계가 04 에서 실제로 드러난다.
    """)
    return


@app.cell
def _(np, pl):
    from sklearn.model_selection import GroupKFold

    def split_iter(df, kind, seed):
        """(학습 인덱스, 검증 인덱스) 를 내놓는다. day_split·random 은 1겹, group_day 는 5겹."""
        _n = df.height
        _idx = np.arange(_n)
        if kind == "day_split":
            _d = df["day"].to_numpy()
            yield _idx[_d <= 14], _idx[_d >= 15]
        elif kind == "random":
            _rng = np.random.default_rng(seed)
            _va = _rng.random(_n) < 5 / 19
            yield _idx[~_va], _idx[_va]
        elif kind == "group_day":
            for _tr, _vaa in GroupKFold(n_splits=5).split(_idx, groups=df["day"].to_numpy()):
                yield _tr, _vaa
        else:
            raise ValueError(kind)

    KINDS = ["random", "day_split", "group_day"]
    _chk = {k: [(len(a), len(b)) for a, b in split_iter(pl.DataFrame({"day": np.arange(1, 20).repeat(24)}), k, 0)]
            for k in KINDS}
    print("분할 크기 점검 (day 1~19 × 24시간 = 456행 가정):")
    for _k, _v in _chk.items():
        print(f"  {_k:11s} {_v}")
    return KINDS, split_iter


@app.cell
def _(mo):
    mo.md("""## 2. 모델 없는 기준선 — 같은 검증 체계로 잰다""")
    return


@app.cell
def _(KINDS, group_logmean, pl, rmsle, split_iter, train):
    _rows = []
    for _keys in (["hour"], ["hour", "workingday"], ["hour", "weekday"], ["hour", "workingday", "season"]):
        for _kind in KINDS:
            _ys, _ps = [], []
            for _tr_i, _va_i in split_iter(train, _kind, 0):
                _tr, _va = train[_tr_i], train[_va_i]
                _ps.append(group_logmean(_tr, _va, _keys))
                _ys.append(_va["count"].to_numpy())
            import numpy as _np
            _rows.append({"baseline": " × ".join(_keys), "validation": _kind,
                          "rmsle": round(rmsle(_np.concatenate(_ys), _np.concatenate(_ps)), 5)})
    baseline_scores = pl.DataFrame(_rows).pivot("validation", index="baseline", values="rmsle")
    print(baseline_scores)
    baseline_scores
    return (baseline_scores,)


@app.cell
def _(mo):
    mo.md("""
    **읽기.** 모델이 전혀 없는 표인데 상수(1.419) 대비 절반 이하다.
    `hour × workingday` 가 가장 좋고, 키를 더 늘리면(`season` 추가) 검증 체계에 따라 갈린다 —
    그룹이 잘게 쪼개질수록 랜덤 분할에서만 좋아 보인다. **암기의 신호다.**

    이 중 `hour × workingday` 를 **exp00 기준선**으로 제출 후보에 둔다.
    """)
    return


@app.cell
def _(mo):
    mo.md("""## 3. 타깃 변환 4종 × 검증 3종""")
    return


@app.cell
def _(RandomForestRegressor, np):
    TARGETS = {
        "raw":   (lambda y: y, lambda p: p),
        "sqrt":  (np.sqrt, np.square),   # 분포만 편다 (대조군)
        "log":   (np.log, np.exp),       # count 최솟값이 1 이라 돈다
        "log1p": (np.log1p, np.expm1),   # RMSLE 정의와 같은 꼴
    }
    SEEDS = [0, 1, 2]

    def fit_predict(tr, te, cols, target, seed):
        _fwd, _inv = TARGETS[target]
        _m = RandomForestRegressor(n_jobs=-1, random_state=seed)
        _m.fit(tr.select(cols).to_numpy(), _fwd(tr["count"].to_numpy().astype(float)))
        return np.clip(_inv(_m.predict(te.select(cols).to_numpy())), 0, None)

    return SEEDS, TARGETS, fit_predict


@app.cell
def _(KINDS, SEEDS, TARGETS, X_COLS, fit_predict, np, pl, project_dir, rmsle, split_iter, train):
    _rows = []
    _oof_store = {}
    for _kind in KINDS:
        for _target in TARGETS:
            _per_seed = []
            for _seed in SEEDS:
                _oof = np.full(train.height, np.nan)
                for _tr_i, _va_i in split_iter(train, _kind, _seed):
                    _oof[_va_i] = fit_predict(train[_tr_i], train[_va_i], X_COLS, _target, _seed)
                _mask = ~np.isnan(_oof)
                _per_seed.append(rmsle(train["count"].to_numpy()[_mask], _oof[_mask]))
                _oof_store[f"{_kind}__{_target}__s{_seed}"] = _oof
            _rows.append({"validation": _kind, "target": _target,
                          "rmsle": round(float(np.mean(_per_seed)), 5),
                          "seed_min": round(min(_per_seed), 5), "seed_max": round(max(_per_seed), 5),
                          "seed_sd": round(float(np.std(_per_seed)), 5)})

    # OOF 는 재학습 없이 재활용하려고 전부 저장한다
    np.savez_compressed(project_dir / "oof" / "03_baseline_oof.npz", **_oof_store)
    target_scores = pl.DataFrame(_rows)
    print(target_scores)
    print(f"→ oof/03_baseline_oof.npz ({len(_oof_store)}개 배열)")
    target_scores
    return (target_scores,)


@app.cell
def _(baseline_scores, pl, project_dir, target_scores):
    from datetime import datetime as _dtm

    _now = _dtm.now().strftime("%Y-%m-%d %H:%M:%S")
    _a = target_scores.select(
        pl.lit(_now).alias("time"), pl.lit("03_baseline.py").alias("notebook"),
        ("rf_" + pl.col("target")).alias("model"), "validation", "rmsle")
    _b = (baseline_scores.unpivot(index="baseline", variable_name="validation", value_name="rmsle")
          .select(pl.lit(_now).alias("time"), pl.lit("03_baseline.py").alias("notebook"),
                  ("logmean_" + pl.col("baseline").str.replace_all(" × ", "_")).alias("model"),
                  "validation", "rmsle"))
    _new = pl.concat([_b, _a])
    _path = project_dir / "eval" / "scores.csv"
    (pl.concat([pl.read_csv(_path), _new]) if _path.exists() else _new).write_csv(_path)
    print(f"→ {_path} (+{_new.height} 행)")
    return


@app.cell
def _(mo, target_scores):
    def _g(kind, target):
        return target_scores.filter((target_scores["validation"] == kind)
                                    & (target_scores["target"] == target))["rmsle"].item()

    mo.md(f"""
    ### 읽기 — `log1p` 가 정석이라는 말은 절반만 맞다

    | target | random | day_split | group_day |
    |---|---:|---:|---:|
    | raw | {_g("random","raw"):.5f} | {_g("day_split","raw"):.5f} | {_g("group_day","raw"):.5f} |
    | **sqrt** (대조군) | {_g("random","sqrt"):.5f} | {_g("day_split","sqrt"):.5f} | {_g("group_day","sqrt"):.5f} |
    | log | {_g("random","log"):.5f} | {_g("day_split","log"):.5f} | {_g("group_day","log"):.5f} |
    | **log1p** | {_g("random","log1p"):.5f} | {_g("day_split","log1p"):.5f} | {_g("group_day","log1p"):.5f} |

    `sqrt` 대조군이 두 효과를 가른다.

    - **raw → sqrt** (분포만 폄): 어느 검증에서도 크게 좋아진다
    - **sqrt → log1p** (손실을 지표에 맞춤): **검증 체계에 따라 부호가 갈린다**

    즉 "RMSLE 니까 log1p" 라는 통념이 설명하는 몫은 생각보다 작고,
    **큰 count 가 손실을 지배하지 않게 편 것**이 이득의 대부분이다.
    `log` 와 `log1p` 차이는 0.001 안쪽이다 (count 최솟값이 1 이라 `np.log` 도 돈다).

    **판정 보류.** `sqrt` 가 날짜 기준 검증에서 `log1p` 를 이긴다면 제출해 볼 값이 있다.
    단 test 는 이 세 검증보다 더 먼 곳(월말)에 있으므로, 여기서 결론내지 않는다.
    """)
    return


@app.cell
def _(mo):
    mo.md("""## 4. 기준선 제출 CSV (exp00)""")
    return


@app.cell
def _(group_logmean, guard_restored, pl, project_dir, test, train):
    _pred = group_logmean(train, test, ["hour", "workingday"])
    guard_restored(_pred, float(train["count"].mean()))
    _sub = pl.DataFrame({
        "datetime": test["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S"),
        "count": _pred,
    })
    _path = project_dir / "submissions" / "exp00_logmean_hour_workingday.csv"
    _sub.write_csv(_path)
    print(f"→ {_path} (평균 {_pred.mean():.2f} / train 평균 {train['count'].mean():.2f})")
    _sub.head()
    return


if __name__ == "__main__":
    app.run()
