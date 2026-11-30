import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Mercedes | Make Parquet")


@app.cell
def _():
    import marimo as mo
    import polars as pl

    return mo, pl


@app.cell
def _(mo):
    mo.md("""
    # Mercedes: CSV → parquet

    `data/raw/*.csv`를 읽어 열마다 dtype·min·max·고유값 수·null을 진단하고,
    대회에 맞는 형으로 바꿔 `data/*.parquet`로 저장합니다.

    이 대회의 형 결정 포인트는 **범주형 8개(`X0`~`X8`)** 입니다.
    `pl.Enum` 의 레벨 목록은 **train·test 합집합**으로 만듭니다 —
    test 에만 나오는 레벨이 있으면 train 기준 Enum 은 그 값을 null 로 만들어
    조용히 데이터를 잃습니다.
    """)
    return


@app.cell
def _(mo, pl):
    data_dir = mo.notebook_dir().parent / "data"
    raw_dir = data_dir / "raw"
    raw = {p.stem: pl.read_csv(p) for p in sorted(raw_dir.glob("*.csv"))}
    {name: df.shape for name, df in raw.items()}
    return data_dir, raw, raw_dir


@app.cell
def _(pl):
    UINT = [(pl.UInt8, 2**8 - 1), (pl.UInt16, 2**16 - 1), (pl.UInt32, 2**32 - 1)]
    INT = [(pl.Int8, 2**7 - 1), (pl.Int16, 2**15 - 1), (pl.Int32, 2**31 - 1)]

    def propose(s: pl.Series):
        """가장 작은 무손실 형을 제안한다. float·null 처리는 대회별로 판단."""
        if s.dtype == pl.String:
            return pl.Categorical if s.n_unique() / len(s) < 0.5 else pl.String
        if not s.dtype.is_integer():
            return s.dtype
        lo, hi = s.min(), s.max()
        for dtype, top in UINT if lo >= 0 else INT:
            if max(hi, -lo - 1) <= top:
                return dtype
        return pl.Int64

    def diagnose(df: pl.DataFrame) -> pl.DataFrame:
        rows = []
        for c in df.columns:
            s = df[c]
            numeric = s.dtype.is_numeric()
            rows.append({
                "column": c,
                "dtype": str(s.dtype),
                "min": str(s.min()) if numeric else "",
                "max": str(s.max()) if numeric else "",
                "n_unique": s.n_unique(),
                "nulls": s.null_count(),
                "proposed": str(propose(s.drop_nulls())),
            })
        return pl.DataFrame(rows)

    return diagnose, propose


@app.cell
def _(mo):
    mo.md("""## 열 진단""")
    return


@app.cell
def _(diagnose, mo, raw):
    mo.ui.tabs({name: mo.ui.table(diagnose(df), page_size=20) for name, df in raw.items()})
    return


@app.cell
def _(mo):
    mo.md("""
    ## 열 역할 분류

    `X7`, `X9` 처럼 번호가 비어 있어 **이름으로 순서를 가정하면 안 됩니다.**
    실제 dtype 으로 나눕니다.
    """)
    return


@app.cell
def _(pl, raw):
    train_raw, test_raw, sample_raw = raw["train"], raw["test"], raw["sample_submission"]

    CAT = [c for c in test_raw.columns if test_raw[c].dtype == pl.String]
    BIN = [c for c in test_raw.columns if c != "ID" and c not in CAT]

    roles = {
        "범주형": CAT,
        "이진/수치": f"{len(BIN)}개 ({BIN[0]} ~ {BIN[-1]})",
        "이진이 아닌 열": [c for c in BIN if sorted(test_raw[c].unique().to_list()) not in ([0], [1], [0, 1])],
    }
    roles
    return BIN, CAT, sample_raw, test_raw, train_raw


@app.cell
def _(mo):
    mo.md("""
    ## 범주형 레벨 — train/test 어느 한쪽에만 있는 값

    여기서 나오는 값은 인코딩 선택(label/one-hot/target)에 바로 영향을 줍니다.
    """)
    return


@app.cell
def _(CAT, pl, test_raw, train_raw):
    lvl_rows = []
    for _c in CAT:
        _tr = set(train_raw[_c].unique().to_list())
        _te = set(test_raw[_c].unique().to_list())
        lvl_rows.append({
            "column": _c,
            "train_levels": len(_tr),
            "test_levels": len(_te),
            "union": len(_tr | _te),
            "train_only": ",".join(sorted(_tr - _te)) or "-",
            "test_only": ",".join(sorted(_te - _tr)) or "-",
        })
    levels = pl.DataFrame(lvl_rows)
    levels
    return (levels,)


@app.cell
def _(mo):
    mo.md("""
    ## 형 결정

    - `ID`: train·test 합친 범위 → 제안 형
    - `X0`~`X8`: `pl.Enum`, 레벨은 **train∪test 정렬 목록**
    - 나머지: 0/1 → `UInt8`
    - `y`: 타깃(초). R² 계산은 float64 로 하되 저장은 `Float32`
    """)
    return


@app.cell
def _(BIN, CAT, pl, propose, sample_raw, test_raw, train_raw):
    both_id = pl.concat([train_raw.select("ID"), test_raw.select("ID")])
    id_dtype = propose(both_id["ID"])

    enums = {
        c: pl.Enum(sorted(set(train_raw[c].unique().to_list()) | set(test_raw[c].unique().to_list())))
        for c in CAT
    }
    schema = {"ID": id_dtype, **enums, **{c: pl.UInt8 for c in BIN}}

    train = train_raw.cast({**schema, "y": pl.Float32})
    test = test_raw.cast(schema)
    sample = sample_raw.cast({"ID": id_dtype, "y": pl.Float32})

    assert train.null_count().sum_horizontal().item() == 0, "train 캐스팅 중 null 발생"
    assert test.null_count().sum_horizontal().item() == 0, "test 캐스팅 중 null 발생"
    {"id_dtype": str(id_dtype), "enum_cols": len(enums), "uint8_cols": len(BIN)}
    return sample, test, train


@app.cell
def _(mo):
    mo.md("""## 저장과 대조""")
    return


@app.cell
def _(data_dir, pl, raw, raw_dir, sample, test, train):
    out = {"train": train, "test": test, "sample_submission": sample}
    report = []
    for _name, _df in out.items():
        _path = data_dir / f"{_name}.parquet"
        _df.write_parquet(_path)
        _back = pl.read_parquet(_path)
        assert _back.shape == raw[_name].shape, _name
        assert _back.equals(_df), _name
        report.append({
            "file": _path.name,
            "rows": _back.height,
            "cols": _back.width,
            "csv_MB": round((raw_dir / f"{_name}.csv").stat().st_size / 2**20, 2),
            "parquet_MB": round(_path.stat().st_size / 2**20, 2),
            "mem_MB_before": round(raw[_name].estimated_size("mb"), 2),
            "mem_MB_after": round(_back.estimated_size("mb"), 2),
        })
    pl.DataFrame(report)
    return


@app.cell
def _(levels, mo):
    mo.md(f"""
    ## 그래서 무엇을 바꾸는가

    - 범주형 레벨 합집합 기준으로 Enum 을 만들었으므로, 어떤 인코딩을 쓰든
      **train 에 없는 test 레벨이 null 로 샐 위험은 제거됨**
    - 다만 train 에 없는 레벨은 **학습 신호가 0** 이다. target encoding 을 쓸 경우
      이 레벨들의 fallback(전체 평균 등)을 명시해야 한다 → 아래 표의 `test_only` 열
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
