import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Bike | make parquet")


@app.cell
def _():
    import marimo as mo
    import polars as pl

    return mo, pl


@app.cell
def _(mo):
    mo.md("""
    # 원본 CSV → parquet

    캐글 원본은 `data/raw/*.csv` (파일명이 camelCase `sampleSubmission.csv` 다).
    여기서 하는 일은 **타입 지정뿐**이다. 피처 생성은 하지 않는다.

    - `datetime` 은 문자열 → `pl.Datetime`
    - `season` / `weather` 는 숫자로 들어있지만 **순서 없는 범주**다 → 원본 Int 를 유지하되
      의미를 주석으로 남기고, 범주 취급 여부는 베이스라인에서 결정한다
    - `casual` / `registered` / `count` 는 train 에만 있다 (test 에 없음 → 피처 불가)
    """)
    return


@app.cell
def _(mo, pl):
    raw = mo.notebook_dir().parent / "data" / "raw"
    data = mo.notebook_dir().parent / "data"

    schema_overrides = {
        "season": pl.Int8,
        "holiday": pl.Int8,
        "workingday": pl.Int8,
        "weather": pl.Int8,
        "humidity": pl.Int16,
    }

    train = pl.read_csv(raw / "train.csv", schema_overrides=schema_overrides, try_parse_dates=True)
    test = pl.read_csv(raw / "test.csv", schema_overrides=schema_overrides, try_parse_dates=True)
    sample = pl.read_csv(raw / "sampleSubmission.csv", try_parse_dates=True)

    train.write_parquet(data / "train.parquet")
    test.write_parquet(data / "test.parquet")
    sample.write_parquet(data / "sample_submission.parquet")

    print("train", train.shape, "| test", test.shape, "| sample", sample.shape)
    print()
    print(train.schema)
    print()
    print(test.schema)
    return sample, test, train


@app.cell
def _(sample, test, train):
    # datetime 파싱 검증 — 문자열로 남아있으면 이후 전부 깨진다
    import polars as _pl

    assert train["datetime"].dtype == _pl.Datetime, train["datetime"].dtype
    assert test["datetime"].dtype == _pl.Datetime, test["datetime"].dtype
    assert sample["datetime"].dtype == _pl.Datetime, sample["datetime"].dtype

    # 제출 포맷: sample 의 datetime 과 test 의 datetime 이 같은 순서로 같아야 한다
    assert sample["datetime"].to_list() == test["datetime"].to_list()
    print("datetime 파싱 OK / sample == test 순서 일치 OK")
    print("sample 컬럼:", sample.columns, "| count 유일값:", sample["count"].unique().to_list())
    return


if __name__ == "__main__":
    app.run()
