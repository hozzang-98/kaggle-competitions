import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="Mercedes | EDA (pandas·holdout 계열)")


@app.cell
def _():
    import os

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    return mo, os, pd, plt


@app.cell
def _(mo):
    mo.md("""
    # Mercedes-Benz Greener Manufacturing: 데이터 살펴보기

    https://www.kaggle.com/competitions/mercedes-benz-greener-manufacturing

    `tmp/01 Train - XGB.ipynb`(Colab)의 데이터 부분을 marimo로 옮겼습니다.
    이 대회는 **`.csv.zip`을 풀지 않고 pandas로 바로 읽는 예제**라 parquet 변환이 없습니다.
    """)
    return


@app.cell
def _(mo, os):
    project_dir = mo.notebook_dir().parent
    path = project_dir / "data" / "raw"
    os.listdir(path)
    return (path,)


@app.cell
def _(mo):
    mo.md("""
    ## 데이터
    """)
    return


@app.cell
def _(mo, path, pd):
    raw_train = pd.read_csv(path / "train.csv")
    raw_test = pd.read_csv(path / "test.csv")
    mo.vstack([raw_train, raw_test])
    return raw_test, raw_train


@app.cell
def _(raw_test, raw_train):
    train_size = len(raw_train)
    test_size = len(raw_test)

    print(f"train size: {train_size:,}")
    print(f"test  size: {test_size:,}")
    return


@app.cell
def _(pd, raw_test, raw_train):
    df = pd.concat([raw_train, raw_test])
    df = df.reset_index(drop=True)
    df
    return (df,)


@app.cell
def _(mo):
    mo.md("""
    ## 열 형

    X1~8 은 문자, 나머지는 숫자.
    """)
    return


@app.cell
def _(df):
    df.columns[df.dtypes == object]
    return


@app.cell
def _(df):
    df[df.columns[df.dtypes == object]].nunique()
    return


@app.cell
def _(mo):
    mo.md("""
    ## Imputation

    결측 확인. `y`만 비어 있습니다 — test 행(4,209개)에 `y`가 없어서입니다.
    """)
    return


@app.cell
def _(df):
    df[df.columns[df.isnull().any()]].isnull().sum()
    return


@app.cell
def _(mo):
    mo.md("""
    ## ID 컬럼 사용

    어떻게 하면 y값 줄일수 있을까

    ```python
    df = df.drop(['ID', 'y'], axis=1)
    ```

    ID 컬럼 안지워

    - 주최측에서 실수해서 ID 의미 있을 때 있어
    - y값에 영향주는 컬럼
    - ID 순서에 따라 영향 줘
    - ID 컬럼 변수 중요도 높게 나와

    tr 아이디, test 아이디 겹쳐 있는 특징이 있다

    ```
    tr   0           6 7
    test   1 2 3 4 5
    ```

    보통

    ```
    tr 아이디  1~1000
    test 아이디  1001~ 2000
    ```

    안겹쳐

    X1~8 문자, 나머지 숫자

    아래 셀에서 실제 데이터로 확인합니다.
    """)
    return


@app.cell
def _(raw_test, raw_train):
    print("train ID:", raw_train["ID"].head(10).tolist(), "…", raw_train["ID"].max())
    print("test  ID:", raw_test["ID"].head(10).tolist(), "…", raw_test["ID"].max())
    print("겹치는 ID 수:", len(set(raw_train["ID"]) & set(raw_test["ID"])))
    return


@app.cell
def _(plt, raw_test, raw_train):
    _fig, _ax = plt.subplots(1, 2, figsize=(15, 4))
    _ax[0].hist([raw_train["ID"], raw_test["ID"]], bins=50, label=["train", "test"])
    _ax[0].set_title("ID: train / test interleaved")
    _ax[0].legend()
    _ax[1].scatter(raw_train["ID"], raw_train["y"], s=3, alpha=0.5)
    _ax[1].set_title("ID vs y")
    _ax[1].set_xlabel("ID")
    _ax[1].set_ylabel("y")
    _fig
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
