import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="Mercedes | XGB baseline")


@app.cell
def _():
    from datetime import datetime

    import marimo as mo
    import pandas as pd
    from lightgbm import LGBMRegressor
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from xgboost import XGBRegressor

    return (
        LGBMRegressor,
        LabelEncoder,
        XGBRegressor,
        datetime,
        mo,
        pd,
        r2_score,
        train_test_split,
    )


@app.cell
def _(mo):
    mo.md("""
    # Mercedes-Benz Greener Manufacturing: 기본값 XGB

    https://www.kaggle.com/competitions/mercedes-benz-greener-manufacturing

    `tmp/01 Train - XGB.ipynb`(Colab)의 기본값 XGB 부분입니다. 원본 Kaggle 결과: 3000/3831등 정도.

    원본에 더한 것: 80/20 holdout R²(대회 평가 지표)를 `eval/scores.csv`에 덧붙이고,
    아래 「LGBM 점수 안나올 수」 노트를 LGBM 기본값과 나란히 돌려 숫자로 확인합니다.
    제출 CSV는 전체 train으로 학습한 XGB로 `submissions/02_baseline.csv`에 씁니다.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 학습 사항

    ### 1. 트리 성장 방식(tree growth policy): level-wise vs leaf-wise

    | | XGBoost 기본값 | LightGBM 기본값 |
    | --- | --- | --- |
    | 성장 방식 | **level-wise**(depth-wise, `grow_policy="depthwise"`): 같은 depth 의 노드를 모두 split 한 뒤 다음 depth 로 내려간다 | **leaf-wise**(best-first): 지금 있는 leaf 가운데 split gain(loss 감소량)이 가장 큰 leaf 하나만 split 한다 |
    | 트리 모양 | 균형(balanced) 트리 | 비대칭 트리 — 한 branch 만 계속 깊어질 수 있다 |
    | 크기 제한 | `max_depth=6` | `num_leaves=31` (`max_depth=-1` 은 depth 무제한) |
    | 장점 | gain 이 작은 노드까지 고르게 split 해 안정적 | 같은 leaf 개수로 loss 를 더 빨리 줄인다 |
    | 위험 | gain 이 낮은 split 에도 계산을 쓴다 | 샘플이 적으면 일부 영역의 leaf 만 잘게 나눠 과적합하기 쉽다 → `num_leaves` 를 줄이거나 `min_child_samples`(기본 20)를 키워 막는다 |

    - 분기점 후보를 찾는 방법은 둘 다 기본값이 히스토그램(`hist`, feature 값을 bin 으로 묶음)이다. 둘의 차이는 **어느 노드를 먼저 split 하느냐**다.

    ### 2. 주장은 CV 숫자로 확인한다

    - 「행 수에 비해 feature 가 많으면 leaf-wise 가 과적합한다」는 일반론이다. 이 데이터(train 약 4천 행 · feature 약 380개)에서 기본값끼리 비교하면 **LGBM 이 더 높다**(5-fold R² 0.544 vs XGB 0.468, 아래 판 비교 표).
    - holdout 한 번의 점수 차이는 5-fold 표준편차(약 0.05)보다 작아 순위가 흔들린다. 모델 비교는 k-fold CV 평균으로 한다.

    ### 3. 그 밖

    - train·test 를 합친 뒤 `LabelEncoder` 를 적용한다 — test 에만 있는 category 가 나와도 같은 번호 체계로 인코딩된다.
    - 기본값 baseline 을 먼저 세우고 점수를 `eval/scores.csv` 에 남긴다. 튜닝(`03_xgb_tuning.py`)은 이 점수를 기준으로 비교한다.
    """)
    return


@app.cell
def _(mo, pd):
    project_dir = mo.notebook_dir().parent
    path = project_dir / "data" / "raw"
    raw_train = pd.read_csv(path / "train.csv")
    raw_test = pd.read_csv(path / "test.csv")
    train_size = len(raw_train)
    df = pd.concat([raw_train, raw_test])
    df = df.reset_index(drop=True)
    df
    return df, path, project_dir, train_size


@app.cell
def _(mo):
    mo.md("""
    ## Feature Engineering

    ### Int Encoding
    """)
    return


@app.cell
def _(LabelEncoder, df):
    le = LabelEncoder()
    cat_cols = ['X0', 'X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X8']
    for i in cat_cols:
        df[i] = le.fit_transform(list(df[i]))  # 결측치도 하나의 카테고리로 인식
    return


@app.cell
def _(mo):
    mo.md("""
    ## Model

    ### Input

    ID 컬럼도 입력에 넣습니다(`01_eda.py`의 「ID 컬럼 사용」: train·test ID 가 섞여 있어 ID 가 의미 있을 수 있다).
    """)
    return


@app.cell
def _(df):
    df.columns
    return


@app.cell
def _(df):
    df.columns[2:]
    return


@app.cell
def _(df, train_size):
    X_cols = ['ID'] + list(df.columns[2:])
    y_col = 'y'

    train_X = df.iloc[:train_size][X_cols]
    train_y = df.iloc[:train_size][y_col]
    test_X = df.iloc[train_size:][X_cols]
    return test_X, train_X, train_y


@app.cell
def _(mo):
    mo.md("""
    ## LGBM 점수 안나올 수

    facebook 도 이런 데이터 비슷
    lgbm 취약
    컬럼 개수 비해 데이터 개수 취약
    컬럼당 데이터 개수 적으면 lgbm  overfittin 위험 커

    https://lsjsj92.tistory.com/548

    xgboost level-wise(depth-wise): 같은 depth 의 노드를 모두 split 하며 균형 트리로 학습
    (바로잡음: 「모든 경우의 수 고려」가 아니다 — 분기점 후보는 둘 다 기본값 `hist` 로 bin 단위만 본다)

    lgbm leaf-wise: split gain 이 가장 큰 leaf 부터 split — 한 depth 가 다 채워지지 않아도 학습이 진행된다

    - info gain 이 크다고 본 leaf 를 계속 split 한다
    - (같은 leaf 수로 loss 를 빨리 줄이는 데는 좋을 수 있어)
    - 특정 부분에 과적합 가능
    - 한 branch 만 계속 깊어질 수
    - (바로잡음: 「전체 데이터 다 안 봐서」는 leaf-wise 가 아니라 GOSS 샘플링 이야기 — 기본값 `boosting="gbdt"` 에서는 쓰지 않는다)
    - (바로잡음: train 데이터 분포(1 - 19일)와 test 데이터 분포(20 - 31일)가 다를 때 나빠지는 것은 leaf-wise 만이 아니라 모든 모델의 문제다 — leaf-wise 는 train 에 더 꼭 맞추기 쉬워 그 영향이 클 수 있을 뿐)

    아래에서 XGB 기본값과 LGBM 기본값의 holdout R²(높을수록 좋음)를 비교합니다.
    """)
    return


@app.cell
def _(
    LGBMRegressor,
    XGBRegressor,
    datetime,
    mo,
    pd,
    project_dir,
    r2_score,
    train_X,
    train_test_split,
    train_y,
):
    _X_tr, _X_va, _y_tr, _y_va = train_test_split(
        train_X, train_y, test_size=0.2, random_state=24)
    _models = {
        "xgb": lambda: XGBRegressor(random_state=24),
        "lgbm": lambda: LGBMRegressor(random_state=24, verbose=-1),
    }
    _now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _rows = []
    for _name, _make in _models.items():
        _m = _make().fit(_X_tr, _y_tr)
        _r2 = r2_score(_y_va, _m.predict(_X_va))
        print(f"{_name}: holdout R2 {_r2:.5f}")
        _rows.append({"time": _now, "notebook": "14_baseline_holdout.py", "model": _name,
                      "holdout_r2": round(_r2, 5)})
    holdout = pd.DataFrame(_rows)

    _eval_path = project_dir / "eval" / "holdout_scores.csv"
    _all = pd.concat([pd.read_csv(_eval_path), holdout]) if _eval_path.exists() else holdout
    _all.to_csv(_eval_path, index=False)
    mo.vstack([mo.md("holdout R² (높을수록 좋음)"), holdout])
    return


@app.cell
def _(mo):
    mo.md("""
    ### 2026년 12월 기준 코멘트 (판 비교)

    원본은 2024년 Colab(xgboost 2.0.x — 출력의 `device`·`multi_strategy` 인자로 판단)에서 돌았습니다.
    `scripts/compare_versions.py`로 같은 코드를 두 환경에서 돌렸습니다(80/20 holdout 한 번 + 5-fold CV 평균).

    | 모델 | 2024 판 (xgb 2.0.3 · lgbm 4.1.0) | 2026-12 판 (xgb 3.4.1 · lgbm 4.7.0) |
    | --- | ---: | ---: |
    | XGB 기본값 holdout / 5-fold | 0.44617 / 0.48237 | 0.42706 / 0.46768 |
    | LGBM 기본값 holdout / 5-fold | 0.47231 / 0.54378 | 0.47231 / 0.54378 |

    - **LGBM은 판이 바뀌어도 값이 똑같습니다.**
    - **XGB 기본값은 2026 판이 조금 낮습니다**(5-fold −0.015). 기본 옵션 값(eta 0.3 · max_depth 6 · hist · max_bin 256 · base_score)은 두 판이 같았으니 내부 구현 차이로 보이며, 원인은 확인하지 않았습니다.
    - **「LGBM 점수 안나올 수」는 기본값끼리 비교하면 어느 판에서도 맞지 않습니다** — LGBM 기본값이 XGB 기본값보다 높습니다.
      다만 튜닝한 XGB(`03_xgb_tuning.py` 마지막 단계, 5-fold 0.574)는 LGBM 기본값(0.544)보다 높습니다.
      노트의 주장은 「XGB를 이 노트 방식으로 튜닝하면 LGBM 기본값보다 낫다」 정도로 읽는 것이 안전합니다(LGBM은 튜닝하지 않았음).
    - holdout 한 번은 5-fold 표준편차(약 0.05)보다 차이가 작아 순위가 흔들립니다. 비교는 5-fold 쪽을 봅니다.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Train

    전체 train 으로 기본값 XGB 를 학습해 test 를 예측합니다.
    """)
    return


@app.cell
def _(XGBRegressor, train_X, train_y):
    # model training
    xgb = XGBRegressor()
    xgb.fit(train_X, train_y)
    return (xgb,)


@app.cell
def _(test_X, xgb):
    pred_y = xgb.predict(test_X)
    pred_y
    return (pred_y,)


@app.cell
def _(path, pd, pred_y, project_dir):
    # output
    sub = pd.read_csv(path / "sample_submission.csv")
    sub['y'] = pred_y
    sub_path = project_dir / "submissions" / "14_baseline_holdout.csv"
    sub.to_csv(sub_path, index=False)
    print(f"→ {sub_path}")
    sub
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
