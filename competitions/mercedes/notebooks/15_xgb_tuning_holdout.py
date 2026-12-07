import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="Mercedes | XGB tuning")


@app.cell
def _():
    from datetime import datetime

    import marimo as mo
    import pandas as pd
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from xgboost import XGBRegressor

    return (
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
    # Mercedes-Benz Greener Manufacturing: XGB 튜닝

    https://www.kaggle.com/competitions/mercedes-benz-greener-manufacturing

    `tmp/01 Train - XGB.ipynb`(Colab)의 XGB 튜닝 부분입니다.

    옵션 설정만으로 1% 올라가는 대회

    Mercedes-Benz Greener Manufacturing

    (이대회 전처리 따로 안해도 상위 1%)

    무조건 고정 공식 있어
    모든 대회에서 점수 잘 나오는 방법

    처음 lr=0.1
    학습 잘하는 나무 먼저 찾아
    col sample by tree , subsample. maxdept

    원본에 더한 것: 원본의 튜닝 단계를 하나씩 쌓아 단계마다 80/20 holdout R²를 재고
    `eval/scores.csv`에 덧붙입니다. 마지막 단계 모델을 전체 train으로 학습해 `submissions/03_xgb_tuning.csv`를 씁니다.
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
    return df, path, project_dir, train_size


@app.cell
def _(LabelEncoder, df):
    le = LabelEncoder()
    cat_cols = ['X0', 'X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X8']
    for i in cat_cols:
        df[i] = le.fit_transform(list(df[i]))  # 결측치도 하나의 카테고리로 인식
    return


@app.cell
def _(df, train_size):
    X_cols = ['ID'] + list(df.columns[2:])  # ID 도 입력 (01_eda.py 「ID 컬럼 사용」)
    y_col = 'y'

    train_X = df.iloc[:train_size][X_cols]
    train_y = df.iloc[:train_size][y_col]
    test_X = df.iloc[train_size:][X_cols]
    return test_X, train_X, train_y


@app.cell
def _(mo):
    mo.md("""
    ## XGBoost 최적화

    ```
    learning_rate
    max_depth                 tree 깊이, default 6
    subsample
    colsample_bytree
    n_estimators              만드는 tree 개수, default 100


    처음엔 learning_rate=0.1 로 시작

    max_depth=3
      leaf 는 최대 2 의 max_depth 제곱개 생성  (max_depth=2 면 leaf 2^2=4개, 분기 노드는 2^2-1=3개)
      데이터가 복잡할수록 올려야: 7~8
      단순하면 내려야: 3~5
      데이터 복잡도를 파악해야

    이 문제는 lgbm 점수가 월등히 낮아, train 과 test 분포가 다르다고 의심 가능
      train 에 집중한 학습이 test 에 도움이 안 될 수 있다
      depth 를 낮춰서 적당히 학습하는 게 좋을 수 있다
      디테일을 무시하는 게 더 나을 수 있어


    subsample  (이 문제는 생략)
      데이터를 샘플링한다
      subsample=1 이면 모든 데이터를 쓴다
      앙상블 느낌을 강화하고 싶으면 샘플링해야


    tree 학습을 어떻게 할지
    colsample_bytree=   나무마다 컬럼을 몇 % 비율로 뽑을지, 기본은 다 사용

      이걸 넣으면서 적용되기 때문에 이 옵션을 넣었다는 게 중요!
      이걸 넣고 처음에 안 좋아도 다른 옵션을 만지면서 좋아지니 그냥 둘 것

      1)
        70~80% 면 대회에서 도움돼
        컬럼을 다 쓰면 나무를 만들 때 비슷하게 만들어
        대부분의 tree 에서 사실 중요한 컬럼은 대부분 정해져 있어
        tree 들이 다 비슷하게 중요한 것만 학습한다

        컬럼을 랜덤하게 뽑으면
        tree 가 다양하게 학습 가능
        여러 컬럼을 학습해 주면,
        패턴이 살짝 다른 데이터가 들어와도 대응 가능


      2)
        모델 내부에서 앙상블 느낌을 낼 수 있어
        이 나무는 이런 내용, 저 나무는 저런 내용, 이렇게 다양하게 학습하는 효과가 있어


    이 문제는 컬럼 개수가 많으니 0.8보다 0.5 가 좋을 것



    n_estimators
    나무 개수
      이 데이터는 오히려 적게, 적당히 만드는 게 좋아





    learning_rate 로 더 올릴 수 있다
      최상위권을 위한 정말 중요한 옵션
      gradient boosting 모델의 gradient update
      처음엔 x 를 random init 으로 시작
      보폭이 너무 크면 빠르지만 안 좋아

    learning_rate 를 낮추면 good, 그런데 여기서 실수
      대회를 많이 안 해 봤으면
      그냥 0.01 로 하면 다른 옵션에도 유기적으로 영향을 줘서 대부분의 대회에서 안 좋아져

      0.01 ~ 0.02 가 보통 최적


    learning_rate 를 줄이면 학습량도 줄어
      중간에 멈춰: 0.1 -> 0.01 이면 1/10 로 줄어
      n_estimators (딥러닝 epoch 느낌, 학습량 결정) 를 늘려야: 80 -> 800, 대신 이걸 10배 늘려야!


    90% 의 대회에서 이렇게 하면 도움돼
    ```
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## XGBoost 최적 옵션 찾는 순서

    ```
    어떤 옵션을 설정할 때 점수가 가장 올라가나

    1. learning rate 부터
      최소 0.1부터 시작 (0.3은 간격이 너무 커서 안 좋아)


    2. 나무를 어떻게 만들 것인가
      컬럼을 다 안 쓰고 랜덤으로 뽑는 게 보통 더 좋게 나와

      대부분의 대회에서 colsample_bytree 0.7 ~ 0.8 정도
      subsample 도 사용


    3. 트리 깊이 max_depth
      Walmart Recruiting Store Sales 문제 같은 경우
      store, dept 두 컬럼이 categorical 인 복잡한 데이터셋이야
      이럴수록 max_depth 를 올려야
      차차 늘려서 개선하고, 올리다가 안 좋아지는 순간 멈춰


    4. n_estimators 나무 개수
      일부러 맨 나중에 찾아

    5. 최종 learning rate 다시 조절

       0.1 -> 0.01 로 10배 줄이면 n_estimators 나무 개수를 10배 늘려 최적 개수를 맞춰


    6. 동종 모델 앙상블

    최적 옵션을 찾은 모델에서 max_depth=8 이 제일 좋아도

    max_depth 5, 10 일 때의 최적 옵션들도 찾아

    같은 XGBoost 모델 여러 개를 앙상블하는 게 더 좋다
    ```

    6번 동종 모델 앙상블은 원본에 코드가 없어 이 노트북에서는 하지 않습니다(다음 노트북 후보).
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## 단계별 옵션

    원본에 남은 Kaggle 점수 기록(셀 그대로):

    ```
    # baseline (xgb with default option) 3000/3831등 정도
    # 0.55021  max_depth=3
    # 0.55119  colsample_bytree=0.5
    # 0.55146  n_estimators=80
    # 0.55310  lr=0.01, n_setimator=800
    ```

    단계는 앞 단계 옵션 위에 하나씩 쌓습니다. 1~3 단계의 `learning_rate=0.1`은 원본 노트
    「처음 lr=0.1」과 5단계 「0.1 → 0.01, 80 → 800」에서 읽은 값입니다(원본 기록에는 적혀 있지 않음).
    """)
    return


@app.cell
def _():
    STEPS = [
        ("0_default", {}, None),
        ("1_max_depth3", {"learning_rate": 0.1, "max_depth": 3}, 0.55021),
        ("2_colsample0.5", {"learning_rate": 0.1, "max_depth": 3, "colsample_bytree": 0.5}, 0.55119),
        ("3_n_estimators80", {"learning_rate": 0.1, "max_depth": 3, "colsample_bytree": 0.5,
                              "n_estimators": 80}, 0.55146),
        ("4_lr0.01_n800", {"learning_rate": 0.01, "max_depth": 3, "colsample_bytree": 0.5,
                           "n_estimators": 800}, 0.55310),
    ]
    return (STEPS,)


@app.cell
def _(
    STEPS,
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
    _now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _rows = []
    for _name, _params, _kaggle in STEPS:
        _m = XGBRegressor(random_state=24, **_params).fit(_X_tr, _y_tr)
        _r2 = r2_score(_y_va, _m.predict(_X_va))
        print(f"{_name}: holdout R2 {_r2:.5f}")
        _rows.append({"time": _now, "notebook": "15_xgb_tuning_holdout.py", "model": f"xgb_{_name}",
                      "holdout_r2": round(_r2, 5), "kaggle_original": _kaggle})
    steps = pd.DataFrame(_rows)

    _eval_path = project_dir / "eval" / "holdout_scores.csv"
    _new = steps.drop(columns="kaggle_original")
    _all = pd.concat([pd.read_csv(_eval_path), _new]) if _eval_path.exists() else _new
    _all.to_csv(_eval_path, index=False)
    mo.vstack([mo.md("holdout R² (높을수록 좋음) · `kaggle_original` = 원본 Kaggle 점수"), steps])
    return


@app.cell
def _(mo):
    mo.md("""
    ### 2026년 12월 기준 코멘트 (판 비교)

    `scripts/compare_versions.py`로 같은 단계를 2024 원본 무렵 판(xgboost 2.0.3)과 2026-12 판(xgboost 3.4.1)에서 돌렸습니다.

    | 단계 | 원본 Kaggle | 2024 판 holdout / 5-fold | 2026-12 판 holdout / 5-fold |
    | --- | ---: | ---: | ---: |
    | 0 기본값 | 3000/3831등 | 0.44617 / 0.48237 | 0.42706 / 0.46768 |
    | 1 max_depth=3 | 0.55021 | 0.49335 / 0.56995 | 0.49253 / 0.56962 |
    | 2 colsample_bytree=0.5 | 0.55119 | 0.49338 / 0.57228 | 0.49115 / 0.57142 |
    | 3 n_estimators=80 | 0.55146 | 0.49266 / 0.57347 | 0.49031 / 0.57326 |
    | 4 lr 0.01 · n 800 | 0.55310 | 0.49343 / 0.57423 | 0.49385 / 0.57396 |

    - **튜닝한 단계(1~4)는 두 판의 차이가 0.001 안쪽**입니다. 판 차이는 기본값(0단계)에서만 0.015쯤 납니다 — 2026 판에서는 튜닝으로 얻는 몫이 조금 더 큽니다.
    - **5-fold 평균은 두 판 모두 원본 Kaggle 점수처럼 단계마다 오릅니다.** 위 holdout 한 번에서 2·3단계가 내려간 것은 분할 운(5-fold 표준편차 약 0.05)입니다. 노트의 튜닝 순서는 2026 판에서도 그대로 통합니다.
    - 원본 셀 27 예측값은 어느 판으로도 똑같이 재현되지 않습니다(첫 행: 원본 89.2110 · 2024 판 89.8482 · 2026 판 88.4467). 2024 판도 원본과 다르니 판 말고 실행 환경(Colab Linux 대 Windows) 차이도 섞여 있습니다.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Train

    마지막 단계 옵션으로 전체 train 을 학습합니다(원본 셀 그대로).
    """)
    return


@app.cell
def _(XGBRegressor, train_X, train_y):
    # train model
    xgb = XGBRegressor(
        learning_rate=0.01,
        max_depth=3,
        colsample_bytree=0.5,
        n_estimators=800)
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
    sub_path = project_dir / "submissions" / "15_xgb_tuning_holdout.csv"
    sub.to_csv(sub_path, index=False)
    print(f"→ {sub_path}")
    sub
    return


if __name__ == "__main__":
    app.run()
