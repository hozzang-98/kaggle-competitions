"""학습된 AutoGluon 모델로 test 예측 → submissions/_ag_raw_pred.csv

    ../.venv-ag/bin/python 11b_autogluon_predict.py

후처리는 14_blend_submit.py 가 얹는다 (한 곳에서만 관리).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor

PROJ = Path(__file__).resolve().parent.parent
BASE = ["season", "holiday", "workingday", "weather", "temp", "atemp",
        "humidity", "windspeed", "year", "hour", "weekday"]


def add_cols(df):
    dt = pd.to_datetime(df["datetime"])
    df = df.copy()
    df["year"], df["month"], df["day"] = dt.dt.year, dt.dt.month, dt.dt.day
    df["hour"], df["weekday"] = dt.dt.hour, dt.dt.weekday
    return df


test = add_cols(pd.read_parquet(PROJ / "data" / "test.parquet"))
pred = TabularPredictor.load(str(PROJ / "ag_models" / "bike_l1"))
print("best model:", pred.model_best)

# 학습 때 fold_id 를 groups 로 넘겼으므로 예측에도 열이 있어야 할 수 있다
X = test[BASE].copy()
X["fold_id"] = 0
log_pred = pred.predict(X).to_numpy()
out = np.clip(np.expm1(log_pred), 0, None)
assert out.mean() > 50, f"expm1 복원 의심: 평균 {out.mean():.2f}"

pd.DataFrame({"datetime": test["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S"),
              "count": out}).to_csv(PROJ / "submissions" / "_ag_raw_pred.csv", index=False)
print(f"→ submissions/_ag_raw_pred.csv (평균 {out.mean():.2f}, 모델 {pred.model_best})")
