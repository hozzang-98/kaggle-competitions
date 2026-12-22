"""AutoGluon — 상한 확인용. .venv-ag 로 실행한다 (marimo 아님, 일반 스크립트).

    ../.venv-ag/bin/python 11_autogluon.py

Mercedes 교훈 7: 데이터가 작으면 AutoML 의 앙상블 선택을 믿지 않는다.
OOF 를 보고 조합을 고르는 단계가 CV 를 0.02 부풀렸다. **1층 단독 점수만 참고한다.**
"""
import time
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


def main():
    train = add_cols(pd.read_parquet(PROJ / "data" / "train.parquet"))

    # 우리 group_day 와 같은 5겹을 AG 에 강제한다. 그래야 숫자를 직접 비교할 수 있다.
    # GroupKFold(5) 가 day 1~19 를 (4,4,4,4,3) 으로 나눈 것과 같은 구조.
    day_to_fold = {d: min((d - 1) // 4, 4) for d in range(1, 20)}
    train["fold_id"] = train["day"].map(day_to_fold)
    print("fold 별 행수:", train["fold_id"].value_counts().sort_index().to_dict())

    # log1p 타깃 + RMSE = RMSLE. AG 의 score_val 이 곧 -RMSLE 가 된다
    train["y"] = np.log1p(train["count"].astype(np.float64))
    cols = BASE + ["y", "fold_id"]

    t0 = time.time()
    pred = TabularPredictor(
        label="y", problem_type="regression", eval_metric="root_mean_squared_error",
        path=str(PROJ / "ag_models" / "bike_l1"), verbosity=2,
        # AG 1.6 에서 groups 는 fit() 인자가 아니라 생성자 인자다 (ISSUE #5)
        groups="fold_id",
    ).fit(
        train[cols], presets="best_quality", time_limit=1200,
    )
    print(f"\n학습 {time.time() - t0:.0f}s")

    lb = pred.leaderboard(silent=True)
    lb = lb.assign(rmsle=lambda d: -d["score_val"])
    out = lb[["model", "rmsle", "fit_time", "stack_level"]].sort_values("rmsle")
    out.to_csv(PROJ / "eval" / "autogluon_leaderboard.csv", index=False)

    pd.set_option("display.width", 160, "display.max_rows", 80)
    print("\n== AutoGluon leaderboard (rmsle = -score_val, 낮을수록 좋음) ==")
    print(out.to_string(index=False))

    l1 = out[out["stack_level"] == 1]
    print(f"\n1층 단독 최선: {l1.iloc[0]['model']} {l1.iloc[0]['rmsle']:.5f}")
    print(f"전체 최선(앙상블 포함): {out.iloc[0]['model']} {out.iloc[0]['rmsle']:.5f}")
    print(f"우리 cat depth5 (group_day): 0.31017")
    print(f"→ eval/autogluon_leaderboard.csv ({len(out)}개 모델)")


if __name__ == "__main__":
    main()
