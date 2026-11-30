import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Mercedes | AutoGluon 앙상블 선택 재현")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import polars as pl
    from collections import Counter

    return Counter, mo, np, pl


@app.cell
def _(mo):
    mo.md("""
    # AutoGluon WeightedEnsemble_L3 — 가중치가 어떻게 나왔나

    AutoGluon 의 최종 모델은 46개 모델 OOF 예측의 **가중 평균**이고, 가중치는
    Caruana 방식(greedy ensemble selection)으로 정한다.

    ```
    바구니 = []
    25바퀴 반복:
        46개 후보 각각을 바구니에 넣어봐서 평균의 OOF R² 를 계산
        가장 높은 후보 하나를 바구니에 넣는다 (같은 모델 또 넣어도 됨)
    바퀴별 점수 중 최고였던 바퀴까지만 남긴다
    가중치 = 바구니에 들어간 횟수 / 바구니 크기
    ```

    04 노트북에서 저장한 46개 OOF 로 이 과정을 재현한다. 학습은 다시 하지 않는다.

    재료(`oof/autogluon_all_{oof.npy,names.json}`)는 04 실행 직후 아래로 만든다.

    ```python
    p = TabularPredictor.load("ag_models", require_py_version_match=False)
    names = [m for m in p.model_names() if not m.startswith("WeightedEnsemble")]
    np.save("oof/autogluon_all_oof.npy",
            np.column_stack([p.predict_oof(model=m).to_numpy() for m in names]))
    json.dump(names, open("oof/autogluon_all_names.json", "w"))
    ```

    > 확장자가 `.json` 인 이유: 모노레포 경로(`~/orca`)에서 `.txt` 는 Fasoo DRM 에
    > 암호화된다. ISSUE #2 참고.
    """)
    return


@app.cell
def _(mo, np, pl):
    project_dir = mo.notebook_dir().parent
    y = pl.read_parquet(project_dir / "data" / "train.parquet")["y"].to_numpy().astype(np.float64)
    P = np.load(project_dir / "oof" / "autogluon_all_oof.npy")
    import json
    names = json.loads((project_dir / "oof" / "autogluon_all_names.json").read_text())
    SST = ((y - y.mean()) ** 2).sum()

    def r2(pred):
        return 1.0 - ((y - pred) ** 2).sum() / SST

    def short(m):
        return m.replace("_BAG", "").replace("NeuralNet", "NN")

    {"OOF 행렬": P.shape, "모델 수": len(names)}
    return P, names, r2, short, y


@app.cell
def _(mo):
    mo.md("""
    ## 후보 46개의 단독 점수

    바퀴를 돌기 전, 각 모델 혼자 OOF R² 가 얼마인지.
    """)
    return


@app.cell
def _(P, names, pl, r2, short):
    solo = pl.DataFrame({
        "model": [short(n) for n in names],
        "solo_r2": [r2(P[:, i]) for i in range(len(names))],
    }).sort("solo_r2", descending=True).with_columns(pl.col("solo_r2").round(4))
    solo
    return


@app.cell
def _(mo):
    mo.md("""
    ## 바퀴별 선택 과정

    매 바퀴 **46개 전부** 시험하고 1등 하나를 넣는다. 후보는 줄지 않는다.
    """)
    return


@app.cell
def _(Counter, P, names, np, pl, r2, short):
    N_ROUNDS = 25
    basket, traj, rows = [], [], []
    for i in range(N_ROUNDS):
        scores = [
            r2(np.mean([P[:, b] for b in basket] + [P[:, j]], axis=0))
            for j in range(len(names))
        ]
        best = int(np.argmax(scores))
        basket.append(best)
        traj.append(scores[best])
        counts = Counter(basket)
        rows.append({
            "바퀴": i + 1,
            "넣은 모델": short(names[best]),
            "OOF R²": round(scores[best], 4),
            "개선": round(scores[best] - (traj[-2] if len(traj) > 1 else 0.0), 4),
            "2등 후보": short(names[int(np.argsort(scores)[-2])]),
            "2등 점수": round(float(np.sort(scores)[-2]), 4),
            "바구니": ", ".join(f"{short(names[k])}×{v}" for k, v in counts.most_common()),
        })
    rounds = pl.DataFrame(rows)
    best_round = int(np.argmax(traj)) + 1
    rounds
    return basket, best_round, traj


@app.cell
def _(Counter, basket, best_round, mo, names, pl, short, traj):
    _kept = basket[:best_round]
    _c = Counter(_kept)
    weights = pl.DataFrame({
        "model": [short(names[k]) for k, _ in _c.most_common()],
        "횟수": [v for _, v in _c.most_common()],
        "가중치": [round(v / best_round, 3) for _, v in _c.most_common()],
    })
    mo.md(f"""
    ## 최종 가중치

    최고 점수 바퀴 = **{best_round}** (R² {traj[best_round - 1]:.4f}). 그 뒤는 버린다.

    AutoGluon 실제 결과는 19바퀴에 XT 8 / Cat 8 / r188 3 이었다.
    7바퀴부터 소수점 4자리가 전부 같아서 **동점 처리(랜덤) 차이**로 바퀴 수가 다를 수 있다.
    비율은 같다.
    """)
    return (weights,)


@app.cell
def _(weights):
    weights
    return


@app.cell
def _(mo, traj):
    mo.md(f"""
    ## 읽는 법

    | 바퀴 | 점수 | 의미 |
    |---|---|---|
    | 1 | {traj[0]:.4f} | 단독 최고 (XT_L2) |
    | 2 | {traj[1]:.4f} | **+{traj[1] - traj[0]:.4f}** — Cat_L1 을 섞은 순간. 거의 전부 여기서 나온다 |
    | 3~{len(traj)} | {min(traj[2:]):.4f} ~ {max(traj[2:]):.4f} | **±0.0003.** 시드 표준편차(0.002)보다 작다 |

    - 46개 중 **3종류**만 뽑힌다. 나머지는 Cat_L1 또는 XT_L2 와 상관 0.98 이라 섞어도 평균이 안 바뀐다
    - 실질은 **XT_L2 + Cat_L1 의 1:1 평균**이다. r188 은 "매 바퀴 하나는 넣어야 해서" 들어간 것
    - 이 선택은 전부 같은 4,209행 OOF 에서 이뤄졌다. 25바퀴 × 46후보 = 1,150번
      "이게 더 좋나?"를 같은 데이터에 물었고, 그 답의 일부는 우연이다.
      그 우연이 CV 0.592 → Private 0.541 의 정체다
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
