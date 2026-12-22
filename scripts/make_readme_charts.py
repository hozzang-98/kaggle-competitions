"""각 대회 README 상단에 박을 차트를 만든다 → competitions/<대회>/assets/*.png

    competitions/bike/.venv/bin/python scripts/make_readme_charts.py

숫자는 각 대회 README 의 실험 로그에서 가져온 것이고, 여기서 다시 계산하지 않는다.
(README 를 고치면 이 파일도 같이 고쳐야 한다 — 그래서 한 파일에 모아둔다)

한글 라벨은 쓰지 않는다. matplotlib 기본 폰트에 글리프가 없어 두부가 된다.
"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})
BLUE, ORANGE, GREY, RED, GREEN = "#2563eb", "#f97316", "#9ca3af", "#b91c1c", "#059669"


def out(comp, name):
    d = ROOT / "competitions" / comp / "assets"
    d.mkdir(parents=True, exist_ok=True)
    return d / name


# ════════════════════════════════════════════════════════════════════
# bike ① train/test 가 매월 어떻게 갈려 있나 — 이 대회 모든 함정의 출발점
# ════════════════════════════════════════════════════════════════════
def bike_split():
    fig, ax = plt.subplots(figsize=(9.5, 2.9))
    for m in range(24):
        ax.barh(0, 19, left=m * 31, height=0.5, color=BLUE)
        ax.barh(0, 12, left=m * 31 + 19, height=0.5, color=ORANGE)
    ax.set_xlim(0, 24 * 31); ax.set_ylim(-0.45, 0.45)
    ax.set_yticks([]); ax.set_xticks([m * 31 + 15 for m in range(0, 24, 3)])
    ax.set_xticklabels([f"{2011 + (m // 12)}-{m % 12 + 1:02d}" for m in range(0, 24, 3)], fontsize=8)
    ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
    ax.text(0, 1.42, "train = day 1-19 of every month.   test = day 20-end.   24 months, interleaved.",
            transform=ax.transAxes, fontsize=11.5, color="#111827")
    ax.text(0, 1.20, "\u25a0 train  10,886 rows", transform=ax.transAxes, fontsize=9, color=BLUE)
    ax.text(0.22, 1.20, "\u25a0 test  6,493 rows", transform=ax.transAxes, fontsize=9, color=ORANGE)
    ax.text(0.45, 1.20, "No day >= 20 exists in train — no CV split can create that gap.",
            transform=ax.transAxes, fontsize=9, color=RED)
    fig.subplots_adjust(left=0.03, right=0.99, top=0.70, bottom=0.22)
    fig.savefig(out("bike", "split.png"), dpi=160); plt.close(fig)


# ════════════════════════════════════════════════════════════════════
# bike ② 제출 궤적 — 실패한 제출도 같이 찍는다
# ════════════════════════════════════════════════════════════════════
def bike_submissions():
    best = [("exp01\nRF", 0.39430), ("exp04\n+holiday x0.5", 0.38050),
            ("exp05\nCatBoost", 0.36616), ("exp06\n+holiday x0.5", 0.35233),
            ("exp11\nAutoGluon", 0.34754)]
    # 올리지 못한 제출 (x 는 최선 갱신 경로 위의 위치)
    failed = [(3.35, 0.35728, "exp07 +cyclic"), (3.55, 0.37582, "exp08 +elapsed"),
              (3.75, 0.35248, "exp10 blend")]
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    x = np.arange(len(best)); v = [b[1] for b in best]
    ax.plot(x, v, "-o", color=BLUE, lw=2, ms=7, zorder=3, label="best-so-far")
    for xi, vi in zip(x, v):
        ax.annotate(f"{vi:.5f}", (xi, vi), textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=9, fontweight="bold")
    ax.scatter([f[0] for f in failed], [f[1] for f in failed], marker="x", s=55,
               color=GREY, zorder=3, label="submitted, did not improve")
    for fx, fy, name in failed:
        ax.annotate(name, (fx, fy), textcoords="offset points", xytext=(7, -3),
                    fontsize=8, color=GREY)
    for name, yv, c in [("LB median", 0.49644, GREY), ("LB top 10%", 0.40872, GREY),
                        ("LB top 1%", 0.36736, GREY), ("LB 1st (0.33756)", 0.33756, RED)]:
        ax.plot([-0.4, len(best) - 0.55], [yv, yv], color=c, ls="--", lw=1, zorder=1)
        ax.text(len(best) - 0.45, yv, name, va="center", ha="left", fontsize=8, color=c)
    ax.set_xticks(x); ax.set_xticklabels([b[0] for b in best], fontsize=9)
    ax.set_ylabel("RMSLE   (lower = better)")
    ax.set_title("11 submissions, 5 improved.  Only two things moved the score.",
                 fontsize=12, pad=12, loc="left")
    ax.set_ylim(0.325, 0.515); ax.set_xlim(-0.4, len(best) + 1.25)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(out("bike", "submissions.png"), dpi=160); plt.close(fig)


# ════════════════════════════════════════════════════════════════════
# bike ③ 축별 CV 개선이 LB 로 전달되는가
# ════════════════════════════════════════════════════════════════════
def bike_cv_lb():
    rows = [("Model\nRF -> CatBoost", -0.0329, -0.0281),
            ("AutoGluon\n(stacking)", -0.0090, -0.0048),
            ("Blend\ncat + lgbm", -0.0022, +0.0002),
            ("Cyclic encoding\n(contains month)", -0.0060, +0.0050),
            ("Elapsed months\n(month variant)", -0.0108, +0.0235)]
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    y = np.arange(len(rows))[::-1]
    cv = [r[1] for r in rows]; lb = [r[2] for r in rows]
    ax.barh(y + 0.20, cv, height=0.38, color=BLUE, label="CV (GroupKFold by day)")
    ax.barh(y - 0.20, lb, height=0.38, color=ORANGE, label="LB (Public = Private)")
    ax.axvline(0, color="#111827", lw=1)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.set_xlabel("Δ RMSLE   (negative = better)")
    ax.set_title("CV said better. Did the leaderboard agree?", fontsize=12, pad=34, loc="left")
    for yy, val in zip(y + 0.20, cv):
        ax.text(val - 0.0012, yy, f"{val:+.4f}", va="center", ha="right", fontsize=8, color=BLUE)
    for yy, val in zip(y - 0.20, lb):
        ax.text(val + (0.0012 if val > 0 else -0.0012), yy, f"{val:+.4f}", va="center",
                ha="left" if val > 0 else "right", fontsize=8, color=ORANGE)
    ax.text(0.0145, 1.35, "month-contaminated\nfeatures flip sign", fontsize=9, color=RED)
    ax.set_xlim(-0.042, 0.034)
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="lower left", bbox_to_anchor=(0.0, 1.02))
    fig.tight_layout(); fig.savefig(out("bike", "cv_vs_lb.png"), dpi=160); plt.close(fig)


# ════════════════════════════════════════════════════════════════════
# mercedes — CV−Private 갭은 복잡도와 무관하다. 하나만 빼고
# ════════════════════════════════════════════════════════════════════
def mercedes_gap():
    rows = [("X0 level mean\n(no model)", 0.5621, 0.54049),
            ("CatBoost, 3 seeds", 0.5698, 0.54960),
            ("CatBoost, avg of 2", 0.5710, 0.54987),
            ("CatBoost, 10 seeds", 0.5702, 0.55015),
            ("xgb depth=2, 10 seeds", 0.5700, 0.55083),
            ("xgb_d2 + CatBoost", 0.5713, 0.55158),
            ("AutoGluon\n46 models, 3 layers", 0.5919, 0.54061)]
    gaps = [r[1] - r[2] for r in rows]
    colors = [GREY] * (len(rows) - 1) + [RED]
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, gaps, height=0.55, color=colors)
    for yy, g in zip(y, gaps):
        ax.text(g + 0.0008, yy, f"+{g:.4f}", va="center", fontsize=9,
                color=RED if g > 0.04 else "#374151")
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.set_xlabel("CV − Private LB   (gap, R²)")
    ax.set_xlim(0, 0.062)
    ax.set_title("The gap does not grow with complexity.\n"
                 "It grows when OOF scores are used to CHOOSE.",
                 fontsize=12, pad=12, loc="left")
    ax.text(0.0295, 3.9, "no model  ->  15-model average:\nthe same gap, +0.020", fontsize=9, color="#374151")
    fig.tight_layout(); fig.savefig(out("mercedes", "cv_lb_gap.png"), dpi=160); plt.close(fig)


# ════════════════════════════════════════════════════════════════════
# otto — 스태킹이 실제로 작동한 사례
# ════════════════════════════════════════════════════════════════════
def otto_stacking():
    rows = [("lgbm, single refit", 0.48272, 1175),
            ("lgbm, 5-fold average", 0.47616, 1102),
            ("own stacking\n(4 models -> lgbm)", 0.43937, 470),
            ("own restacking\n(+ raw 93 features)", 0.42649, 277),
            ("AutoGluon\n(21 models, 2 layers)", 0.41415, 68)]
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    x = np.arange(len(rows)); v = [r[1] for r in rows]
    bars = ax.bar(x, v, width=0.55, color=[GREY, GREY, BLUE, BLUE, GREEN])
    for b, (name, score, rank) in zip(bars, rows):
        ax.text(b.get_x() + b.get_width() / 2, score + 0.003, f"{score:.5f}",
                ha="center", fontsize=9, fontweight="bold")
        ax.text(b.get_x() + b.get_width() / 2, score + 0.011, f"rank {rank:,} / 3,509",
                ha="center", fontsize=8, color="#6b7280")
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], fontsize=9)
    ax.set_ylabel("Private LB  multi-class LogLoss   (lower = better)")
    ax.set_ylim(0.40, 0.505)
    ax.set_title("Stacking worked here: −0.037, 5.6x the gain of fold averaging\n"
                 "(the same technique gained +0.0001 — nothing — on a 4,209-row dataset)",
                 fontsize=11, pad=12, loc="left")
    ax.annotate("", xy=(1.72, 0.4475), xytext=(1.28, 0.4745),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.8))
    ax.text(1.50, 0.4680, "−0.037", color=RED, fontsize=10, fontweight="bold",
            ha="center", va="bottom", rotation=-31)
    fig.tight_layout(); fig.savefig(out("otto", "stacking.png"), dpi=160); plt.close(fig)


# ════════════════════════════════════════════════════════════════════
# bioresponse — CV 1위가 LB 꼴찌였다
# ════════════════════════════════════════════════════════════════════
def bioresponse_crossing():
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    for name, cv, lb, c in [("RandomForest", 0.46423, 0.46180, GREY),
                            ("XGBoost", 0.47682, 0.42016, BLUE)]:
        ax.plot([0, 1], [cv, lb], "-o", color=c, lw=2.2, ms=8)
        ax.text(-0.04, cv, f"{name}  {cv:.5f}", ha="right", va="center", fontsize=10, color=c)
        ax.text(1.04, lb, f"{lb:.5f}", ha="left", va="center", fontsize=10,
                color=c, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["CV (5-fold OOF)", "Public LB"], fontsize=11)
    ax.set_xlim(-0.52, 1.30); ax.invert_yaxis()
    ax.set_ylabel("LogLoss   (lower = better,  axis flipped so up = better)")
    ax.set_title("The model that won CV came last on the leaderboard.\n"
                 "The gap is not a property of the competition — it differs per model.",
                 fontsize=11, pad=12, loc="left")
    ax.text(0.52, 0.4595, "gap −0.0024  (CV was right)", ha="center", va="bottom",
            fontsize=9, color=GREY)
    ax.text(0.66, 0.4330, "gap −0.0567  (CV was wrong)", ha="center", va="bottom",
            fontsize=9, color=BLUE, fontweight="bold", rotation=-21)
    fig.tight_layout(); fig.savefig(out("bioresponse", "cv_vs_lb.png"), dpi=160); plt.close(fig)


if __name__ == "__main__":
    bike_split(); bike_submissions(); bike_cv_lb()
    mercedes_gap(); otto_stacking(); bioresponse_crossing()
    for p in sorted(ROOT.glob("competitions/*/assets/*.png")):
        print("saved:", p.relative_to(ROOT))
