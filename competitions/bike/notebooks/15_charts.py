import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUT = Path.home()/"Desktop/git/kaggle-competitions/competitions/bike/assets"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})
BLUE, ORANGE, GREY = "#2563eb", "#f97316", "#9ca3af"

# ── 1. CV 개선이 LB 로 얼마나 전달되는가 ──────────────────────────────
axes_data = [
    ("Model\nRF -> CatBoost",      -0.0329, -0.0281),
    ("AutoGluon\n(stacking)",      -0.0090, -0.0048),
    ("Blend\ncat + lgbm",          -0.0022, +0.0002),
    ("Cyclic encoding\n(has month)", -0.0060, +0.0050),
    ("Elapsed months\n(month variant)", -0.0108, +0.0235),
]
fig, ax = plt.subplots(figsize=(9.5, 4.2))
y = np.arange(len(axes_data))[::-1]
cv = [d[1] for d in axes_data]; lb = [d[2] for d in axes_data]
ax.barh(y + 0.20, cv, height=0.38, color=BLUE, label="CV (GroupKFold by day)")
ax.barh(y - 0.20, lb, height=0.38, color=ORANGE, label="LB (Public = Private)")
ax.axvline(0, color="#111827", lw=1)
ax.set_yticks(y); ax.set_yticklabels([d[0] for d in axes_data], fontsize=9)
ax.set_xlabel("Δ RMSLE   (negative = better)")
ax.set_title("CV said better. Did the leaderboard agree?", fontsize=12, pad=34, loc="left")
for yy, v in zip(y + 0.20, cv):
    ax.text(v - 0.0012, yy, f"{v:+.4f}", va="center", ha="right", fontsize=8, color=BLUE)
for yy, v in zip(y - 0.20, lb):
    ax.text(v + (0.0012 if v > 0 else -0.0012), yy, f"{v:+.4f}", va="center",
            ha="left" if v > 0 else "right", fontsize=8, color=ORANGE)
ax.text(0.0145, 1.35, "month-contaminated\nfeatures flip sign", fontsize=9, color="#b91c1c")
ax.set_xlim(-0.042, 0.034)
ax.legend(frameon=False, ncol=2, fontsize=9, loc="lower left", bbox_to_anchor=(0.0, 1.02))
fig.tight_layout(); fig.savefig(OUT/"cv_vs_lb.png", dpi=160); plt.close(fig)

# ── 2. 제출 궤적 ─────────────────────────────────────────────────────
subs = [("exp01\nRF", 0.39430), ("exp04\n+holiday x0.5", 0.38050),
        ("exp05\nCatBoost", 0.36616), ("exp06\n+holiday x0.5", 0.35233),
        ("exp11\nAutoGluon", 0.34754)]
fig, ax = plt.subplots(figsize=(9.5, 4.0))
x = np.arange(len(subs)); v = [s[1] for s in subs]
ax.plot(x, v, "-o", color=BLUE, lw=2, ms=7, zorder=3)
for xi, vi in zip(x, v):
    ax.annotate(f"{vi:.5f}", (xi, vi), textcoords="offset points", xytext=(0, 10),
                ha="center", fontsize=9, fontweight="bold")
for name, yv, c in [("constant (log-mean)", 1.4194, None), ("LB median", 0.49644, GREY),
                    ("LB top 10%", 0.40872, GREY), ("LB top 1%", 0.36736, GREY),
                    ("LB 1st (0.33756)", 0.33756, "#b91c1c")]:
    if yv > 0.6: continue
    ax.plot([-0.4, len(subs) - 0.55], [yv, yv], color=c, ls="--", lw=1, zorder=1)
    ax.text(len(subs) - 0.45, yv, name, va="center", ha="left", fontsize=8, color=c)
ax.set_xticks(x); ax.set_xticklabels([s[0] for s in subs], fontsize=9)
ax.set_ylabel("RMSLE   (lower = better)")
ax.set_title("Submission trajectory — what actually moved the score",
             fontsize=12, pad=12, loc="left")
ax.set_ylim(0.325, 0.515); ax.set_xlim(-0.4, len(subs) + 1.25)
fig.tight_layout(); fig.savefig(OUT/"submissions.png", dpi=160); plt.close(fig)
print("saved:", *[p.name for p in sorted(OUT.glob("*.png"))])
