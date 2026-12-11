"""
Graph of the Task 3 results (outputs/task3/models.json -> figures/task3_results.png): for the logistic regression
(M2) and its class-weighted version (I1), the ranking power (AUC; 0.5 = coin flip) and the points gained over the
official baseline, by training density. Run from final_team_tech/ in xgoats-figures:  python harness/make_task3_figure.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "outputs" / "task3" / "models.json").read_text())
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
SERIES = [("shot", "attacked goal", "Shots, attacked goal", "#2a78d6"), ("shot", "nearest goal", "Shots, nearest goal", "#1baf7a"),
          ("foul", "planned", "Fouls", "#eb6834")]
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.2))
dens = ["S30", "S5", "S1"]; labels = ["every 30 s\n(official rule)", "every 5 s", "every 1 s"]
for event, cs, name, color in SERIES:
    au = [R[event][f"M2 | {cs} | {d}"]["auc"] for d in dens]
    a.plot(range(3), au, "o-", color=color, lw=2, ms=7, label=name, markeredgecolor=SURFACE, markeredgewidth=1.5)
    a.text(2.08, au[-1], f"{au[-1]:.2f}", va="center", fontsize=9.5, color=INK)
a.axhline(0.5, color=INK2, ls=":", lw=1); a.text(1.0, 0.488, "coin flip (0.5)", fontsize=9, color=INK2)
a.set_xticks(range(3), labels); a.set_xlim(-0.2, 2.4); a.set_ylim(0.3, 0.65)
a.set_ylabel("AUC on the left-out matches (higher = better)"); a.set_xlabel("training windows")
a.yaxis.grid(True, color=GRID); a.set_axisbelow(True); a.tick_params(length=0)
a.set_title("Ranking power (logistic regression, M2)", loc="left", fontsize=11.5); a.legend(frameon=False, loc="lower left", fontsize=9.5)
rows = []
for event, cs, name, color in SERIES:
    for kind in ("M2", "I1", "I2"):
        for d in dens:
            r = R[event][f"{kind} | {cs} | {d}"]
            rows.append((f"{name} · {kind} · {d}", r["points"] - r["baseline_points"], color))
rows = [r for r in rows if "Shots" in r[0] or r[1] != 0] + [("Fouls · all 9 models (M2, I1, I2 × 3 densities)", 0, "#eb6834")] if all(
    r[1] == 0 for r in rows if "Fouls" in r[0]) else rows
y = range(len(rows))[::-1]
b.barh(list(y), [r[1] for r in rows], color=[r[2] for r in rows], height=0.6)
for yi, r in zip(y, rows):
    b.text(r[1] + (0.3 if r[1] >= 0 else -0.3), yi, f"{r[1]:+d}", va="center", ha="left" if r[1] >= 0 else "right", fontsize=8.5)
b.axvline(0, color=INK2, lw=1)
b.set_yticks(list(y), [r[0] for r in rows], fontsize=8)
b.set_xlabel("points vs official baseline (always 'no')"); b.set_xlim(-16, 8)
b.xaxis.grid(True, color=GRID); b.set_axisbelow(True); b.tick_params(length=0)
b.set_title("Points vs baseline, without load (+4 = one extra right yes)", loc="left", fontsize=11.5)
fig.suptitle("Task 3: no model beats 'always no' reliably; the shot signal is weak, the foul signal is absent",
             x=0.01, ha="left", fontsize=13)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "task3_results.png"); plt.close(fig)
print("saved figures/task3_results.png")
