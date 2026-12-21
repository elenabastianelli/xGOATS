"""
Graphs of the Task 3 results (outputs/task3/models.json), revised after the review of 11 Dec:
  figures/task3_results.png      (a) ranking power: mean AUC of the 6 left-out matches, by training density, with and
                                     without load; (b) points vs the official baseline for EVERY configuration
                                     (M2, I1, I2 x 3 densities x with/without load)
  figures/task3_calibration.png  reliability (predicted vs actual rate by quintile) for M2 with 1-s training windows
The title is not typed by hand: it is checked against ALL configurations (a configuration "outperforms" when it beats
the baseline overall AND in at least 4 of 6 matches). Axis limits follow the data.
Run from the repository root in xgoats-figures:  python experiments/task3_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "outputs" / "task3" / "models.json").read_text())
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
GROUPS = [("shot", "attacked goal (exploratory)", "Shots, attacked goal (expl.)", "#2a78d6"),
          ("shot", "nearest goal", "Shots, nearest goal", "#1baf7a"), ("foul", "planned", "Fouls", "#eb6834")]
MODELS = {"M2": "o", "I1": "s", "I2": "^"}
DENS = ["S30", "S5", "S1"]
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})

configs = {k: v for ev in ("shot", "foul") for k, v in ((f"{ev} | {kk}", vv) for kk, vv in R[ev].items()) if not k.split(" | ")[1].startswith("B")}
winners = [k for k, r in configs.items() if r["points"] > r["baseline_points"] and r["better_than_B0_in"] >= 4]
title = ("Task 3: The tested regression models do not consistently outperform the no-event baseline"
         if not winners else f"Task 3: {len(winners)} of {len(configs)} tested configurations outperform the baseline consistently")

fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
auc_vals = []
for event, cs, name, color in GROUPS:
    for load, ls in (("", "-"), (" + load", "--")):
        v = [R[event][f"M2 | {cs}{load} | {d}"]["auc_match_mean"] for d in DENS]
        auc_vals += v
        a.plot(range(3), v, ls, marker="o", color=color, lw=2, ms=6, label=f"{name}{' + load' if load else ''}",
               markeredgecolor=SURFACE, markeredgewidth=1.2, alpha=1 if not load else 0.7)
a.axhline(0.5, color=INK2, ls=":", lw=1); a.text(-0.15, 0.5, "coin flip", fontsize=9, color=INK2, va="bottom")
lo, hi = min(auc_vals + [0.5]), max(auc_vals + [0.5])
a.set_ylim(lo - 0.03, hi + 0.03); a.set_xlim(-0.2, 2.2)
a.set_xticks(range(3), ["every 30 s\n(official rule)", "every 5 s", "every 1 s"])
a.set_ylabel("AUC, mean of the 6 left-out matches"); a.set_xlabel("training windows (logistic regression, M2)")
a.yaxis.grid(True, color=GRID); a.set_axisbelow(True); a.tick_params(length=0)
a.set_title("Ranking power (higher = better)", loc="left", fontsize=11.5)
a.legend(frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.3))

rows, diffs = [], []
for event, cs, name, color in GROUPS:
    for load in ("", " + load"):
        rows.append((f"{name}{load}", color))
yrow = {r[0]: i for i, r in enumerate(rows[::-1])}
for event, cs, name, color in GROUPS:
    for load in ("", " + load"):
        for kind, mk in MODELS.items():
            for j, d in enumerate(DENS):
                r = R[event][f"{kind} | {cs}{load} | {d}"]
                diff = r["points"] - r["baseline_points"]; diffs.append(diff)
                y = yrow[f"{name}{load}"] + (j - 1) * 0.18 + (list(MODELS).index(kind) - 1) * 0.05
                b.scatter(diff, y, marker=mk, s=40, color=color, edgecolor=SURFACE, linewidth=0.8, zorder=3)
b.axvline(0, color=INK2, lw=1)
span = max(abs(min(diffs)), abs(max(diffs)), 4) + 2
b.set_xlim(-span, span)
b.set_yticks(list(yrow.values()), list(yrow.keys()), fontsize=9)
b.set_xlabel("points vs official baseline (always 'no'); +4 = one extra right 'yes'")
b.xaxis.grid(True, color=GRID); b.set_axisbelow(True); b.tick_params(length=0)
for kind, mk in MODELS.items():
    b.scatter([], [], marker=mk, color=INK2, s=40, label={"M2": "M2 logistic", "I1": "I1 + weighting", "I2": "I2 + tuned threshold"}[kind])
b.legend(frameon=False, fontsize=8.5, loc="lower left", ncol=3, bbox_to_anchor=(0, -0.32))
b.set_title(f"Every configuration ({len(diffs)}): each dot = one model × training density", loc="left", fontsize=11.5)
fig.suptitle(title, x=0.01, ha="left", fontsize=12.5)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "task3_results.png", bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.2, 5))
top = 0.0
for event, cs, name, color in GROUPS:
    cal = R[event][f"M2 | {cs} | S1"]["calibration"]
    xs = [g["mean_predicted"] for g in cal["reliability"]]; ys = [g["actual_rate"] for g in cal["reliability"]]
    top = max(top, *xs, *ys)
    ax.plot(xs, ys, "o-", color=color, lw=2, ms=6, label=f"{name} (slope {cal['slope']:.2f})")
lim = top * 1.15
ax.plot([0, lim], [0, lim], ":", color=INK2, lw=1); ax.text(lim * 0.62, lim * 0.68, "perfect calibration", rotation=38, fontsize=9, color=INK2)
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
ax.set_xlabel("mean predicted probability (quintile of windows)"); ax.set_ylabel("actual event rate")
ax.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
ax.set_title("Task 3 calibration (M2, 1-s training windows,\nleft-out matches pooled)", loc="left", fontsize=11.5)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "task3_calibration.png"); plt.close(fig)
print("title:", title, "| winners:", winners)
print("saved figures/task3_results.png, figures/task3_calibration.png")
