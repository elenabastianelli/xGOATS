"""
Graphs for README.md (3 PNG files in figures/). No new results: every number is copied from the results pages
(leave-one-match-out on the official Codabench windows, 6 matches, 1,839 windows).
  task1_results.png  Task 1: macro F1 and switch MAE, final model vs baselines vs TT2   (docs/03-task1-possession.md)
  task2_results.png  Task 2: control error by band, final model vs baselines vs TT2       (docs/04-task2-pitch-control.md, ladder)
  load_with_without.png  Physical load: final models with vs without load                (both results pages)
  load_first.png     Load first: feature groups added one at a time, load first           (experiments/load_first_ladder.py)
Run from the repository root in an environment with NumPy + matplotlib:  python experiments/figures_results_10dec.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "figures"
OUT.mkdir(exist_ok=True)

FINAL, TT2, BASE, BASE_LIGHT = "#2a78d6", "#eb6834", "#8a8984", "#c3c2b7"   # final = blue, TT2 = orange, baselines = grey
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def bars(ax, names, values, colors, title, fmt, best_note):
    y = range(len(names))[::-1]
    ax.barh(list(y), values, color=colors, height=0.6, edgecolor=SURFACE, linewidth=2)
    for yi, v in zip(y, values):
        ax.text(v, yi, " " + fmt.format(v), va="center", ha="left", color=INK, fontsize=10)
    ax.set_yticks(list(y), names)
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    ax.set_xlabel(best_note)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlim(0, max(values) * 1.2)


# ---------------------------------------------------------------- Task 1
names = ["Persistence\n(baseline)", "Mean switches\n(baseline)", "Staff baseline\n(starting kit)",
         "TT2 model\n(Ridge)", "FINAL model\n(logistic + lags)"]
colors = [BASE_LIGHT, BASE_LIGHT, BASE_LIGHT, TT2, FINAL]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
bars(a1, names, [0.685, 0.542, 0.599, 0.686, 0.686], colors, "Macro F1 (higher = better)", "{:.3f}",
     "Final = TT2 = persistence: nobody beats 'the ball stays'")
bars(a2, names, [2.84, 1.96, 2.33, 2.60, 2.46], colors, "Switch-count error (lower = better)", "{:.2f}",
     "Final 2.46 vs TT2 2.60; the best is still a baseline (1.96)")
fig.suptitle("Task 1, possession: final model vs baselines and TT2 (6 matches, each left out once)",
             x=0.01, ha="left", fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "task1_results.png"); plt.close(fig)

# ---------------------------------------------------------------- Task 2
bands = ["0–10 s", "10–20 s", "20–30 s", "30–40 s"]
lines = [("Persistence (baseline)", [5.13, 9.69, 11.56, 13.30], BASE, "--"),
         ("Staff baseline (starting kit)", [5.14, 9.98, 12.39, 13.18], BASE_LIGHT, "--"),
         ("Check only: final model WITHOUT load", [3.92, 8.24, 9.87, 11.53], TT2, ":"),
         ("FINAL model (TT2 Ridge WITH load, smooth output)", [3.94, 8.32, 10.14, 11.72], FINAL, "-")]
fig, ax = plt.subplots(figsize=(9, 4.6))
for name, v, c, ls in lines:
    ax.plot(range(4), v, color=c, linestyle=ls, linewidth=2, marker="o", markersize=7, label=name,
            markeredgecolor=SURFACE, markeredgewidth=1.5)
ax.annotate("FINAL 11.72", (3, 11.72), xytext=(8, -12), textcoords="offset points", color=INK, fontsize=10)
ax.annotate("Persistence 13.30", (3, 13.30), xytext=(8, 4), textcoords="offset points", color=INK2, fontsize=10)
ax.set_xticks(range(4), bands)
ax.set_xlim(-0.2, 3.7)
ax.set_ylim(0, 15)
ax.set_ylabel("Error, percentage points (lower = better)")
ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
ax.legend(frameon=False, loc="lower right")
ax.set_title("Task 2, pitch control: error by time band (6 matches, each left out once)", loc="left", fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "task2_results.png"); plt.close(fig)

# ---------------------------------------------------------------- Load: with vs without
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
panels = [("Task 1: macro F1\n(higher = better)", 0.686, 0.683, "{:.3f}"),
          ("Task 1: switch-count error\n(lower = better)", 2.46, 2.53, "{:.2f}"),
          ("Task 2: control error 0–40 s\n(lower = better)", 8.53, 8.39, "{:.2f}")]
for ax, (title, with_load, without_load, fmt) in zip(axes, panels):
    cols = [FINAL, BASE_LIGHT]                                   # 10 Dec (evening): load kept in both final models
    ax.bar([0, 1], [with_load, without_load], color=cols, width=0.55, edgecolor=SURFACE, linewidth=2)
    for x, v in zip([0, 1], [with_load, without_load]):
        ax.text(x, v, fmt.format(v), ha="center", va="bottom", color=INK, fontsize=10)
    ax.set_xticks([0, 1], ["WITH load", "WITHOUT load"])
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.tick_params(length=0)
    ax.set_ylim(0, max(with_load, without_load) * 1.18)
fig.suptitle("Physical load: kept in both final models (blue = the version in the final model)",
             x=0.01, ha="left", fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "load_with_without.png"); plt.close(fig)

# ---------------------------------------------------------------- Load first: the ladder (experiments/load_first_ladder.py)
steps = ["S0 load", "+ state", "+ zone &\ncontrol", "+ proximity\n& pressing", "+ support\narea",
         "+ ball\nmovement", "+ lagged\n(final T1)"]
t1 = [2.81, 2.60, 2.56, 2.52, 2.50, 2.48, 2.46]
t2 = [10.15, 8.76, 8.71, 8.69, 8.70, 8.53]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, vals, persist, without, title, labels in (
        (a1, t1, 2.84, 2.53, "Task 1: switch-count error (lower = better)", steps),
        (a2, t2, 9.92, 8.39, "Task 2: control error 0–40 s, pp (lower = better)", steps[:5] + ["+ ball\nmovement\n(final T2)"])):
    x = range(len(vals))
    ax.plot(x, vals, color=FINAL, linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.plot([0], [vals[0]], marker="o", markersize=10, color=TT2, markeredgecolor=SURFACE, markeredgewidth=1.5)
    for xi, v in zip(x, vals):
        ax.annotate(f"{v:.2f}", (xi, v), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
    ax.axhline(persist, color=BASE, linestyle="--", linewidth=1.2)
    ax.annotate(f"persistence {persist:.2f}", (len(vals) - 1, persist), xytext=(0, 4), textcoords="offset points",
                ha="right", color=INK2, fontsize=9)
    ax.axhline(without, color=BASE_LIGHT, linestyle=":", linewidth=1.5)
    ax.annotate(f"final without load {without:.2f}", (0, without), xytext=(0, -12),
                textcoords="offset points", ha="left", color=INK2, fontsize=9)
    lo, hi = min(vals + [without]), max(vals + [persist])
    ax.set_ylim(lo - (hi - lo) * 0.12, hi + (hi - lo) * 0.12)
    ax.set_xticks(list(x), labels, fontsize=9)
    ax.set_title(title, loc="left", fontsize=12)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
fig.suptitle("Load first (orange): load alone, then the other groups added one at a time (6 matches, each left out once)",
             x=0.01, ha="left", fontsize=13)
fig.tight_layout()
fig.savefig(OUT / "load_first.png"); plt.close(fig)
print("saved:", sorted(p.name for p in OUT.glob("*.png")))
