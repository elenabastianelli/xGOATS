"""
Graphs of the overfitting check (experiments/overfitting_check.py -> outputs/overfitting/overfit_check.json).
  figures/overfit_A1_train_vs_validation.png   training vs validation score, 4 final models
  figures/overfit_A2_penalty_curve.png         penalty curve, Task 1 and Task 2 (chosen penalty marked)
  figures/overfit_A3_coefficients.png          coefficient of each clue in each of the 6 rounds
  figures/overfit_A4_spectrum.png              how many directions the clues contain
Run from the repository root in the environment xgoats-figures:  python experiments/overfitting_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "outputs" / "overfitting" / "overfit_check.json").read_text())
OUT = ROOT / "outputs" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
TRAIN, VAL, MUTED, WARN = "#8a8984", "#2a78d6", "#c3c2b7", "#e34948"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def tidy(ax, grid_axis="y"):
    getattr(ax, f"{grid_axis}axis").grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)


# ---------------------------------------------------------------- A1
GAPS = []
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, task, key, metric, models in ((a, "task1", "logloss", "Task 1: log-loss (lower = better)", ["10 Dec model", "v2 model"]),
                                      (b, "task2", "control_mae_pp", "Task 2: control error, pp (lower = better)", ["WITHOUT load", "WITH load"])):
    for i, m in enumerate(models):
        d = R[task][m]["A1"][key]
        tr, va = d["training"]["mean"], d["validation_pooled"]
        ax.bar([i - 0.18], [tr], 0.34, color=TRAIN, edgecolor=SURFACE, linewidth=2, label="Training (matches seen)" if i == 0 else None)
        ax.bar([i + 0.18], [va], 0.34, color=VAL, edgecolor=SURFACE, linewidth=2, label="Validation (hidden match)" if i == 0 else None)
        for x, v in ((i - 0.18, tr), (i + 0.18, va)):
            ax.text(x, v, f"{v:.3f}" if task == "task1" else f"{v:.2f}", ha="center", va="bottom", fontsize=9.5)
        ax.text(i, va * 1.08, f"gap {100 * (va - tr) / tr:+.0f} %", ha="center", color=INK2, fontsize=9.5, fontweight="bold")
        GAPS.append(100 * (va - tr) / tr)
    ax.set_xticks(range(len(models)), models); ax.set_title(metric, loc="left", fontsize=11.5); tidy(ax)
    ax.set_ylim(0, max(R[task][m]["A1"][key]["validation_pooled"] for m in models) * 1.25)
fig.legend(*a.get_legend_handles_labels(), frameon=False, loc="upper right", ncol=2, fontsize=9.5)
fig.suptitle(f"A1. Training vs validation: small gaps ({min(GAPS):.0f}–{max(GAPS):.0f} %)", x=0.01, ha="left", fontsize=13)
fig.tight_layout(); fig.savefig(OUT / "overfit_A1_train_vs_validation.png"); plt.close(fig)

# ---------------------------------------------------------------- A2
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
c1 = R["task1"]["10 Dec model"]["A2"]
x = [c["C"] for c in c1]
a.plot(x, [c["training_logloss"] for c in c1], "o-", color=TRAIN, lw=2, ms=6, label="Training")
a.plot(x, [c["validation_logloss"] for c in c1], "o-", color=VAL, lw=2, ms=6, label="Validation")
a.axvline(0.01, color=INK2, ls=":", lw=1); a.text(0.012, 0.553, "chosen C = 0.01", va="center", fontsize=9.5, color=INK2)
a.set_xscale("log"); a.set_xlabel("C  (left = strong penalty, right = no penalty)"); a.set_ylabel("log-loss (lower = better)")
a.set_title("Task 1, 10 Dec model", loc="left", fontsize=11.5); tidy(a); a.legend(frameon=False, loc="lower left")
c2 = R["task2"]["WITHOUT load"]["A2"]
x2 = [c["alpha"] for c in c2]
b.plot(x2, [c["training_mae"] for c in c2], "o-", color=TRAIN, lw=2, ms=6, label="Training")
b.plot(x2, [c["validation_mae"] for c in c2], "o-", color=VAL, lw=2, ms=6, label="Validation")
b.axvline(100, color=INK2, ls=":", lw=1); b.text(80, 9.0, "chosen alpha = 100", ha="right", va="center", fontsize=9.5, color=INK2)
b.set_xscale("log"); b.set_xlabel("alpha  (left = no penalty, right = strong penalty)"); b.set_ylabel("control error, pp (lower = better)")
b.set_title("Task 2, WITHOUT load", loc="left", fontsize=11.5); tidy(b); b.legend(frameon=False, loc="upper left")
fig.suptitle("A2. Penalty curves: the chosen penalty sits at (Task 2) or next to (Task 1) the lowest validation error", x=0.01, ha="left", fontsize=13)
fig.tight_layout(); fig.savefig(OUT / "overfit_A2_penalty_curve.png"); plt.close(fig)

# ---------------------------------------------------------------- A3
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 6.2))
for ax, task, model, unit in ((a, "task1", "10 Dec model", "log-odds per sd"), (b, "task2", "WITH load", "pp per sd")):
    br = R[task][model]["A3"]["chosen_penalty"]["beta_by_round"]
    names = sorted(br, key=lambda n: np.mean(br[n]))
    for i, n in enumerate(names):
        v = np.array(br[n]); flips = abs(np.sign(v).sum()) < 6
        ax.plot([v.min(), v.max()], [i, i], color=WARN if flips else MUTED, lw=1.5)
        ax.scatter(v, [i] * 6, s=16, color=WARN if flips else VAL, zorder=3)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(names)), [n.replace("home_on_ball_x_", "± ") for n in names], fontsize=8.5)
    ax.set_xlabel(f"coefficient ({unit}), one dot per round"); tidy(ax, "x")
    k = len(R[task][model]["A3"]["chosen_penalty"]["clues_changing_sign"])
    ax.set_title(f"{'Task 1' if task == 'task1' else 'Task 2'}, {model}: {len(names) - k} of {len(names)} clues keep their sign",
                 loc="left", fontsize=11)
fig.suptitle("A3. Coefficients in the 6 rounds (red = changes sign between rounds)", x=0.01, ha="left", fontsize=13)
fig.tight_layout(); fig.savefig(OUT / "overfit_A3_coefficients.png"); plt.close(fig)

# ---------------------------------------------------------------- A4
fig, ax = plt.subplots(figsize=(8.5, 4))
for (task, model, label, color) in (("task1", "10 Dec model", "Task 1 clues (21)", VAL), ("task2", "WITHOUT load", "Task 2 clues (20)", "#eb6834")):
    f = np.cumsum(R[task][model]["A4"]["variance_fractions"])
    ax.plot(range(1, len(f) + 1), 100 * f, "o-", color=color, lw=2, ms=5, label=label)
    k = R[task][model]["A4"]["directions_for_90pct"]
    ax.annotate(f"{label.split(' clues')[0]}: {k} directions for 90 %", (k, 100 * f[k - 1]), xytext=(-150, 18) if task == "task2" else (30, -70),
                textcoords="offset points", fontsize=9.5, color=color, arrowprops={"arrowstyle": "-", "color": color, "lw": 0.8})
ax.axhline(90, color=INK2, ls=":", lw=1)
ax.set_xlabel("number of directions (principal components)"); ax.set_ylabel("variance explained, % (cumulative)")
ax.set_ylim(0, 102); ax.set_xticks(range(1, 22, 2)); tidy(ax); ax.legend(frameon=False, loc="lower right")
ax.set_title("A4. Spectrum: the clues are mostly different (1st direction only ~16 %)", loc="left", fontsize=12.5)
fig.tight_layout(); fig.savefig(OUT / "overfit_A4_spectrum.png"); plt.close(fig)
print("saved:", sorted(p.name for p in OUT.glob("overfit_*.png")))
