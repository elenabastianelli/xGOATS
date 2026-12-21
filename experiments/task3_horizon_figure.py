"""
Graph of experiments/task3_horizons.py (DESCRIPTIVE, not for the submission): figures/task3_horizons.png
  (a) AUC per left-out match (mean, band = lowest to highest match) by horizon, shots and fouls
  (b) event rate in the riskiest 2 % of moments vs the base rate, by horizon, with the 50 % a "yes" needs
Run from the repository root in xgoats-figures:  python experiments/task3_horizon_figure.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "outputs" / "task3" / "horizons.json").read_text())
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
COL = {"shot": "#2a78d6", "foul": "#eb6834"}
NAME = {"shot": "Shot (either team)", "foul": "Foul (either team)"}
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
H = sorted(int(h) for h in R["shot"])

fig, (a, b) = plt.subplots(1, 2, figsize=(12.5, 4.8))
for e in ("shot", "foul"):
    m = [R[e][str(h)]["auc_match_mean"] for h in H]
    lo = [R[e][str(h)]["auc_match_min"] for h in H]; hi = [R[e][str(h)]["auc_match_max"] for h in H]
    a.fill_between(H, lo, hi, color=COL[e], alpha=0.12, lw=0)
    a.plot(H, m, "o-", color=COL[e], lw=2, ms=6, markeredgecolor=SURFACE, markeredgewidth=1.2, label=NAME[e])
    a.annotate(f"{m[0]:.2f}", (H[0], m[0]), textcoords="offset points", xytext=(-6, 8), ha="right", fontsize=9, color=INK2)
    a.annotate(f"{m[-1]:.2f}", (H[-1], m[-1]), textcoords="offset points", xytext=(6, 4), fontsize=9, color=INK2)
a.axhline(0.5, color=INK2, ls=":", lw=1); a.text(H[0], 0.505, "coin flip", fontsize=9, color=INK2, va="bottom")
a.axvline(30, color=INK2, ls="--", lw=0.8); a.text(29.5, 0.92, "official task (30 s)", fontsize=8.5, color=INK2, ha="right")
a.set_ylim(0.35, 0.95); a.set_xticks(H, [f"{h} s" for h in H])
a.set_xlabel("forecast horizon: event within the next …"); a.set_ylabel("AUC, mean of the 6 left-out matches")
a.yaxis.grid(True, color=GRID); a.set_axisbelow(True); a.tick_params(length=0)
a.set_title("(a) Ranking power falls as the horizon grows\nband = lowest to highest match", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9, loc="lower left")

for e in ("shot", "foul"):
    top = [100 * R[e][str(h)]["top2_rate"] for h in H]; base = [100 * R[e][str(h)]["base_rate"] for h in H]
    b.plot(H, top, "o-", color=COL[e], lw=2, ms=6, markeredgecolor=SURFACE, markeredgewidth=1.2,
           label=f"{NAME[e]}: riskiest 2 % of moments")
    b.plot(H, base, "o--", color=COL[e], lw=1.2, ms=4, alpha=0.6, label=f"{NAME[e]}: all moments (base rate)")
b.axhline(50, color=INK2, lw=1); b.text(H[0], 51, "50 %: needed for a 'yes' to pay", fontsize=9, color=INK2, va="bottom")
b.set_ylim(0, 60); b.set_xticks(H, [f"{h} s" for h in H])
b.set_xlabel("forecast horizon: event within the next …"); b.set_ylabel("% of moments followed by the event")
b.yaxis.grid(True, color=GRID); b.set_axisbelow(True); b.tick_params(length=0)
b.set_title("(b) Even the riskiest moments stay far below 50 %", loc="left", fontsize=11)
b.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
fig.suptitle("Task 3, descriptive (not for the submission): the shorter the horizon, the better the ranking; "
             "1-s moments, each match left out once", x=0.01, ha="left", fontsize=11.5)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "task3_horizons.png", bbox_inches="tight"); plt.close(fig)
print("saved figures/task3_horizons.png")
