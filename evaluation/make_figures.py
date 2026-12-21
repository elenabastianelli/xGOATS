"""The figures of the documentation (docs/figures/*.png). Every number comes from the result files in evaluation/results/
(written by the evaluation scripts of this folder), from the pipeline outputs (outputs/windows, outputs/two_step), or,
for the hidden test match, from the competition leaderboard (values typed in below, with their date).
Usage, from the repository root, with matplotlib installed:  python evaluation/make_figures.py [OUT]
(default OUT: outputs/figures)"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, Rectangle, Circle, Arc, FancyArrowPatch

S = Path(__file__).resolve().parent
import os  # noqa: E402
# the repository root, with the pipeline outputs (outputs/windows*, outputs/two_step/evaluation.json)
REPO = S.parent
OUT = Path(__import__("sys").argv[1]) if len(__import__("sys").argv) > 1 else REPO / "outputs" / "figures"
HERE_FACTS = OUT / "chart_facts.json"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- style (dataviz reference palette)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
HOME, AWAY = "#257de0", "#f47230"          # the two teams (slots 1-2)
OURS = "#00b894"                          # our model (slot 3; blue/orange/aqua validated all-pairs)
OURS_LIGHT = "#8fdcc9"                    # earlier versions of our model (lighter step of the same hue)
BASE, BASE2 = "#9c9c9c", "#5f5f5f"         # simple baselines (neutral grays)
PITCH, PITCH_LINE = "#eef4ee", "#b7c9b7"

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "DejaVu Sans"], "font.size": 9, 
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.75,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlelocation": "left", "figure.dpi": 72, "savefig.dpi": 72,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
})
LW = 1.5        # 2 px line
MS = 6.5        # >= 8 px marker
RING = 1.5      # 2 px surface ring


def clean(ax, grid="y"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.75)
        ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", transparent=False, facecolor="white", dpi=220)
    plt.close(fig)


def rbar(ax, pos, length, thick, color, horizontal=False, base=0.0, r=3.0, alpha=1.0, zorder=3):
    """Bar with a 4 px (3 pt) rounded data end and a square baseline end. Axis limits must already be set."""
    if length == 0:
        return
    p0 = ax.transData.transform((0, 0)); p1 = ax.transData.transform((1, 1))
    ppx, ppy = abs(p1[0] - p0[0]), abs(p1[1] - p0[1])
    k = 0.5523
    if not horizontal:
        x0, x1, y0, y1 = pos - thick / 2, pos + thick / 2, base, base + length
        rx, ry = min(r / ppx, thick / 2), min(r / ppy, abs(length))
        s = np.sign(length)
        verts = [(x0, y0), (x0, y1 - s * ry), (x0, y1 - s * ry + s * k * ry), (x0 + rx - k * rx, y1), (x0 + rx, y1),
                 (x1 - rx, y1), (x1 - rx + k * rx, y1), (x1, y1 - s * ry + s * k * ry), (x1, y1 - s * ry), (x1, y0), (x0, y0)]
    else:
        y0, y1, x0, x1 = pos - thick / 2, pos + thick / 2, base, base + length
        rx, ry = min(r / ppx, abs(length)), min(r / ppy, thick / 2)
        s = np.sign(length)
        verts = [(x0, y0), (x1 - s * rx, y0), (x1 - s * rx + s * k * rx, y0), (x1, y0 + ry - k * ry), (x1, y0 + ry),
                 (x1, y1 - ry), (x1, y1 - ry + k * ry), (x1 - s * rx + s * k * rx, y1), (x1 - s * rx, y1), (x0, y1), (x0, y0)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4,
             MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=zorder))


def dot(ax, x, y, color, hollow=False, size=MS, zorder=4, **kw):
    ax.plot([x], [y], "o", ms=size, mfc="white" if hollow else color, mec=color if hollow else "white",
            mew=1.6 if hollow else RING, zorder=zorder, **kw)


def ylab(ax, text):
    ax.text(0, 1.04, text, transform=ax.transAxes, fontsize=8.3, color=INK2, ha="left", va="bottom")


# ---------------------------------------------------------------- data
T1 = json.loads((S / "results/task1.json").read_text())
T2 = json.loads((S / "results/task2_examples.json").read_text())["examples"]
EVAL = json.loads((S / "results/two_step_evaluation.json").read_text())   # pipeline/train_two_step.py --evaluate
LOMO = np.load(S / "results/task1_lomo_final.npz", allow_pickle=True)        # t1_final.py: final model, each match left out
V4 = json.loads((S / "results/v4.json").read_text())                          # edition 2 (v4 numbers, for comparison)
DESC = json.loads((S / "results/descriptive_v4.json").read_text())             # descriptive facts (did not change)
FIN1 = json.loads((S / "results/t1_final.json").read_text())                  # t1_final.py
FIN2 = json.loads((S / "results/t2_final.json").read_text())                  # t2_final.py
CHK2 = json.loads((S / "results/t2_checks.json").read_text())                 # t2_checks.py
EXF = json.loads((S / "results/extract_final.json").read_text())              # extract_final.py
MATCHES = ["J03WMX", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
WIN = {m: np.load(REPO / f"outputs/windows/{m}.npz") for m in MATCHES}
Y = np.concatenate([WIN[m]["task1_target"] for m in MATCHES])
P0 = np.concatenate([WIN[m]["p0"] for m in MATCHES]).astype(int)
IDS = list(LOMO["ids"])
MATCH = np.concatenate([np.full(len(WIN[m]["p0"]), m) for m in MATCHES])


def macro_f1(y, p):
    """Macro F1 over the two teams (labels 1 and 2), as the kit computes it; checked: pooled v4 = 0.7111."""
    out = []
    for c in (1, 2):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        out.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0)
    return float(np.mean(out))


def per_second(frames, p0):
    """1000 frame labels -> 40 second labels (team that had the ball for most of each second)."""
    keep = (np.asarray(frames).reshape(40, 25) == p0).mean(axis=1) > 0.5
    return np.where(keep, p0, 3 - p0)



# ---------------------------------------------------------------- unchanged charts of edition 2
# ================================================================ 1. the pitch: one real moment
def draw_pitch(ax, bounds):
    x0, x1, y0, y1 = bounds
    ax.add_patch(Rectangle((x0 - 3, y0 - 3), x1 - x0 + 6, y1 - y0 + 6, facecolor=PITCH, edgecolor="none", zorder=0))
    kw = dict(edgecolor=PITCH_LINE, facecolor="none", linewidth=1.0, zorder=1)
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, **kw))
    ax.plot([0, 0], [y0, y1], color=PITCH_LINE, lw=1.0, zorder=1)
    ax.add_patch(Circle((0, 0), 9.15, **kw))
    for sx in (-1, 1):
        gx = sx * x1
        ax.add_patch(Rectangle((gx - sx * 16.5 if sx > 0 else gx, -20.16), 16.5, 40.32, **kw))
        ax.add_patch(Rectangle((gx - sx * 5.5 if sx > 0 else gx, -9.16), 5.5, 18.32, **kw))
        ax.add_patch(Rectangle((gx if sx > 0 else gx - 2, -3.66), 2, 7.32, **kw))
    ax.set_xlim(x0 - 4, x1 + 4); ax.set_ylim(y0 - 4, y1 + 4)
    ax.set_aspect("equal"); ax.axis("off")


def players(ax, ex, size=8.5, ring=True):
    H, A, b = np.array(ex["home_xy"]), np.array(ex["away_xy"]), np.array(ex["ball_xy"])
    for xy, c in ((H, HOME), (A, AWAY)):
        ok = np.isfinite(xy).all(1)
        ax.plot(xy[ok, 0], xy[ok, 1], "o", ms=size, mfc=c, mec="white", mew=RING, zorder=5)
    ax.plot([b[0]], [b[1]], "o", ms=5.5, mfc="white", mec=INK, mew=1.4, zorder=7)
    return H, A, b


ex = T2["J03WPY_firstHalf_51736"]
bounds = ex["pitch_bounds"]
fig = plt.figure(figsize=(6.8, 4.75))
ax = fig.add_axes([0, 0, 1, 1])
draw_pitch(ax, bounds)
H, A, b = players(ax, ex)
# ball carrier: player of the team on the ball nearest to the ball
team = H if ex["p0"] == 1 else A
car = int(np.nanargmin(np.hypot(team[:, 0] - b[0], team[:, 1] - b[1])))
ax.annotate("the ball", xy=(b[0], b[1]), xytext=(12, 29), fontsize=8.5, color=INK, va="center",
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkA=2, shrinkB=4), zorder=8)
ax.annotate("home player\nnearest the ball", xy=(team[car, 0], team[car, 1]),
            xytext=(11, 15), fontsize=8.5, color=INK, ha="left", va="center",
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkA=2, shrinkB=5), zorder=8)
# which way each team attacks: the goalkeeper is the player farthest from his team's median x
ax.set_ylim(-45, 38)
for mx, label, c, yy in ((ex["home_mean_x"], "home team attacks this way", HOME, -38.8), (ex["away_mean_x"], "away team attacks this way", AWAY, -43)):
    mx = np.array(mx); gk = int(np.nanargmax(np.abs(mx - np.nanmedian(mx))))
    direction = -np.sign(mx[gk] - np.nanmedian(mx))         # +1 = attacks to the right
    x_a, x_b = (-6, 10) if direction > 0 else (10, -6)
    ax.annotate("", xy=(x_b, yy), xytext=(x_a, yy), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6), zorder=6)
    ax.text(13, yy, label, ha="left", va="center", fontsize=8.5, color=INK)
save(fig, "pitch_moment")

# ================================================================ 2. pitch control (Voronoi) of the same moment
fig = plt.figure(figsize=(6.8, 4.45))
ax = fig.add_axes([0, 0, 1, 1])
draw_pitch(ax, bounds)
x0, x1, y0, y1 = bounds
gx, gy = np.meshgrid(np.arange(x0 + .1, x1, .2), np.arange(y0 + .1, y1, .2))
Hh = H[np.isfinite(H).all(1)]; Aa = A[np.isfinite(A).all(1)]
dh = np.min(np.hypot(gx[..., None] - Hh[:, 0], gy[..., None] - Hh[:, 1]), axis=-1)
da = np.min(np.hypot(gx[..., None] - Aa[:, 0], gy[..., None] - Aa[:, 1]), axis=-1)
img = np.zeros(gx.shape + (4,))
hc = np.array(matplotlib.colors.to_rgba(HOME)); ac = np.array(matplotlib.colors.to_rgba(AWAY))
img[dh < da] = hc; img[dh >= da] = ac
img[..., 3] = 0.28
ax.imshow(img, extent=(x0, x1, y0, y1), origin="lower", zorder=2, interpolation="nearest")
players(ax, ex)
share = float(np.mean(dh < da))
save(fig, "pitch_control")

# ================================================================ 3. the three questions: strips and curve
def strip(ax, y, labels, h=0.62, gap_pt=1.5):
    p0 = ax.transData.transform((0, 0)); p1 = ax.transData.transform((1, 1))
    g = gap_pt / abs(p1[0] - p0[0])
    for s, lab in enumerate(labels):
        ax.add_patch(Rectangle((s + g / 2, y - h / 2), 1 - g, h, facecolor=HOME if lab == 1 else AWAY,
                               edgecolor="none", zorder=3))


wid1 = "J03WPY_firstHalf_69877"
i1 = IDS.index(wid1)
truth1 = per_second(Y[i1], P0[i1])
fig = plt.figure(figsize=(6.8, 1.05))
ax = fig.add_axes([0.02, 0.24, 0.96, 0.56])
ax.set_xlim(-0.3, 40.3); ax.set_ylim(-0.5, 0.5)
strip(ax, 0, truth1)
ax.set_yticks([]); clean(ax, grid=None); ax.spines["bottom"].set_visible(False)
ax.set_xticks([0, 10, 20, 30, 40]); ax.set_xticklabels(["now", "10 s", "20 s", "30 s", "40 s"])
ax.tick_params(axis="x", pad=3)
fig.text(0.02, 0.92, "Observed possession in each of the 40 seconds after one cutoff (one cell per second; blue = home, orange = away)",
         fontsize=8.5, color=INK, va="top")
save(fig, "task1_strip")

ex2 = T2["J03WPY_firstHalf_51736"]
t = (np.arange(1000) + 1) / 25
fig = plt.figure(figsize=(6.8, 2.1))
ax = fig.add_axes([0.08, 0.16, 0.82, 0.66])
ax.plot(np.r_[0, t], 100 * np.r_[ex2["now_home"], ex2["truth_home"]], color=INK, lw=LW)
ax.axhline(50, color=INK2, lw=1.1, ls=(0, (6, 4)), zorder=1)
ax.text(40.5, 50, "half the\npitch", fontsize=8, color=INK2, va="center")
ax.set_xlim(0, 40); ax.set_ylim(25, 70); ax.set_yticks([30, 40, 50, 60, 70])
ax.set_yticklabels(["30 %", "40 %", "50 %", "60 %", "70 %"])
ax.set_xticks([0, 10, 20, 30, 40]); ax.set_xticklabels(["now", "10 s", "20 s", "30 s", "40 s"])
clean(ax)
fig.text(0.02, 0.93, "Observed home pitch control over the 40 seconds after one cutoff",
         fontsize=8.5, color=INK, va="top")
save(fig, "task2_curve")

# ================================================================ 4. Task 1: keeping the ball, second by second
keep = 100 * np.array(T1["keep_by_second"])
fig = plt.figure(figsize=(6.8, 2.5))
ax = fig.add_axes([0.08, 0.12, 0.78, 0.74])
sec = np.arange(1, 41) - 0.5
ax.plot(sec, keep, color=INK, lw=LW)
ax.set_xlim(0, 40); ax.set_ylim(50, 100)
ax.set_yticks([50, 60, 70, 80, 90, 100]); ax.set_yticklabels([f"{v} %" for v in (50, 60, 70, 80, 90, 100)])
ax.set_xticks([0, 10, 20, 30, 40]); ax.set_xticklabels(["now", "10 s", "20 s", "30 s", "40 s"])
clean(ax)
for s_ in (5, 20, 39):
    dot(ax, sec[s_ - 1 if s_ < 39 else 39], keep[s_ - 1 if s_ < 39 else 39], INK)
ax.annotate(f"after 5 s: {keep[4]:.0f} %", xy=(sec[4], keep[4]), xytext=(8, 93), fontsize=8.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkB=5))
ax.annotate(f"after 20 s: {keep[19]:.0f} %", xy=(sec[19], keep[19]), xytext=(21, 76), fontsize=8.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkB=5))
ax.text(40.6, keep[39], f"after 40 s:\n{keep[39]:.0f} %", fontsize=8.5, color=INK, va="center")
ylab(ax, "share of cutoffs at which the team in possession at the cutoff has the ball")
save(fig, "keep_curve")

# ================================================================ 5. Task 1: how many changes in 40 s
hist = np.array(T1["changes_hist"])
pct = 100 * hist / hist.sum()
fig = plt.figure(figsize=(6.8, 2.4))
ax = fig.add_axes([0.08, 0.2, 0.9, 0.7])
ax.set_xlim(-0.7, len(hist) - 0.3); ax.set_ylim(0, 22)
for k, v in enumerate(pct):
    rbar(ax, k, v, 0.62, BASE2)
    ax.text(k, v + 0.5, f"{v:.0f} %", ha="center", va="bottom", fontsize=8, color=INK, zorder=5,
            bbox=dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none"))
mean = T1["real_changes_mean"]
ax.axvline(mean, color=INK2, lw=1.1, ls=(0, (6, 4)), zorder=2)
ax.text(mean + 0.12, 21.2, f"average: {mean:.2f} changes", fontsize=8.5, color=INK, va="top")
ax.set_xticks(range(len(hist)))
ax.set_yticks([0, 5, 10, 15, 20]); ax.set_yticklabels(["0 %", "5 %", "10 %", "15 %", "20 %"])
ax.set_xlabel("number of possession changes in the 40 s after the cutoff", color=INK2)
clean(ax)
save(fig, "changes_hist")


# ================================================================ 7. Task 1: role of the ball carrier (descriptive)
roles = [("goalkeeper", 95, 11.6), ("defender", 93, 42.7), ("midfielder", 82, 24.0), ("forward", 60, 21.6)]
fig = plt.figure(figsize=(6.8, 1.55))
ax = fig.add_axes([0.25, 0.06, 0.66, 0.88])
ax.set_xlim(0, 100); ax.set_ylim(len(roles) - 0.5, -0.5)
for j, (r_, v, _) in enumerate(roles):
    rbar(ax, j, v, 0.55, BASE2, horizontal=True)
    ax.text(v + 1.2, j, f"{v} %", va="center", fontsize=8.5, color=INK)
ax.set_yticks(range(len(roles))); ax.set_yticklabels([f"carrier: {r_}" for r_, _, _ in roles], color=INK)
ax.set_xticks([]); clean(ax, grid=None); ax.spines["bottom"].set_visible(False)
save(fig, "role")


# ---------------------------------------------------------------- NEW: defenders behind the ball (descriptive)
db = DESC["d_behind"]
ks = [k for k in range(11) if db[str(k)]["n"] >= 10]
fig = plt.figure(figsize=(6.8, 2.35))
ax = fig.add_axes([0.08, 0.2, 0.9, 0.66])
ax.set_xlim(-0.6, 10.6); ax.set_ylim(0, 100)
for k in ks:
    v = 100 * db[str(k)]["keep5"]
    rbar(ax, k, v, 0.62, BASE2 if k < 10 else INK)
    ax.text(k, v + 2, f"{v:.0f} %", ha="center", va="bottom", fontsize=7.8, color=INK)
ax.set_xticks(ks); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(["0 %", "25 %", "50 %", "75 %", "100 %"])
ax.set_xlabel("defending outfield players goal-side of the ball", color=INK2)
ylab(ax, "share of cutoffs with possession retained 5 s later")
clean(ax)
save(fig, "d_behind")


# ---------------------------------------------------------------- NEW: the S-shaped curve of logistic regression (half width)
z = np.linspace(-6, 6, 241)
fig = plt.figure(figsize=(3.4, 2.55))
ax = fig.add_axes([0.15, 0.2, 0.8, 0.68])
ax.plot(z, 100 / (1 + np.exp(-z)), color=OURS, lw=LW + 0.4)
ax.axhline(50, color=INK2, lw=1.0, ls=(0, (6, 4)), zorder=1); ax.axvline(0, color=AXIS, lw=0.75, zorder=1)
for zz, xt, yt in ((-2, -5.6, 30), (0, 0.6, 40), (2, -3.5, 92)):
    pp = 100 / (1 + np.exp(-zz)); dot(ax, zz, pp, INK, zorder=6)
    lab = ("z = 0" if zz == 0 else f"z = {zz:+d}".replace("-", "−")) + f" → {pp:.0f} %"
    ax.annotate(lab, xy=(zz, pp), xytext=(xt, yt), fontsize=7.8, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkB=4))
ax.set_xlim(-6, 6); ax.set_ylim(0, 100); ax.set_yticks([0, 50, 100]); ax.set_yticklabels(["0 %", "50 %", "100 %"])
ax.set_xticks([-6, -3, 0, 3, 6]); ax.set_xticklabels(["−6", "−3", "0", "+3", "+6"])
ax.set_xlabel("linear predictor z", color=INK2, fontsize=8)
ylab(ax, "probability q = σ(z)")
clean(ax)
save(fig, "sigmoid")


# ================================================================ 17. Task 3: when is "yes" worth it?
p = np.linspace(0, 1, 101)
fig = plt.figure(figsize=(6.8, 2.45))
ax = fig.add_axes([0.07, 0.16, 0.64, 0.72])
ax.plot(100 * p, 3 - 4 * p, color=BASE2, lw=LW, zorder=3)
ax.plot(100 * p, 4 * p - 1, color=OURS, lw=LW, zorder=3)
ax.axvline(50, color=INK2, lw=1.1, ls=(0, (6, 4)), zorder=2)
ax.axhline(0, color=AXIS, lw=0.75)
ax.text(51.5, 2.75, "break-even: 50 %", fontsize=8.3, color=INK)
for pp, lab, dy in ((0.155, "base rate:\n16 %", -0.75), (0.32, "highest-risk moments\nidentified: about 32 %", 1.55)):
    dot(ax, 100 * pp, 4 * pp - 1, OURS, zorder=6)
    xt, yt = ((3, 1.25) if pp > 0.2 else (21, -0.68))
    ax.annotate(lab, xy=(100 * pp, 4 * pp - 1), xytext=(xt, yt), va="center",
                fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkB=5))
ax.set_xlim(0, 100); ax.set_ylim(-1.2, 3.2)
ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(["0 %", "25 %", "50 %", "75 %", "100 %"])
ax.set_xlabel("true probability of a shot within 30 s", color=INK2)
ylab(ax, "expected points per window")
clean(ax)
for yy, c, lab in ((0.8, BASE2, "answer “no shot”"), (0.69, OURS, "answer “shot”")):
    fig.lines.append(matplotlib.lines.Line2D([0.74, 0.78], [yy, yy], transform=fig.transFigure, color=c, lw=LW))
    fig.text(0.79, yy, lab, fontsize=8.3, color=INK, va="center")
save(fig, "task3_points")

# ================================================================ 18. Task 3: how far ahead can we see?
hz = ["5 s", "10 s", "15 s", "20 s", "30 s"]
base_rate = [3.3, 6.2, 8.9, 11.4, 15.5]
risky = [25, 23, 25, 26, 27]
fig = plt.figure(figsize=(6.8, 2.2))
ax = fig.add_axes([0.07, 0.12, 0.67, 0.76])
ax.set_xlim(-0.6, 4.6); ax.set_ylim(0, 60)
for j in range(5):
    rbar(ax, j - 0.16, base_rate[j], 0.28, BASE)
    rbar(ax, j + 0.16, risky[j], 0.28, OURS)
    ax.text(j - 0.16, base_rate[j] + 1, f"{base_rate[j]:.0f} %", ha="center", fontsize=7.8, color=INK2)
    ax.text(j + 0.16, risky[j] + 1, f"{risky[j]} %", ha="center", fontsize=7.8, color=INK)
ax.axhline(50, color=INK2, lw=1.1, ls=(0, (6, 4)))
ax.text(4.6, 51, "break-even for “yes”: 50 %", ha="right", fontsize=8.3, color=INK)
ax.set_xticks(range(5)); ax.set_xticklabels([f"within {h}" for h in hz])
ax.set_yticks([0, 25, 50]); ax.set_yticklabels(["0 %", "25 %", "50 %"])
ylab(ax, "share of moments followed by a shot")
clean(ax)
for yy, c, lab in ((0.8, BASE, "all moments"), (0.69, OURS, "top 2 % by\npredicted risk")):
    fig.patches.append(matplotlib.patches.Rectangle((0.765, yy - 0.025), 0.022, 0.05, transform=fig.transFigure, color=c))
    fig.text(0.795, yy, lab, fontsize=8.3, color=INK, va="center")
save(fig, "task3_horizons")

# ================================================================ 19. Task 3 facts: shots and fouls per starting player
roles3 = ["defenders", "midfielders", "forwards"]
shots_pp, fouls_pp = [0.4, 1.3, 2.8], [0.9, 1.0, 2.1]   # experiments/task3_descriptive_facts.py (45 / 58 / 17 starters)
fig = plt.figure(figsize=(6.8, 1.45))
for j, (ttl, vals) in enumerate((("Shots per starting player (6 matches)", shots_pp),
                                 ("Fouls per starting player (6 matches)", fouls_pp))):
    ax = fig.add_axes([0.13 + j * 0.47, 0.05, 0.33, 0.72])
    ax.set_xlim(0, 3.2); ax.set_ylim(2.5, -0.5)
    for r, v in enumerate(vals):
        rbar(ax, r, v, 0.56, BASE2, horizontal=True)
        ax.text(v + 0.06, r, f"{v:.1f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(3)); ax.set_yticklabels(roles3, color=INK, fontsize=8.3)
    ax.set_xticks([]); clean(ax, grid=None); ax.spines["bottom"].set_visible(False)
    ax.set_title(ttl, fontsize=8.5, color=INK, loc="left", pad=6, weight="bold")
save(fig, "task3_roles")


# ================================================================ C. raw vs smoothed acceleration of one player
sg = json.loads((S / "results/task2_examples.json").read_text())["sg_example"]
fig = plt.figure(figsize=(6.8, 2.9))
for j, (tt_, aa, c, ttl) in enumerate(((sg["t_raw"], sg["acc_raw"], BASE2,
                                        f"Raw finite differences (mean |a| = {np.nanmean(np.abs(np.array(sg['acc_raw'], float))):.1f} m/s²)"),
                                       (sg["t_sg"], sg["acc_sg"], OURS,
                                        f"Savitzky–Golay derivative (mean |a| = {np.nanmean(np.abs(np.array(sg['acc_sg'], float))):.1f} m/s²)"))):
    ax = fig.add_axes([0.08, 0.57 - j * 0.45, 0.9, 0.32])
    ax.plot(np.array(tt_) - 24, np.array(aa, float), color=c, lw=1.0 if j == 0 else LW)
    ax.axhline(0, color=AXIS, lw=0.75)
    ax.set_xlim(-24, 0); ax.set_ylim(-20, 20); ax.set_yticks([-20, 0, 20])
    ax.set_xticks([-24, -20, -15, -10, -5, 0])
    ax.set_xticklabels(["", "20 s before", "15 s", "10 s", "5 s", "now"] if j == 1 else [])
    clean(ax)
    ax.set_title(ttl, fontsize=8.3, color=INK, loc="left", pad=4, weight="bold")
fig.text(0.005, 0.5, "acceleration (m/s²)", rotation=90, va="center", fontsize=7.8, color=INK2)
save(fig, "smoothing")


# ================================================================================================ EDITION 3 CHARTS
F1F, F1P = FIN1["final"], FIN1["persistence"]
V4T1, V4T2 = V4["task1"]["v4"], V4["task2"]["v4"]
XB = np.arange(4)
BANDS = ["0–10 s", "10–20 s", "20–30 s", "30–40 s"]


def legend_line(fig, x, y, color, label, ls="-", lw=LW):
    fig.lines.append(matplotlib.lines.Line2D([x, x + 0.04], [y, y], transform=fig.transFigure, color=color, lw=lw, ls=ls))
    fig.text(x + 0.05, y, label, fontsize=8.3, color=INK, va="center")


def legend_dot(fig, x, y, color, label, hollow=False):
    fig.patches.append(matplotlib.patches.Circle((x, y), 0.009, transform=fig.transFigure,
                                                 facecolor="white" if hollow else color, edgecolor=color, lw=1.4))
    fig.text(x + 0.018, y, label, fontsize=8.3, color=INK, va="center")


def legend_box(fig, x, y, color, label):
    fig.patches.append(matplotlib.patches.Rectangle((x, y - 0.014), 0.018, 0.028, transform=fig.transFigure, color=color))
    fig.text(x + 0.026, y, label, fontsize=8.1, color=INK, va="center")


# ---------------------------------------------------------------- Q1 Step 2: the tempo (average of 5 and 10 min) and k
tv = EXF["tempo_vs_changes"]
tempo = np.array(tv["tempo"]); ch = np.array(tv["changes"]); K_ALL = tv["k_all6"]
edges = np.quantile(tempo, np.linspace(0, 1, 9))
mids, means_ = [], []
for a_, b_ in zip(edges[:-1], edges[1:]):
    sel = (tempo >= a_) & (tempo <= b_)
    mids.append(np.median(tempo[sel])); means_.append(ch[sel].mean())
fig = plt.figure(figsize=(6.8, 2.9))
ax = fig.add_axes([0.06, 0.16, 0.68, 0.74])
rng = np.random.default_rng(0)
ax.plot(tempo, ch + rng.uniform(-0.25, 0.25, len(ch)), "o", ms=2.2, color=BASE, alpha=0.35, mew=0, zorder=2)
xs = np.linspace(1.5, 11, 50)
ax.plot(xs, K_ALL * xs, color=OURS, lw=LW, zorder=3)
for x_, y_ in zip(mids, means_):
    dot(ax, x_, y_, INK, zorder=5)
ax.set_xlim(1.5, 11); ax.set_ylim(-0.5, 10)
ax.set_xlabel("tempo: possession changes per minute of play (mean of the last 5 and 10 min)", color=INK2)
ylab(ax, "possession changes in the next 40 s")
clean(ax, grid="both")
fig.text(0.76, 0.86, "Legend", fontsize=8.5, color=INK, weight="bold", va="top")
lx = 0.765
fig.patches.append(matplotlib.patches.Circle((lx + 0.006, 0.755), 0.008, transform=fig.transFigure, color=BASE, alpha=0.6))
fig.text(lx + 0.025, 0.755, "one cutoff\n(1,839 in total)", fontsize=8, color=INK2, va="center")
fig.patches.append(matplotlib.patches.Circle((lx + 0.006, 0.62), 0.011, transform=fig.transFigure, color=INK))
fig.text(lx + 0.025, 0.62, "mean within a\ntempo octile", fontsize=8, color=INK2, va="center")
fig.lines.append(matplotlib.lines.Line2D([lx - 0.005, lx + 0.018], [0.485, 0.485], transform=fig.transFigure, color=OURS, lw=LW))
fig.text(lx + 0.025, 0.485, f"fitted rule:\nN = {K_ALL:.2f} × tempo", fontsize=8, color=INK2, va="center")
save(fig, "tempo")

# ---------------------------------------------------------------- Q1: what the clues push (final weights, all 6 matches)
W = np.load(REPO / "submission/task1_two_step.npz")
c10 = W["coef"][:10].mean(axis=0); c40 = W["coef"][20:40].mean(axis=0)
CLUE_LABELS = ["PC1: ball secure, team-mates close", "PC2: ball airborne or loose, fast",
               "PC3: settled possession", "PC4: ball central, away from lines",
               "PC5: recent turnovers, space available", "PC6: rising pressure on the carrier",
               "Long-pass share (current half)", "Short-pass share (current half)",
               "Defenders goal-side of the ball", "Attackers ahead of the ball",
               "Carrier depth (more advanced)", "Carrier is the goalkeeper", "Carrier width"]
order = np.argsort(-np.maximum(np.abs(c10), np.abs(c40)))
fig = plt.figure(figsize=(6.8, 3.7))
for j, (cc, ttl) in enumerate(((c10, "Seconds 1–10"), (c40, "Seconds 21–40"))):
    ax = fig.add_axes([0.445 + j * 0.285, 0.09, 0.245, 0.83])
    ax.set_xlim(-0.19, 0.19); ax.set_ylim(len(order) - 0.5, -0.5)
    for r, o in enumerate(order):
        v_ = cc[o]
        rbar(ax, r, v_, 0.58, OURS if v_ > 0 else BASE2, horizontal=True)
        if abs(v_) >= 0.05:
            ax.text(v_ + (0.007 if v_ > 0 else -0.007), r, f"{v_:+.2f}".replace("-", "−"), va="center",
                    ha="left" if v_ > 0 else "right", fontsize=7.4, color=INK)
    ax.axvline(0, color=AXIS, lw=0.75)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([CLUE_LABELS[o] for o in order] if j == 0 else [], color=INK, fontsize=7.9)
    ax.set_xticks([-0.15, 0, 0.15]); ax.set_xticklabels(["−0.15", "0", "+0.15"], fontsize=7.8)
    clean(ax, grid="x"); ax.spines["bottom"].set_visible(False)
    ax.set_title(ttl, fontsize=8.5, color=INK, loc="left", pad=5, weight="bold")
fig.text(0.445, 0.015, "◀ towards loss", fontsize=7.8, color=INK2)
fig.text(0.975, 0.015, "towards retention ▶", fontsize=7.8, color=INK2, ha="right")
save(fig, "clues")

# ---------------------------------------------------------------- Q1: long passes (descriptive, half width)
fig = plt.figure(figsize=(3.4, 2.3))
ax = fig.add_axes([0.14, 0.2, 0.84, 0.6])
v_ = 100 * np.array(DESC["long_pass"]["keep_21_40"])
ax.set_xlim(-0.6, 4.6); ax.set_ylim(0, 100)
for g_ in range(5):
    rbar(ax, g_, v_[g_], 0.6, OURS if g_ == 4 else BASE2)
    ax.text(g_, v_[g_] + 2, f"{v_[g_]:.0f} %", ha="center", va="bottom", fontsize=7.8, color=INK)
ax.set_xticks(range(5)); ax.set_xticklabels(["lowest", "", "", "", "highest"], fontsize=7.6)
ax.set_yticks([0, 50, 100]); ax.set_yticklabels(["0 %", "50 %", "100 %"])
clean(ax)
ax.set_title("Long-pass share, team in possession", fontsize=8, color=INK, loc="left", pad=16, weight="bold")
ax.text(0, 1.03, "share of seconds 21–40 with possession retained", transform=ax.transAxes, fontsize=7.6, color=INK2, va="bottom")
save(fig, "longpass")

# ---------------------------------------------------------------- Q1: how much the 6 themes keep (weighted PCA)
sv2 = np.load(S / "results/pca_sv2_all6.npy")
pshare = 100 * sv2[:6] / sv2.sum(); cum = np.cumsum(pshare)
fig = plt.figure(figsize=(6.8, 1.9))
ax = fig.add_axes([0.07, 0.2, 0.62, 0.64])
ax.set_xlim(-0.6, 5.6); ax.set_ylim(0, 100)
for k in range(6):
    rbar(ax, k, cum[k] - pshare[k], 0.6, OURS_LIGHT)
    rbar(ax, k, pshare[k], 0.6, OURS, base=cum[k] - pshare[k])
    ax.text(k, cum[k] + 2.5, f"{cum[k]:.0f} %", ha="center", fontsize=7.8, color=INK)
ax.set_xticks(range(6)); ax.set_xticklabels([f"PC{k + 1}" for k in range(6)])
ax.set_yticks([0, 50, 100]); ax.set_yticklabels(["0 %", "50 %", "100 %"])
ylab(ax, "cumulative share of the (weighted) variance of the 24 game-state features")
clean(ax)
for yy, c, lab in ((0.72, OURS, "added by this component"), (0.56, OURS_LIGHT, "previous components")):
    fig.patches.append(matplotlib.patches.Rectangle((0.73, yy - 0.04), 0.02, 0.08, transform=fig.transFigure, color=c))
    fig.text(0.76, yy, lab, fontsize=8, color=INK, va="center")
save(fig, "pca_var")

# ---------------------------------------------------------------- Q1: training attention by tempo (NEW)
wt = EXF["weights_by_tempo_fifth"]
wshare = 100 * np.array(wt["share_reg"]); rngs = wt["tempo_range"]
fig = plt.figure(figsize=(6.8, 2.45))
ax = fig.add_axes([0.08, 0.25, 0.66, 0.6])
ax.set_xlim(-0.6, 4.6); ax.set_ylim(0, 50)
for k in range(5):
    rbar(ax, k, wshare[k], 0.6, OURS if k == 4 else BASE2)
    ax.text(k, wshare[k] + 1.2, f"{wshare[k]:.0f} %", ha="center", va="bottom", fontsize=8, color=INK)
ax.axhline(20, color=INK2, lw=1.1, ls=(0, (6, 4)), zorder=2)
ax.text(4.62, 20, "uniform\nweighting", fontsize=8, color=INK2, va="center")
ax.set_xticks(range(5))
ax.set_xticklabels([f"lowest tempo\n{rngs[0][0]:.1f}–{rngs[0][1]:.1f}"] + [f"{a:.1f}–{b:.1f}" for a, b in rngs[1:4]]
                   + [f"highest tempo\n{rngs[4][0]:.1f}–{rngs[4][1]:.1f}"], fontsize=7.8)
ax.set_yticks([0, 10, 20, 30, 40, 50]); ax.set_yticklabels([f"{v} %" for v in (0, 10, 20, 30, 40, 50)])
ax.set_xlabel("training cutoffs grouped into tempo quintiles (possession changes per minute of play)", color=INK2, fontsize=8)
ylab(ax, "share of the total sample weight")
clean(ax)
save(fig, "weights_tempo")

# ---------------------------------------------------------------- Q1 Step 3: the average keep chance and the threshold (NEW)
qm = 100 * np.array(EXF["q_mean_by_second"])
thr = np.where(np.arange(40) < 10, 58, np.where(np.arange(40) < 25, 56, 55))
fig = plt.figure(figsize=(6.8, 2.5))
ax = fig.add_axes([0.08, 0.14, 0.66, 0.72])
sec = np.arange(40) + 0.5
ax.plot(sec, qm, color=OURS, lw=LW, zorder=3)
ax.step(np.r_[0, np.arange(1, 41)], np.r_[thr[0], thr], where="pre", color=INK, lw=1.3, zorder=4)
ax.set_xlim(0, 40); ax.set_ylim(50, 100)
ax.set_yticks([50, 60, 70, 80, 90, 100]); ax.set_yticklabels([f"{v} %" for v in (50, 60, 70, 80, 90, 100)])
ax.set_xticks([0, 10, 20, 30, 40]); ax.set_xticklabels(["now", "10 s", "20 s", "30 s", "40 s"])
ax.text(1, 61.5, "58 %", fontsize=8, color=INK); ax.text(11, 59.3, "56 %", fontsize=8, color=INK); ax.text(26, 51.8, "55 %", fontsize=8, color=INK)
ylab(ax, "stage-1 retention probability (after 3-s smoothing)")
clean(ax)
legend_line(fig, 0.77, 0.78, OURS, "mean over all\ncutoffs")
legend_line(fig, 0.77, 0.6, INK, "first-change\nthreshold θ", lw=1.3)
save(fig, "threshold")


# ---------------------------------------------------------------- Q1: examples (final model, each match left out)
def strip_(ax, y, labels, h=0.62, gap_pt=1.5):
    strip(ax, y, labels, h, gap_pt)


import importlib.util as _iu  # noqa: E402
__import__("sys").path.insert(0, str(REPO / "submission"))
_sp = _iu.spec_from_file_location("two_step_final", REPO / "submission/two_step.py")
TS = _iu.module_from_spec(_sp); _sp.loader.exec_module(TS)
THR = np.where(np.arange(40) < 10, 0.58, np.where(np.arange(40) < 25, 0.56, 0.55))


def example(wid, name, title):
    i = IDS.index(wid)
    q = LOMO["Q"][i]; n = int(LOMO["N"][i]); p0 = int(P0[i])
    truth = per_second(Y[i], p0); pred = per_second(LOMO["LAB"][i], p0)
    fig = plt.figure(figsize=(6.8, 2.6))
    ax = fig.add_axes([0.2, 0.47, 0.78, 0.44])
    ax.plot(np.arange(40) + 0.5, 100 * q, color=OURS, lw=LW)
    ax.step(np.r_[0, np.arange(1, 41)], 100 * np.r_[THR[0], THR], where="pre", color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.set_xlim(-0.3, 40.3); ax.set_ylim(0, 100); ax.set_yticks([0, 50, 100])
    ax.set_yticklabels(["0 %", "50 %", "100 %"])
    ax.set_xticks([0, 10, 20, 30, 40]); ax.set_xticklabels([])
    clean(ax)
    team = "home" if p0 == 1 else "away"
    fig.text(0.02, 0.86, f"Stage 1:\nprobability that\nthe {team} team\nretains possession", fontsize=8.3, color=INK, va="top")
    ax2 = fig.add_axes([0.2, 0.08, 0.78, 0.33])
    ax2.set_xlim(-0.3, 40.3); ax2.set_ylim(-0.5, 2.5)
    rows = [("Persistence", np.full(40, p0)), (f"Forecast ({n} changes)", pred), ("Observed", truth)]
    for r, (lab, seq) in enumerate(rows):
        strip(ax2, 2 - r, seq, h=0.66)
        fig.text(0.02, ax2.get_position().y0 + ax2.get_position().height * (2 - r + 0.5) / 3, lab,
                 fontsize=8.3, color=INK, va="center", weight="bold" if r == 2 else "normal")
    ax2.set_yticks([]); clean(ax2, grid=None); ax2.spines["bottom"].set_visible(False)
    ax2.set_xticks([0, 10, 20, 30, 40]); ax2.set_xticklabels(["now", "10 s", "20 s", "30 s", "40 s"])
    acc = np.mean(Y[i] == LOMO["LAB"][i]); pacc = np.mean(Y[i] == p0)
    fig.text(0.2, 0.965, title, fontsize=8.8, color=INK, weight="bold", va="top")
    save(fig, name)
    below = np.flatnonzero(q < THR)
    return dict(acc=float(acc), pacc=float(pacc), n=n, real=int(np.sum(np.diff(Y[i]) != 0)), team=team,
                real_sec=int(np.sum(np.diff(truth) != 0)), first_below=int(below[0]) + 1 if len(below) else None,
                pred_sec=int(np.sum(np.diff(pred) != 0)), q_last=float(q[-1]), q_min=float(q.min()))


EX_GOOD = example("J03WOH_firstHalf_32027", "example_good", "Example A: a favourable case")
EX_TYP = example("J03WPY_firstHalf_68552", "example_typical", "Example B: a typical case")


def placement(wid, name):
    i = IDS.index(wid); q = LOMO["Q"][i]; n = int(LOMO["N"][i]); p0 = int(P0[i])
    old = np.where(TS.decode(q[None], [n])[0], p0, 3 - p0); hyb = np.where(TS.decode_hybrid(q, n), p0, 3 - p0)
    truth = per_second(Y[i], p0)
    fig = plt.figure(figsize=(6.8, 2.75))
    ax = fig.add_axes([0.25, 0.5, 0.73, 0.4])
    ax.plot(np.arange(40) + 0.5, 100 * q, color=OURS, lw=LW)
    ax.step(np.r_[0, np.arange(1, 41)], 100 * np.r_[THR[0], THR], where="pre", color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)
    first = int(np.flatnonzero(q < THR)[0])
    dot(ax, first + 0.5, 100 * q[first], INK, zorder=6)
    ax.annotate("first second below the threshold", xy=(first + 0.5, 100 * q[first]), xytext=(first + 4, 18), fontsize=8,
                color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkB=4))
    ax.set_xlim(-0.3, 40.3); ax.set_ylim(0, 100); ax.set_yticks([0, 50, 100]); ax.set_yticklabels(["0 %", "50 %", "100 %"])
    ax.set_xticks([0, 10, 20, 30, 40]); ax.set_xticklabels([])
    clean(ax)
    team = "home" if p0 == 1 else "away"
    fig.text(0.02, 0.88, f"Stage 1:\nprobability that\nthe {team} team\nretains possession", fontsize=8.3, color=INK, va="top")
    ax2 = fig.add_axes([0.25, 0.08, 0.73, 0.36])
    ax2.set_xlim(-0.3, 40.3); ax2.set_ylim(-0.5, 2.5)
    rows = [("Exact decoding", old), ("Hybrid decoding", hyb), ("Observed", truth)]
    for r, (lab, seq) in enumerate(rows):
        strip(ax2, 2 - r, seq, h=0.66)
        acc = np.mean(seq == truth) if r < 2 else None
        fig.text(0.02, ax2.get_position().y0 + ax2.get_position().height * (2 - r + 0.5) / 3,
                 lab + (f"\n{100 * acc:.0f} % of seconds correct" if acc is not None else ""), fontsize=8.1, color=INK,
                 va="center", weight="bold" if r == 2 else "normal")
    ax2.set_yticks([]); clean(ax2, grid=None); ax2.spines["bottom"].set_visible(False)
    ax2.set_xticks([0, 10, 20, 30, 40]); ax2.set_xticklabels(["now", "10 s", "20 s", "30 s", "40 s"])
    fig.text(0.25, 0.975, f"Both decodings place {n} change{'' if n == 1 else 's'}; they differ only in timing", fontsize=8.6,
             color=INK, weight="bold", va="top")
    save(fig, name)
    return dict(n=n, first=first + 1, old=float(np.mean(old == truth)), hyb=float(np.mean(hyb == truth)), team=team,
                thr=float(THR[first]))


PLACE = placement("J03WR9_secondHalf_128154", "placement")

# ---------------------------------------------------------------- Q1 results on our six matches (each match left out)
models = [("Staff baseline (course starting kit)", 0.599, 2.33, BASE2),
          ("Persistence", F1P["pooled_f1"], F1P["switch_mae"], BASE),
          ("Team Tech 2 model (Nov)", 0.686, 2.60, OURS_LIGHT),
          ("Two-stage model (12 Dec)", 0.695, 1.86, OURS_LIGHT),
          ("Version 4 (14 Dec)", V4T1["pooled_f1"], V4T1["switch_mae"], OURS_LIGHT),
          ("Final model (19 Dec)", F1F["pooled_f1"], F1F["switch_mae"], OURS)]
fig = plt.figure(figsize=(6.8, 2.55))
axL = fig.add_axes([0.38, 0.15, 0.27, 0.74]); axR = fig.add_axes([0.71, 0.15, 0.27, 0.74])
for ax, j, lim, ttl, ticks in ((axL, 1, (0.5, 0.72), "Macro F1 (higher is better)", [0.5, 0.6, 0.7]),
                               (axR, 2, (0, 3.2), "Switch-count MAE (lower is better)", [0, 1, 2, 3])):
    ax.set_xlim(*lim); ax.set_ylim(len(models) - 0.5, -0.5)
    for r, m in enumerate(models):
        ax.plot([lim[0], m[j]], [r, r], color=GRID, lw=0.8, zorder=1)
        dot(ax, m[j], r, m[3])
        ax.text(m[j] + (lim[1] - lim[0]) * 0.035, r, f"{m[j]:.3f}" if j == 1 else f"{m[j]:.2f}", va="center",
                fontsize=8, color=INK, weight="bold" if r == len(models) - 1 else "normal")
    ax.set_xticks(ticks); ax.set_yticks([]); clean(ax, grid=None)
    ax.set_title(ttl, fontsize=8.5, color=INK, pad=6, loc="left", weight="bold")
for r, m in enumerate(models):
    fig.text(0.02, axL.get_position().y0 + axL.get_position().height * (len(models) - r - 0.5) / len(models), m[0],
             fontsize=8.3, color=INK, va="center", weight="bold" if r == len(models) - 1 else "normal")
save(fig, "task1_results")

# ---------------------------------------------------------------- Q1: score by time band (pooled, our six matches)
bo, bp = F1F["bands_pooled"], F1P["bands_pooled"]
fig = plt.figure(figsize=(6.8, 2.4))
ax = fig.add_axes([0.07, 0.12, 0.7, 0.75])
ax.plot(XB, bp, color=BASE, lw=LW, ls=(0, (6, 4)), zorder=2)
ax.plot(XB, bo, color=OURS, lw=LW, zorder=3)
for x_, a_, b_ in zip(XB, bo, bp):
    dot(ax, x_, a_, OURS); dot(ax, x_, b_, BASE, hollow=True)
    up = a_ >= b_
    ax.annotate(f"{a_:.3f}", (x_, a_), xytext=(0, 8 if up else -9), textcoords="offset points", ha="center",
                va="bottom" if up else "top", fontsize=8, color=INK)
    ax.annotate(f"{b_:.3f}", (x_, b_), xytext=(0, -9 if up else 8), textcoords="offset points", ha="center",
                va="top" if up else "bottom", fontsize=8, color=INK2)
ax.set_xticks(XB); ax.set_xticklabels(BANDS)
ax.set_xlim(-0.3, 3.4); ax.set_ylim(0.5, 0.9); ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
ylab(ax, "macro F1 (1 = perfect)")
clean(ax)
legend_line(fig, 0.8, 0.78, OURS, "final model")
legend_line(fig, 0.8, 0.68, BASE, "persistence", ls=(0, (4, 3)))
save(fig, "task1_bands")

# ---------------------------------------------------------------- Q1: match by match (our six matches)
staff = EVAL["staff baseline"]["by_match"]
fig = plt.figure(figsize=(6.8, 2.75))
axL = fig.add_axes([0.13, 0.15, 0.38, 0.72]); axR = fig.add_axes([0.6, 0.15, 0.38, 0.72])
names_m = [f"Match {k + 1}" + (" *" if m == "J03WPY" else "") for k, m in enumerate(MATCHES)]
for ax, key, skey, lim, ttl, ticks in ((axL, "f1", "f1", (0.5, 0.74), "Macro F1 (higher is better)", [0.5, 0.6, 0.7]),
                                       (axR, "mae", "switch_mae", (0, 4.8), "Switch-count MAE (lower is better)", [0, 1, 2, 3, 4])):
    ax.set_xlim(*lim); ax.set_ylim(len(MATCHES) - 0.5, -0.5)
    for r, m in enumerate(MATCHES):
        o, p_, s_ = F1F["by_match"][m][key], F1P["by_match"][m][key], staff[m][skey]
        ax.plot([min(o, p_, s_), max(o, p_, s_)], [r, r], color=GRID, lw=1.2, zorder=1)
        dot(ax, s_, r, BASE2); dot(ax, p_, r, BASE, hollow=True); dot(ax, o, r, OURS, zorder=6)
    ax.set_xticks(ticks); clean(ax, grid="x")
    ax.set_yticks(range(len(MATCHES))); ax.set_yticklabels(names_m if ax is axL else [], color=INK)
    ax.set_title(ttl, fontsize=8.5, color=INK, pad=6, loc="left", weight="bold")
for x_, c, hol, lab in ((0.13, OURS, False, "final model"), (0.33, BASE, True, "persistence"),
                        (0.56, BASE2, False, "staff baseline")):
    legend_dot(fig, x_, 0.043, c, lab, hollow=hol)
save(fig, "task1_matches")

# ---------------------------------------------------------------- NEW: two report cards (our six matches vs the hidden match)
# hidden match (Codabench final evaluation leaderboard, 16-19 Dec): persistence 0.5057 / 3.454 and version 4
# 0.531 / 1.82 (diagnostic uploads of 16 Dec); final model 0.6311 / 1.7105 (19 Dec)
cards = [("Persistence", F1P["mean_f1"], 0.5057, F1P["switch_mae"], 3.454, BASE, True),
         ("Version 4 (14 Dec)", V4T1["mean_f1"], 0.531, V4T1["switch_mae"], 1.82, OURS_LIGHT, False),
         ("Final model (19 Dec)", F1F["mean_f1"], 0.6311, F1F["switch_mae"], 1.7105, OURS, False)]
fig = plt.figure(figsize=(6.8, 2.35))
axL = fig.add_axes([0.3, 0.17, 0.32, 0.66]); axR = fig.add_axes([0.69, 0.17, 0.29, 0.66])
for ax, (iA, iB), lim, ttl, ticks, fmt in ((axL, (1, 2), (0.48, 0.7), "Macro F1 (higher is better)", [0.5, 0.6, 0.7], "{:.3f}"),
                                           (axR, (3, 4), (1.4, 3.7), "Switch-count MAE (lower is better)", [2, 3], "{:.2f}")):
    ax.set_xlim(*lim); ax.set_ylim(len(cards) - 0.5, -0.5)
    for r, cd in enumerate(cards):
        a_, b_ = cd[iA], cd[iB]
        ax.annotate("", xy=(b_, r), xytext=(a_, r), arrowprops=dict(arrowstyle="-", color=AXIS, lw=1.6, shrinkA=4, shrinkB=4), zorder=1)
        dot(ax, a_, r, cd[5], hollow=True); dot(ax, b_, r, cd[5], zorder=6)
        lo_first = a_ < b_
        ax.annotate(fmt.format(a_), (a_, r), xytext=(-6 if lo_first else 6, 7), textcoords="offset points",
                    ha="right" if lo_first else "left", fontsize=7.6, color=INK2)
        ax.annotate(fmt.format(b_), (b_, r), xytext=(6 if lo_first else -6, 7), textcoords="offset points",
                    ha="left" if lo_first else "right", fontsize=7.6, color=INK, weight="bold")
    ax.set_xticks(ticks); ax.set_yticks([]); clean(ax, grid="x")
    ax.set_title(ttl, fontsize=8.5, color=INK, pad=6, loc="left", weight="bold")
for r, cd in enumerate(cards):
    fig.text(0.02, axL.get_position().y0 + axL.get_position().height * (len(cards) - r - 0.5) / len(cards), cd[0],
             fontsize=8.3, color=INK, va="center", weight="bold" if r == 2 else "normal")
legend_dot(fig, 0.03, 0.045, INK2, "six matches, leave-one-match-out (mean of per-match scores)", hollow=True)
legend_dot(fig, 0.63, 0.045, INK2, "hidden test match (Codabench leaderboard)")
save(fig, "report_cards")

# ---------------------------------------------------------------- NEW: the road on the hidden match (Question 1 uploads)
# Codabench final evaluation leaderboard, Task 1 macro F1 of each upload that was kept (16-19 Dec), as recorded in
# the team's upload notes
road = [("Persistence (diagnostic submission)", 0.5057, BASE, "16 Dec"),
        ("Version 4 (14 Dec)", 0.531, OURS_LIGHT, "16 Dec"),
        ("Restart from a variant without load and momentum", 0.5594, OURS_LIGHT, "16–17 Dec"),
        ("Stronger L2 regularisation (C = 0.001)", 0.5737, OURS_LIGHT, ""),
        ("Predicted change count × 1.15", 0.5745, OURS_LIGHT, ""),
        ("Decoding adjustments (count, first change, smoothing)", 0.5834, OURS_LIGHT, "17 Dec"),
        ("Sample weights proportional to tempo", 0.5931, OURS_LIGHT, ""),
        ("Sample weights tempo² (5- and 10-min windows)", 0.5971, OURS_LIGHT, ""),
        ("Tempo-weighted PCA", 0.6014, OURS_LIGHT, ""),
        ("Weights increase with subsequent changes", 0.6140, OURS_LIGHT, ""),
        ("Same weighting inside the PCA (Day 2)", 0.6222, OURS_LIGHT, "18 Dec"),
        ("Re-balanced weights (0.3 regressions, 1.0 PCA)", 0.6291, OURS_LIGHT, "18 Dec"),
        ("Time-varying first-change threshold (final)", 0.6311, OURS, "19 Dec")]
fig = plt.figure(figsize=(6.8, 3.9))
ax = fig.add_axes([0.5, 0.06, 0.4, 0.86])
ax.set_xlim(0.49, 0.675); ax.set_ylim(len(road) - 0.5, -0.5)
ax.axvline(road[0][1], color=INK2, lw=1.0, ls=(0, (6, 4)), zorder=1)
for r, (lab, v_, c, day) in enumerate(road):
    if r > 1:
        ax.annotate("", xy=(v_, r), xytext=(road[r - 1][1], r - 1),
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=1.0, shrinkA=5, shrinkB=5), zorder=2)
    dot(ax, v_, r, c, hollow=(r == 0), zorder=5)
    ax.text(v_ + 0.003, r, f"{v_:.3f}" if r not in (0, 1) else f"{v_:.3f}", va="center", fontsize=7.8, color=INK,
            weight="bold" if r == len(road) - 1 else "normal")
ax.set_yticks(range(len(road))); ax.set_yticklabels([x[0] for x in road], color=INK, fontsize=7.9)
ax.set_xticks([0.5, 0.55, 0.6]); clean(ax, grid="x"); ax.spines["bottom"].set_visible(False)
for r, (_, _, _, day) in enumerate(road):
    if day:
        ax.text(0.676, r, day, fontsize=7.4, color=INK2, va="center", ha="left")
fig.text(0.02, 0.975, "Task 1 macro F1 on the hidden test match, successive submissions", fontsize=8.3, color=INK2, va="top")
save(fig, "hidden_road")

# ---------------------------------------------------------------- NEW: last-day ideas, our six matches vs hidden match
# experiments/final_week/: change of the mean single-match F1 against the 18 Dec model (0.6476) and of the hidden-match
# F1 against it (0.6291); time-varying threshold: evaluate_final_task1.py (leave-one-match-out) and the leaderboard (0.6311)
ideas3 = [("Time-varying first-change threshold", 0.6471 - 0.6476, 0.6311 - 0.6291, True),
          ("Player speeds (separate PCA)", 0.6492 - 0.6476, 0.6238 - 0.6291, False),
          ("Regression change weight 0.25 (vs 0.3)", 0.6477 - 0.6476, 0.6274 - 0.6291, False),
          ("PCA change weight 1.5 (vs 1.0)", 0.6475 - 0.6476, 0.6284 - 0.6291, False),
          ("PCA weights tempo³ (vs tempo²)", 0.6469 - 0.6476, 0.6267 - 0.6291, False),
          ("PCA on 16 features (vs 24)", 0.6465 - 0.6476, 0.6204 - 0.6291, False),
          ("Five tempo-specific models", 0.6419 - 0.6476, 0.5869 - 0.6291, False)]
fig = plt.figure(figsize=(6.8, 2.6))
for j, (ttl, lim, ticks) in enumerate((("Leave-one-match-out (6 matches)", (-0.009, 0.006), [-0.005, 0, 0.005]),
                                       ("Hidden test match", (-0.05, 0.016), [-0.04, -0.02, 0]))):
    ax = fig.add_axes([0.43 + j * 0.3, 0.1, 0.25, 0.78])
    ax.set_xlim(*lim); ax.set_ylim(len(ideas3) - 0.5, -0.5)
    for r, (lab, a_, b_, kept) in enumerate(ideas3):
        v_ = (a_, b_)[j]
        rbar(ax, r, v_, 0.58, OURS if kept else BASE2, horizontal=True)
        ax.text(v_ + (lim[1] - lim[0]) * (0.02 if v_ >= 0 else -0.02), r, f"{v_:+.4f}".replace("-", "−"),
                va="center", ha="left" if v_ >= 0 else "right", fontsize=7.3, color=INK)
    ax.axvline(0, color=AXIS, lw=0.75)
    ax.set_yticks(range(len(ideas3))); ax.set_yticklabels([x[0] for x in ideas3] if j == 0 else [], color=INK, fontsize=7.9)
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:+.3f}".replace("-", "−").replace("+0.000", "0") for t in ticks], fontsize=7.6)
    clean(ax, grid="x"); ax.spines["bottom"].set_visible(False)
    ax.set_title(ttl, fontsize=8.5, color=INK, loc="left", pad=5, weight="bold")
save(fig, "day3_ideas")

# ---------------------------------------------------------------- ideas of 12-14 Dec (edition 2 list, coloured by the final model)
ideas = [("Four football features (pass lengths, players behind ball)", +0.0146, True),
         ("Hybrid decoding of the first change", +0.0039, True),
         ("Momentum (ball location, last 10 min)", +0.0079, False),
         ("Load from smoothed positions", -0.0050, False),
         ("Possession-spell length", +0.0010, False),
         ("37 additional football features (PCA)", -0.0010, False),
         ("Running intensity, last 1–10 min", -0.0040, False),
         ("Shrinking late forecasts / scaling the count", -0.0040, False),
         ("Automatic feature selection (LASSO)", -0.0060, False),
         ("Possession share in the current half", -0.0130, False),
         ("Two-state survival model", -0.0150, False),
         ("Decoding favouring the minority class", -0.0160, False),
         ("Generalised additive model (GAM)", -0.0170, False),
         ("Gradient-boosted trees", -0.0210, False)]
fig = plt.figure(figsize=(6.8, 3.95))
ax = fig.add_axes([0.47, 0.15, 0.46, 0.8])
ax.set_xlim(-0.031, 0.022); ax.set_ylim(len(ideas) - 0.5, -0.5)
for r, (lab, v_, kept) in enumerate(ideas):
    rbar(ax, r, v_, 0.6, OURS if kept else BASE2, horizontal=True)
    ax.text(v_ + (0.0006 if v_ > 0 else -0.0006), r, f"{v_:+.3f}".replace("-", "−"), va="center",
            ha="left" if v_ > 0 else "right", fontsize=7.6, color=INK)
ax.axvline(0, color=AXIS, lw=0.75)
ax.axhline(1.5, color=GRID, lw=0.8)
ax.set_yticks(range(len(ideas))); ax.set_yticklabels([i_[0] for i_ in ideas], color=INK, fontsize=7.9)
ax.set_xticks([-0.02, -0.01, 0, 0.01]); ax.set_xticklabels(["−0.02", "−0.01", "0", "+0.01"])
clean(ax, grid="x"); ax.spines["bottom"].set_visible(False)
fig.text(0.02, 0.985, "Change in mean per-match F1 (leave-one-match-out) relative to the reference model of the day, 12–14 Dec",
         fontsize=8, color=INK2, va="top")
legend_box(fig, 0.02, 0.018, OURS, "retained in the final model")
legend_box(fig, 0.25, 0.018, BASE2, "not retained (momentum and load: version 4 only)")
save(fig, "tried")

# ================================================================================================ QUESTION 2
t = (np.arange(1000) + 1) / 25
# ---------------------------------------------------------------- Q2: example forecast (final model, never saw match 4)
exm = EXF["t2_examples"]["J03WPY_firstHalf_51736"]
fig = plt.figure(figsize=(6.8, 2.6))
ax = fig.add_axes([0.07, 0.11, 0.66, 0.78])
ax.plot(np.r_[0, t], 100 * np.r_[exm["now"], exm["truth"]], color=INK, lw=LW, zorder=4)
ax.plot(np.r_[0, t], 100 * np.r_[exm["now"], exm["pred"]], color=OURS, lw=LW + 0.5, zorder=3)
ax.plot([0, 40], [100 * exm["now"]] * 2, color=BASE, lw=LW, ls=(0, (6, 4)), zorder=2)
dot(ax, 0, 100 * exm["now"], INK, zorder=6)
ax.set_xlim(0, 40); ax.set_ylim(25, 70); ax.set_yticks([30, 40, 50, 60, 70])
ax.set_yticklabels(["30 %", "40 %", "50 %", "60 %", "70 %"])
ax.set_xticks([0, 10, 20, 30, 40]); ax.set_xticklabels(["now", "10 s", "20 s", "30 s", "40 s"])
ylab(ax, "home pitch control")
clean(ax)
legend_line(fig, 0.76, 0.82, INK, "observed")
legend_line(fig, 0.76, 0.71, OURS, "forecast (final model)")
legend_line(fig, 0.76, 0.60, BASE, "persistence", ls=(0, (4, 3)))
save(fig, "task2_example")

# ---------------------------------------------------------------- Q2: error by time band, our six matches
t2b = [("staff baseline", [5.14, 9.98, 12.39, 13.18], BASE2, "-", False),
       ("persistence", FIN2["persistence"]["bands"], BASE, (0, (6, 4)), True),
       ("version 4", V4T2["bands"], OURS_LIGHT, "-", False),
       ("final model", FIN2["all"]["bands"], OURS, "-", False)]
fig = plt.figure(figsize=(6.8, 2.5))
ax = fig.add_axes([0.06, 0.11, 0.68, 0.77])
for lab, v_, c, ls, hol in t2b:
    ax.plot(XB, v_, color=c, lw=LW, ls=ls, zorder=3 if c == OURS else 2)
    for x_, y_ in zip(XB, v_):
        dot(ax, x_, y_, c, hollow=hol, zorder=5 if c == OURS else 4)
for x_, y_ in zip(XB, t2b[3][1]):
    ax.text(x_ + 0.06, y_ - 0.45, f"{y_:.2f}", fontsize=8, color=INK, va="top", weight="bold")
ax.set_xticks(XB); ax.set_xticklabels(BANDS); ax.set_xlim(-0.3, 3.3)
ax.set_ylim(0, 15); ax.set_yticks([0, 5, 10, 15])
ylab(ax, "MAE in percentage points (lower is better)")
clean(ax)
for yy, (lab, v_, c, ls, hol) in zip((0.84, 0.74, 0.64, 0.54), reversed(t2b)):
    legend_line(fig, 0.78, yy, c, lab, ls=ls if ls == "-" else (0, (4, 3)))
save(fig, "task2_bands")

# ---------------------------------------------------------------- Q2: error by time band, the hidden match (scoreboard)
# Codabench final evaluation leaderboard, Task 2 MAE per band (16-19 Dec): version 4, the first 18 Dec upload and the
# final model
hid = [("version 4", [4.6903, 10.5154, 11.6083, 11.4284], OURS_LIGHT),
       ("first Day 3 submission (18 Dec)", [4.38, 9.35, 10.65, 10.76], BASE2),
       ("final model (19 Dec)", [4.04, 8.56, 9.87, 9.96], OURS)]
fig = plt.figure(figsize=(6.8, 2.35))
ax = fig.add_axes([0.06, 0.12, 0.66, 0.76])
ax.set_xlim(-0.6, 3.6); ax.set_ylim(0, 13)
wbar = 0.24
for j, (lab, v_, c) in enumerate(hid):
    for k in range(4):
        rbar(ax, k + (j - 1) * (wbar + 0.03), v_[k], wbar, c)
        ax.text(k + (j - 1) * (wbar + 0.03), v_[k] + 0.25, f"{v_[k]:.1f}", ha="center", fontsize=7.2,
                color=INK, weight="bold" if j == 2 else "normal")
ax.set_xticks(XB); ax.set_xticklabels(BANDS); ax.set_yticks([0, 5, 10])
ylab(ax, "MAE on the hidden test match, percentage points (lower is better)")
clean(ax)
for yy, (lab, v_, c) in zip((0.8, 0.69, 0.58), hid):
    legend_box(fig, 0.75, yy, c, lab)
save(fig, "task2_hidden")

# ---------------------------------------------------------------- Q2: the steps of the final model, our six matches
st = [("Persistence", FIN2["persistence"]["bands"], BASE),
      ("Staff baseline", [5.14, 9.98, 12.39, 13.18], BASE2),
      ("Version 4 (14 Dec)", V4T2["bands"], OURS_LIGHT),
      ("Three ridge sets, 30 new features, tempo⁴ weights", FIN2["ridge"]["bands"], OURS_LIGHT),
      ("+ blend with the movement model (0–30 s)", FIN2["mix"]["bands"], OURS_LIGHT),
      ("+ shrinkage of the predicted change", FIN2["mix_shrink"]["bands"], OURS_LIGHT),
      ("+ reversion to the half's mean (final)", FIN2["all"]["bands"], OURS)]
fig = plt.figure(figsize=(6.8, 2.75))
ax = fig.add_axes([0.46, 0.07, 0.49, 0.9])
ax.set_xlim(0, 11); ax.set_ylim(len(st) - 0.5, -0.5)
for r, (lab, b_, c) in enumerate(st):
    v_ = float(np.mean(b_))
    rbar(ax, r, v_, 0.56, c, horizontal=True)
    ax.text(v_ + 0.12, r, f"{v_:.2f}", va="center", fontsize=8, color=INK, weight="bold" if r == len(st) - 1 else "normal")
ax.set_yticks(range(len(st))); ax.set_yticklabels([x[0] for x in st], color=INK, fontsize=8)
ax.set_xticks([0, 2, 4, 6, 8, 10]); clean(ax, grid="x"); ax.spines["bottom"].set_visible(False)
ax.tick_params(axis="x", labelsize=8)
save(fig, "task2_ladder")

# ---------------------------------------------------------------- Q2: how far off is the guess of where a player will be?
me = EXF["movement_error_m"]; HZ = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30]
fig = plt.figure(figsize=(6.8, 2.6))
ax = fig.add_axes([0.08, 0.14, 0.64, 0.72])
for key, c, ls, lab in (("const", BASE2, "-", "constant velocity"),
                        ("still", BASE, (0, (6, 4)), "static positions"),
                        ("learned", OURS, "-", "learned movement model")):
    yv = [me[key][str(h)] for h in HZ]
    ax.plot(HZ, yv, color=c, lw=LW, ls=ls, zorder=3 if key == "learned" else 2)
    for h in (1, 5, 10, 30):
        dot(ax, h, me[key][str(h)], c, hollow=(key == "still"), zorder=5)
ax.set_xlim(0, 31); ax.set_ylim(0, 40)
ax.set_xticks([1, 5, 10, 15, 20, 30]); ax.set_xticklabels(["1 s", "5 s", "10 s", "15 s", "20 s", "30 s"])
ax.set_yticks([0, 10, 20, 30, 40]); ax.set_yticklabels(["0 m", "10 m", "20 m", "30 m", "40 m"])
ax.text(10.4, me["const"]["10"], f"{me['const']['10']:.0f} m", fontsize=8, color=INK, va="center")
ax.text(10.3, me["still"]["10"] + 1.6, f"{me['still']['10']:.1f} m", fontsize=8, color=INK2, va="bottom")
ax.text(10.3, me["learned"]["10"] - 1.4, f"{me['learned']['10']:.1f} m", fontsize=8, color=INK, va="top", weight="bold")
ax.text(19.5, 37, f"constant velocity,\nat 30 s: {me['const']['30']:.0f} m (off scale)", fontsize=7.8, color=INK2, va="top")
ax.set_xlabel("forecast horizon", color=INK2)
ylab(ax, "mean Euclidean error of the predicted player position")
clean(ax)
legend_line(fig, 0.75, 0.8, OURS, "learned movement model")
legend_line(fig, 0.75, 0.68, BASE, "static positions", ls=(0, (4, 3)))
legend_line(fig, 0.75, 0.53, BASE2, "constant velocity")
save(fig, "movement_error")

# ---------------------------------------------------------------- Q2: what the movement model learned (two small panels)
rs = EXF["motion_run_seconds"]; an = EXF["motion_anchor"]
fig = plt.figure(figsize=(6.8, 2.2))
for j, (vals, ttl, fmt, lim, ticks, tl) in enumerate((
        (rs, "Current velocity persists for about 1 s", "{:.1f} s", (0, 2), [0, 0.5, 1, 1.5, 2], ["0 s", "0.5 s", "1 s", "1.5 s", "2 s"]),
        (an, "Reversion towards the formation anchor", "{:.0%}", (0, 1), [0, 0.25, 0.5, 0.75, 1], ["0 %", "25 %", "50 %", "75 %", "100 %"]))):
    ax = fig.add_axes([0.08 + j * 0.5, 0.17, 0.4, 0.6])
    yv = [vals[str(h)] for h in HZ]
    ax.plot(HZ, yv, color=OURS, lw=LW)
    for h in (1, 5, 10, 30):
        dot(ax, h, vals[str(h)], OURS)
        ax.annotate(fmt.format(vals[str(h)]), (h, vals[str(h)]), xytext=(9 if h == 1 else 0, -3 if h == 1 else 7), textcoords="offset points", ha="left" if h == 1 else "center", fontsize=7.6, color=INK)
    ax.set_xlim(0, 31); ax.set_ylim(*lim); ax.set_yticks(ticks); ax.set_yticklabels(tl, fontsize=7.8)
    ax.set_xticks([1, 10, 20, 30]); ax.set_xticklabels(["1 s", "10 s", "20 s", "30 s"], fontsize=7.8)
    clean(ax)
    ax.set_title(ttl, fontsize=8.2, color=INK, loc="left", pad=18, weight="bold")
    ax.text(0, 1.04, ("β₁ + β₂: seconds of current velocity retained" if j == 0 else "β₆: fraction of the gap to the anchor closed"),
            transform=ax.transAxes, fontsize=7.6, color=INK2, va="bottom")
save(fig, "movement_coef")

# ---------------------------------------------------------------- Q2: one real moment, three guesses for 10 s later
mx = EXF["movement_example"]
fig = plt.figure(figsize=(6.8, 1.95))
for j, (kh, ka, ttl) in enumerate((("home_const10", "away_const10", "Constant velocity"),
                                   ("home_10", "away_10", "Learned movement model"),
                                   ("home_true10", "away_true10", "Observed"))):
    ax = fig.add_axes([0.005 + j * 0.333, 0.02, 0.323, 0.82])
    draw_pitch(ax, mx["pitch_bounds"]); ax.set_xlim(-60, 60); ax.set_ylim(-41, 41)
    for kn, kf, c in (("home_now", kh, HOME), ("away_now", ka, AWAY)):
        a0 = np.array(mx[kn]); a1 = np.array(mx[kf]); ok = np.isfinite(a0).all(1) & np.isfinite(a1).all(1)
        for p_, q_ in zip(a0[ok], a1[ok]):
            ax.plot([p_[0], q_[0]], [p_[1], q_[1]], color=c, lw=0.9, alpha=0.55, zorder=4, clip_on=True)
        ax.plot(a0[ok, 0], a0[ok, 1], "o", ms=2.6, mfc=c, mec="none", alpha=0.45, zorder=4)
        ax.plot(a1[ok, 0], a1[ok, 1], "o", ms=4.6, mfc=c, mec="white", mew=0.8, zorder=5, clip_on=True)
    ax.set_title(ttl, fontsize=8.3, color=INK, loc="center", pad=3, weight="bold")
save(fig, "movement_pitch")

# ---------------------------------------------------------------- Q2: the three output settings over the 40 seconds
FR = np.arange(1000) / 25
SHR = np.interp(np.arange(1000), [0, 125, 249, 250, 500, 749, 750, 999], [1.0, 1.0, 0.8, 0.9, 0.9, 0.9, 1.0, 1.0])
PUL = np.interp(np.arange(1000), [0, 250, 749, 999], [0.0, 0.0, 0.2 * 499 / 749, 0.4])
MIX = np.r_[np.full(250, 0.5), np.full(250, 0.4), np.full(250, 0.1), np.zeros(250)]
fig = plt.figure(figsize=(6.8, 2.0))
for j, (vals, ttl, sub, lim) in enumerate(((MIX, "1. Blend with movement model", "weight m(s) of the movement forecast", (0, 1)),
                                           (SHR, "2. Shrinkage", "share g(f) of the change kept", (0, 1)),
                                           (PUL, "3. Mean reversion", "weight a(f) of the half's mean", (0, 1)))):
    ax = fig.add_axes([0.06 + j * 0.32, 0.17, 0.25, 0.55])
    ax.plot(FR, vals, color=OURS, lw=LW)
    ax.set_xlim(0, 40); ax.set_ylim(*lim); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(["0 %", "50 %", "100 %"], fontsize=7.6)
    ax.set_xticks([0, 10, 20, 30, 40]); ax.set_xticklabels(["now", "10", "20", "30", "40 s"], fontsize=7.6)
    clean(ax)
    ax.set_title(ttl, fontsize=8.2, color=INK, loc="left", pad=16, weight="bold")
    ax.text(0, 1.05, sub, transform=ax.transAxes, fontsize=7.4, color=INK2, va="bottom")
save(fig, "t2_settings")

# ---------------------------------------------------------------- Physical effort: with and without (final models, our six matches)
wl = FIN1["with_load"]
eff = [("Task 1: macro F1\n(higher is better)", F1F["pooled_f1"], wl["pooled_f1"], (0.68, 0.71), "{:.3f}", 0),
       ("Task 1: switch-count MAE\n(lower is better)", F1F["switch_mae"], wl["switch_mae"], (1.85, 2.05), "{:.2f}", 0),
       ("Task 2: MAE, 0–40 s\n(lower is better)", FIN2["all_noeffort"]["mean_0_40"], FIN2["all"]["mean_0_40"], (7.95, 9.25), "{:.2f}", 1)]
fig = plt.figure(figsize=(6.8, 1.8))
for j, (ttl, wo, wi, lim, fmt, sub_with) in enumerate(eff):
    ax = fig.add_axes([0.17 + j * 0.285, 0.1, 0.23, 0.5])
    ax.set_xlim(*lim); ax.set_ylim(1.6, -0.6)
    ax.axhline(0, color=GRID, lw=0.8, zorder=1); ax.axhline(1, color=GRID, lw=0.8, zorder=1)
    dot(ax, wo, 0, OURS if not sub_with else BASE, hollow=bool(sub_with)); dot(ax, wi, 1, OURS if sub_with else BASE, hollow=not sub_with)
    for yy, val in ((0, wo), (1, wi)):
        submitted = (yy == 1) == bool(sub_with)
        ax.text(val + (lim[1] - lim[0]) * 0.06, yy, fmt.format(val) + (" ← submitted" if submitted else ""), ha="left",
                va="center", fontsize=8, color=INK if submitted else INK2, weight="bold" if submitted else "normal")
    ax.set_yticks([0, 1]); ax.set_yticklabels(["without load", "with load"] if j == 0 else [], color=INK, fontsize=8.3)
    ax.set_xticks([]); clean(ax, grid=None); ax.spines["bottom"].set_visible(False)
    ax.set_title(ttl, fontsize=8.3, color=INK, loc="left", pad=8, weight="bold")
save(fig, "effort")

json.dump({"ex_good": EX_GOOD, "ex_typ": EX_TYP, "share_51736": share, "place": PLACE, "bands_ours": bo, "bands_persist": bp},
          open(HERE_FACTS, "w"), default=float, indent=1)
print("charts done", EX_GOOD, EX_TYP, PLACE)
