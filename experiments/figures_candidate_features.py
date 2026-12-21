"""
[FIGURES, 12 Dec] The Codabench metrics only. Reference lines: the staff baseline of the starting kit and persistence.
  figures/phase8_1_load_first.png        load first, then each group in turn (+ free passing lanes), and the checks
  figures/phase8_3_other_tests.png       everything else tested on 12 Dec, as the change against the reference model
Inputs: outputs/phase8/groups.json, task1_tests.json, task1_tests2.json, task2_tests.json, outputs/load_first/load_first.json
Run from the repository root:  python experiments/figures_candidate_features.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "outputs" / "phase8"
G = json.loads((O / "groups.json").read_text())
T1 = json.loads((O / "task1_tests.json").read_text())
T1b = json.loads((O / "task1_tests2.json").read_text())
T2 = json.loads((O / "task2_tests.json").read_text())
LF = json.loads((ROOT / "outputs" / "load_first" / "load_first.json").read_text())
FIG = ROOT / "figures"
BG, PANEL, INK, MUTED, GRID = "#f4f3ec", "#ffffff", "#0d3b2e", "#5f6b66", "#e4e4dc"
GREEN, ORANGE, LOADBAND, BLUE = "#145c3d", "#d97a1f", "#f6ead9", "#2b5fa8"
STAFF = {"f1": 0.599, "smae": 2.33, "t2": (5.14 + 9.98 + 12.39 + 13.18) / 4}      # docs/07-development-history.md
PERS = {"f1": T1["persistence"]["f1"], "smae": T1["persistence"]["switch_mae"],
        "t2": LF["task2"]["Persistence (baseline)"]["pooled"]["mae_0_40"]}
FULL = "10 Dec + pass in flight (full)"
TWO = "C2 median (LAD) two-part model (count + M1 timing)"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ 1. load first
t1g = G["task1"]
lad = [k for k in t1g if k.startswith("ladder load first")]
f1 = [t1g[k]["pooled"]["macro_f1"] for k in lad] + [T1["E4 M1 + free passing lanes"]["f1"]]
sm = [t1g[k]["pooled"]["switch_mae"] for k in lad] + [T1["E4 M1 + free passing lanes"]["switch_mae"]]
t2k = ["S0 load", "S1 + state", "S2 + zone & control", "S3 + proximity & pressing", "S4 + support area",
       "S5 + ball movement (final Task 2 model)"]
t2 = [LF["task2"][k]["pooled"]["mae_0_40"] for k in t2k]
STEPS = ["Physical\nload", "Game\nstate", "Zone &\ncontrol", "Proximity &\npressing", "Support\narea",
         "Ball\nmovement*", "Recent\nchange (T1)", "Pass in\nflight (T1)", "Free passing\nlanes (T1)"]
checks = {"f1": [("without load", t1g[FULL + " minus load"]["pooled"]["macro_f1"], "o"),
                 ("two-part model", T1b[TWO]["f1"], "D")],
          "smae": [("without load", t1g[FULL + " minus load"]["pooled"]["switch_mae"], "o"),
                   ("two-part model", T1b[TWO]["switch_mae"], "D")],
          "t2": [("without load", T2["no load"]["pooled"]["mae_0_40"], "o"),
                 ("load of the last 10 s", T2["load 10 s, kit acceleration (variant L1)"]["pooled"]["mae_0_40"], "D")]}
panels = [("Task 1 · Macro F1  ·  higher is better", f1, "f1", "{:.3f}", 7),
          ("Task 1 · Switch-count MAE  ·  lower is better", sm, "smae", "{:.2f}", 7),
          ("Task 2 · Control MAE, mean of the four 10-s bands (pp)  ·  lower is better", t2, "t2", "{:.2f}", 5)]
fig = plt.figure(figsize=(14, 11), facecolor=BG)
fig.text(0.04, 0.957, "Load first, then each group of variables in turn", fontsize=24, weight="bold")
fig.text(0.04, 0.913, "Codabench metrics. Each point is a whole model refitted with the groups up to that point.\n"
         "Official Codabench windows: 6 DFL matches, 1,839 windows, each match left out once.", fontsize=12,
         color=MUTED, linespacing=1.4)
tops = [0.65, 0.395, 0.14]
for (title, ys, key, fmt, prop), top in zip(panels, tops):
    ax = fig.add_axes([0.07, top, 0.86, 0.19], facecolor=PANEL); style(ax)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.axvspan(-0.45, 0.45, color=LOADBAND, zorder=0)
    xs = list(range(len(ys)))
    ax.plot(xs, ys, color=GREEN, lw=2, zorder=2)
    ax.scatter(xs[1:], ys[1:], s=60, color=GREEN, edgecolor=PANEL, linewidth=2, zorder=3)
    ax.scatter([0], [ys[0]], s=110, color=ORANGE, edgecolor=PANEL, linewidth=2, zorder=4)
    ax.scatter([prop], [ys[prop]], s=150, facecolor="none", edgecolor=INK, linewidth=2, zorder=5)
    vals = ys + [v for _, v, _ in checks[key]] + [STAFF[key], PERS[key]]
    lo, hi = min(vals), max(vals); pad = (hi - lo) * 0.16
    ax.set_ylim(lo - pad, hi + pad); ax.set_xlim(-1.3, 11.4)
    ax.axvline(8.75, color=GRID, lw=1)
    ax.axhline(STAFF[key], color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.axhline(PERS[key], color=BLUE, lw=1.2, ls=(0, (1, 2)), zorder=1)
    for v, txt, col in [(STAFF[key], "Codabench baseline (starting kit) " + fmt.format(STAFF[key]), MUTED),
                        (PERS[key], "persistence (nothing changes) " + fmt.format(PERS[key]), BLUE)]:
        other = PERS[key] if v == STAFF[key] else STAFF[key]
        ax.text(3.6, v + (pad * 0.12 if v >= other else -pad * 0.12), txt, ha="center",
                va="bottom" if v >= other else "top", fontsize=10, color=col)
    near = abs(ys[0] - PERS[key]) < pad * 0.6 or abs(ys[0] - STAFF[key]) < pad * 0.6
    ax.text(-0.2, ys[0] - (pad * 1.2 if near else 0), "load alone\n" + fmt.format(ys[0]),
            ha="right", va="top" if near else "center", fontsize=10.5, weight="bold")
    up = key != "t2"
    ax.text(prop, ys[prop] + (pad * 0.35 if up else -pad * 0.35), ("proposed " if key != "t2" else "final ")
            + fmt.format(ys[prop]), ha="center", va="bottom" if up else "top", fontsize=10.5, weight="bold")
    # checks, right of the line in a separate column
    cxs = (9.0, 9.45)
    ly = sorted([v for _, v, _ in checks[key]])
    gap = (hi - lo + 2 * pad) * 0.14
    if len(ly) == 2 and ly[1] - ly[0] < gap:
        mid = (ly[0] + ly[1]) / 2; ly = [mid - gap / 2, mid + gap / 2]
    lab_y = dict(zip(sorted(range(len(checks[key])), key=lambda i: checks[key][i][1]), ly))
    for i, (name, v, mk) in enumerate(checks[key]):
        cx = cxs[i]
        ax.scatter([cx], [v], s=80, marker=mk, facecolor=PANEL if mk == "o" else INK, edgecolor=INK,
                   linewidth=2, zorder=5)
        ax.annotate(f"{name} {fmt.format(v)}", (cx, v), xytext=(cxs[-1] + 0.3, lab_y[i]), textcoords="data",
                    va="center", fontsize=9.5, color=INK)
    ax.set_title(title, loc="left", fontsize=13.5, weight="bold", pad=8)
    ax.set_xticks(list(range(len(STEPS))) + [10.0])
    ax.set_xticklabels(STEPS + ["Checks"] if top == tops[-1] else [""] * (len(STEPS) + 1), fontsize=10)
    ax.tick_params(axis="x", length=0)
fig.text(0.04, 0.012, "Task 1: 10 Dec model + pass in flight (one logistic regression per second, threshold 0.50) = "
         "'proposed' (circled). Task 2: final Ridge with smooth output.\n"
         "* Ball movement: in Task 2 it includes the projection of control.\n"
         "Checks: the proposed model refitted without load (hollow). Task 1: the two-part model (number of changes = "
         "median of the training matches, placed where the model expects them).\nTask 2: load of the last 10 s "
         "instead of 40 s (ball-in-play frames).", fontsize=9.5, color=MUTED, linespacing=1.4)
fig.savefig(FIG / "phase8_1_load_first.png", dpi=160, facecolor=BG); plt.close(fig)

# ------------------------------------------------------------------ 3. other tests
M1 = T1["E1 M1 (10 Dec + pass in flight)"]
t1_rows = [("Penalty per 10-s band (v2)", T1["E2 M1, C per band"]),
           ("Fractional target", T1["E5 M1, fractional target"]),
           ("Threshold by horizon", T1["E6 M1, threshold by horizon"]),
           ("+ projection (T2 variables)", T1["E3 M1 + projection"]),
           ("+ free passing lanes", T1["E4 M1 + free passing lanes"]),
           ("Load of last 10 s instead of 40 s", T1b["N1 load 10 s instead of 40 s"]),
           ("Load of the pressing duel instead", T1b["N3 load of the pressing duel instead of team load"]),
           ("+ load of the pressing duel", T1b["N3b team load + pressing duel"]),
           ("+ ball carrier's own space", T1b["N4 + carrier space"]),
           ("Control with offside instead", T1b["N5 control with offside instead of control_P"]),
           ("Two-part model (count + timing)", T1b[TWO])]
NL = T2["no load"]
t2_rows = [("Load of the last 40 s (current)", T2["load 40 s"]),
           ("Load of the last 10 s, from positions", T2["load 10 s"]),
           ("Load of the last 10 s, ball in play (kit)", T2["load 10 s, kit acceleration (variant L1)"]),
           ("Load 40 s + 10 s (ball in play)", T2["load 40 s + 10 s kit"]),
           ("+ control with offside", T2["no load + control with offside"])]


def n_better(r, ref, key, higher):
    return sum(((r["by_match"][m][key] - ref["by_match"][m][key]) * (1 if higher else -1)) > 0 for m in r["by_match"])


fig = plt.figure(figsize=(14, 10.5), facecolor=BG)
fig.text(0.04, 0.957, "Other ideas tested on 12 December", fontsize=24, weight="bold")
fig.text(0.04, 0.905, "Change against the reference model; green = better, orange = worse; n/6 = matches where it is "
         "better.\nTask 1 reference: 10 Dec + pass in flight (F1 {:.3f}, switch MAE {:.2f}). Task 2 reference: final "
         "model without load (0–40 s {:.2f} pp).".format(M1["f1"], M1["switch_mae"], NL["pooled"]["mae_0_40"]),
         fontsize=12, color=MUTED, linespacing=1.4)


def bars(ax, rows, get, ref, key, higher, fmt, title, labels):
    style(ax); ax.grid(axis="x", color=GRID, lw=0.8)
    ys = list(range(len(rows)))[::-1]
    ds = [(get(r) - get(ref)) * (1 if higher else -1) for _, r in rows]
    m = max(abs(d) for d in ds) or 1
    for y, (name, r), d in zip(ys, rows, ds):
        ax.barh(y, d, height=0.6, color=GREEN if d > 0 else ORANGE, zorder=2)
        raw = get(r) - get(ref)
        ax.text(d + (m * 0.04 if d >= 0 else -m * 0.04), y, f"{fmt.format(raw)}  {n_better(r, ref, key, higher)}/6",
                va="center", ha="left" if d >= 0 else "right", fontsize=9.5)
    ax.axvline(0, color=MUTED, lw=1); ax.set_xlim(-m * 1.9, m * 1.9); ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks(ys); ax.set_yticklabels([n for n, _ in rows] if labels else [""] * len(rows), fontsize=10.5)
    ax.tick_params(axis="y", length=0); ax.set_xticks([])
    ax.set_title(title, loc="left", fontsize=12.5, weight="bold", pad=6)


ax = fig.add_axes([0.27, 0.36, 0.3, 0.49], facecolor=PANEL)
bars(ax, t1_rows, lambda r: r["f1"], M1, "f1", True, "{:+.3f}", "Task 1 · Macro F1", True)
ax = fig.add_axes([0.62, 0.36, 0.3, 0.49], facecolor=PANEL)
bars(ax, t1_rows, lambda r: r["switch_mae"], M1, "switch_mae", False, "{:+.2f}", "Task 1 · Switch-count MAE", False)
ax = fig.add_axes([0.27, 0.08, 0.3, 0.2], facecolor=PANEL)
bars(ax, [(n, {"v": r["pooled"]["mae_0_40"], "by_match": {m: {"v": x["mae_0_40"]} for m, x in r["by_match"].items()}})
          for n, r in t2_rows], lambda r: r["v"],
     {"v": NL["pooled"]["mae_0_40"], "by_match": {m: {"v": x["mae_0_40"]} for m, x in NL["by_match"].items()}},
     "v", False, "{:+.2f}", "Task 2 · Control MAE 0–40 s (pp)", True)
fig.text(0.62, 0.2, "Bars point right when the change helps.\nThe numbers are the raw change of the score\n"
         "(F1 up is better, MAE down is better).\nDifferences under about 0.005 in F1 or 0.05 in\n"
         "MAE are within the match-to-match noise.", fontsize=10.5, color=MUTED, va="center", linespacing=1.5)
fig.savefig(FIG / "phase8_3_other_tests.png", dpi=160, facecolor=BG); plt.close(fig)
print("saved")
