"""
Team Tech 2, possession task, step 1: descriptive analysis (run this first).

What it answers before any model:
- ball cleaning: how many live-play ball jumps, how many frames removed;
- possession switches per match, with the ball in play and at dead ball (the Codabench labels include both);
- how many live-play switches follow an unsuccessful pass (within 2 s), i.e. how much a pass model can explain;
- passes: failure rate by height, distance, kind and restart type;
- leakage check: the DFL Recipient of unsuccessful passes;
- switches in 40-s windows (the Codabench target) and the scores of the persistence baseline.

Run from the repository root:   python tt2/possession_labels.py      (or cell by cell in VS Code)
Quick run on one match:         TT2_QUICK=1 python tt2/possession_labels.py
Outputs: CSV tables in outputs/tt2/.
"""

# %% setup
import sys
from pathlib import Path

try:
    _ROOT = Path(__file__).resolve().parent.parent
except NameError:                                          # cell by cell: the working folder is tt2/ or the root
    _ROOT = Path.cwd() if (Path.cwd() / "tt2").is_dir() else Path.cwd().parent
sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

from tt2 import config as cfg, data, features, models

print("matches:", cfg.MATCHES_RUN, "| data:", cfg.DATA_DIR, "| outputs:", cfg.OUT_DIR)

# %% one pass over the matches (a built match is large: keep only the summaries)
ball_rows, switch_rows, pass_tables, window_rows = [], [], [], []
for match in cfg.MATCHES_RUN:
    m = data.build_match(match)
    for hname, h in m.halves.items():
        ball_rows.append({"match": match, "half": hname, **h.ball_log})
        change = np.flatnonzero(h.possession[1:] != h.possession[:-1]) + 1          # frame of the new label
        live = h.active[change] & h.active[change - 1]
        # live-play switches preceded by an unsuccessful pass of the team that lost the ball (kick within 2 s)
        lost = m.passes[(m.passes["half"] == hname) & (m.passes["failed"] == 1)]
        after_failed = 0
        for f in change[live]:
            loser = "Home" if h.possession[f - 1] == 1 else "Away"
            k = lost.loc[lost["side"] == loser, "fi"].to_numpy()
            after_failed += int(((k <= f) & (k >= f - 2 * cfg.FPS)).any())
        switch_rows.append({"match": match, "half": hname, "minutes": len(h.n) / cfg.FPS / 60,
                            "minutes ball in play": h.active.sum() / cfg.FPS / 60,
                            "switches": len(change), "switches in live play": int(live.sum()),
                            "switches at dead ball": int((~live).sum()),
                            "live switches after an unsuccessful pass (2 s)": after_failed})
    pass_tables.append(m.passes.assign(match=match))
    w, y = features.windows_for(match, m)                  # cached: reused by forecast.py
    if len(w):
        w = w[["match", "half", "fi", "poss0"]].copy()
        w["switches"] = models.switch_counts(y)
        w["persistence_correct_frames"] = (y == w["poss0"].to_numpy()[:, None]).mean(axis=1)
        w["_f1_input"] = list(y)
        window_rows.append(w)
    del m

# %% ball cleaning
data.save_table(pd.DataFrame(ball_rows), "labels_ball_cleaning")

# %% possession switches
sw = pd.DataFrame(switch_rows).groupby("match").sum(numeric_only=True)
sw["switches per 90 min"] = sw["switches"] / sw["minutes"] * 90
sw["share of live switches after an unsuccessful pass"] = (sw["live switches after an unsuccessful pass (2 s)"]
                                                           / sw["switches in live play"])
data.save_table(sw.round(3), "labels_switches_per_match", index=True)

# %% passes: failure rate by group
P = pd.concat(pass_tables, ignore_index=True)
rate = lambda col: P.groupby(col)["failed"].agg(passes="size", failure_rate="mean").round(3)
for col in ("height", "distance_class", "kind", "restart", "evaluation"):
    data.save_table(rate(col), f"labels_passes_by_{col}", index=True)
print(f"passes: {len(P)}, unsuccessful: {P['failed'].mean():.1%}, kick frame refined: {P['kick_refined'].mean():.1%}")

# %% leakage check: who is the DFL Recipient?
P["recipient_is"] = np.select([P["recipient"].isna(), P["recipient_side"] == P["side"]],
                              ["missing", "teammate"], "opponent")
data.save_table(pd.crosstab(P["evaluation"], P["recipient_is"]), "labels_recipient_check", index=True)
# Expected: unsuccessful passes have an opponent (or no) recipient -> the Recipient must never be a feature.

# %% 40-s windows: switches (Codabench target) and the persistence baseline
if window_rows:
    W = pd.concat(window_rows, ignore_index=True)
    Y = np.vstack(W.pop("_f1_input").to_numpy())
    dist = W["switches"].value_counts().sort_index().rename("windows").to_frame()
    dist["share"] = (dist["windows"] / len(W)).round(3)
    data.save_table(dist, "labels_switches_per_40s_window", index=True)
    pers = models.persistence(W["poss0"].to_numpy())
    print(f"windows: {len(W)}, mean switches per window: {W['switches'].mean():.2f}")
    print(f"persistence baseline (all windows): macro F1 = {models.macro_f1(Y, pers):.3f}, "
          f"switch-count MAE = {models.switch_mae(Y, pers):.3f}")
