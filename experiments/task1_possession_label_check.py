"""
[CHECK, 12 Dec] How the possession target (DFL BallPossession, the Task 1 ground truth) is assigned, inside the frames
that Task 1 windows read (in-play spells of 80 s or more). For every possession change:
  - distance from the ball to the nearest player of the team that gets the ball, and of the team that loses it, at the
    change frame;
  - lead time: for how long, just before the change, a player of the new team was already the nearest to the ball and
    within 2 m of it (the ball already "physically" with the new team while the flag still says the old team);
  - whether the ball was moving fast (> 5 m/s, i.e. a pass or a shot) at the change.
Also: how often, at a frame, the player nearest to the ball (within 2 m) is not from the team flagged in possession.
Run from the repository root:  python experiments/task1_possession_label_check.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paths import CODABENCH_DIR  # noqa: E402

MATCHES = ["J03WMX", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
NEAR = 2.0


def spells(active, min_len=2000):
    x = np.r_[0, active.astype(int), 0]
    s, e = np.flatnonzero(np.diff(x) == 1), np.flatnonzero(np.diff(x) == -1)
    return [(a, b) for a, b in zip(s, e) if b - a >= min_len]


rows, mism, tot = [], 0, 0
for m in MATCHES:
    man = json.loads((CODABENCH_DIR / m / "manifest.json").read_text())
    for half in man["halves"]:
        d = dict(np.load(CODABENCH_DIR / m / f"{half}.npz"))
        p, ball = d["possession"].astype(int), d["ball"]
        dist = {t: np.nanmin(np.hypot(*(d[t] - ball[:, None, :]).transpose(2, 0, 1)), axis=1) for t in ("home", "away")}
        near_team = np.where(dist["home"] < dist["away"], 1, 2)
        near_ok = np.minimum(dist["home"], dist["away"]) < NEAR
        speed = np.r_[np.nan, np.hypot(*np.diff(ball, axis=0).T) * 25]
        for a, b in spells(d["active"]):
            seg = slice(a, b)
            ok = near_ok[seg]
            tot += ok.sum(); mism += (near_team[seg][ok] != p[seg][ok]).sum()
            for f in np.flatnonzero(p[a + 1:b] != p[a:b - 1]) + a + 1:
                new = p[f]
                dn = dist["home" if new == 1 else "away"][f]; do = dist["away" if new == 1 else "home"][f]
                k = 0                                       # lead: frames before f with a new-team player nearest, < 2 m
                while f - k - 1 >= a and near_team[f - k - 1] == new and near_ok[f - k - 1]:
                    k += 1
                rows.append((dn, do, k / 25, speed[f]))
r = np.array(rows)
out = {"changes": len(r),
       "new team nearest player at the change: median distance (m)": float(np.nanmedian(r[:, 0])),
       "old team nearest player at the change: median distance (m)": float(np.nanmedian(r[:, 1])),
       "share of changes where the new team was already nearest (< 2 m) before the flag": float(np.mean(r[:, 2] > 0)),
       "lead time when it was (s): median, 75th, 90th percentile": [float(np.percentile(r[r[:, 2] > 0, 2], q)) for q in (50, 75, 90)],
       "share of changes with the ball moving > 5 m/s": float(np.nanmean(r[:, 3] > 5)),
       "frames with a player < 2 m of the ball whose team is not the flagged team": float(mism / tot)}
print(json.dumps(out, indent=1))
(ROOT / "outputs" / "phase8").mkdir(parents=True, exist_ok=True)
(ROOT / "outputs" / "phase8" / "possession_check.json").write_text(json.dumps(out, indent=1))
