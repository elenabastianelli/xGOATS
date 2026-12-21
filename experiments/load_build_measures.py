"""
Project plan, phase 4, alternative load measures L1-L3 (defined in the plan before testing), for every official window.

Effort of a player over a window = sum of |acceleration| x time step over the frames where the kit's acceleration
exists (dead-ball frames have none), divided by the share of frames where it exists (players with a share >= 0.5 and
on the pitch at the cutoff). Team value = mean over its players.
  L1  short window: effort over the last 10 s (250 frames), every player of the team
  L2  near-ball:    effort over 40 s (the kit's effort40 / coverage40) of the 3 players of the team nearest the ball
  L3  front line:   effort over 40 s of the 3 most advanced outfield players of the team (towards the goal it
                    attacks; the deepest player = goalkeeper is left out)
Values for the team on the ball (P) and the defending team (D), and for home and away.
Run from the repository root (environment xgoats-codabench):  python experiments/load_build_measures.py    Output: outputs/windows/<m>_load.npz
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paths import CODABENCH_DIR  # noqa: E402  (folders outside git: see paths.py)
sys.path.insert(0, str(ROOT / "submission"))
import tt2_features  # noqa: E402

MATCHES = ["J03WMX", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
NAMES = [f"{m}_{t}" for m in ("L1", "L2", "L3") for t in ("P", "D", "home", "away")]


def team_values(z, s, c, ball, sign):
    xy = z[s][c]
    on = np.isfinite(xy).all(axis=1)
    # L1: last 250 frames
    a = z[f"{s}_acceleration"][c - 249:c + 1]
    dt = np.r_[np.diff(z["time"][c - 250:c + 1])][:, None]
    valid = np.isfinite(a)
    e10 = np.where(valid, np.abs(a) * dt, 0).sum(axis=0)
    cov10 = valid.mean(axis=0)
    ok = on & (cov10 >= 0.5)
    L1 = float(np.mean(e10[ok] / cov10[ok])) if ok.any() else np.nan
    # 40-s effort per player (the kit's arrays)
    e40, cov40 = z[f"{s}_effort40"][c], z[f"{s}_effort_coverage40"][c]
    per = np.where(on & (cov40 >= 0.5) & np.isfinite(e40), e40 / np.where(cov40 > 0, cov40, 1), np.nan)
    idx = np.flatnonzero(on & np.isfinite(per))
    L2 = L3 = np.nan
    if len(idx) >= 3 and np.isfinite(ball).all():
        near = idx[np.argsort(np.hypot(*(xy[idx] - ball).T))[:3]]
        L2 = float(np.mean(per[near]))
    if len(idx) >= 4:
        adv = sign * xy[idx, 0]
        outfield = idx[np.argsort(adv)][1:]                    # deepest player (goalkeeper) left out
        front = outfield[np.argsort(sign * xy[outfield, 0])][-3:]
        L3 = float(np.mean(per[front]))
    return L1, L2, L3


def build(match):
    man = json.loads((CODABENCH_DIR / match / "manifest.json").read_text())
    w = np.load(ROOT / "outputs" / "windows" / f"{match}.npz")
    rows = []
    for half in man["halves"]:
        with np.load(CODABENCH_DIR / match / f"{half}.npz") as zz:
            z = {k: zz[k] for k in ("home", "away", "ball", "time", "home_acceleration", "away_acceleration",
                                     "home_effort40", "away_effort40", "home_effort_coverage40", "away_effort_coverage40")}
        sign_home = tt2_features.attack_sign(z["home"], z["away"])
        for win in [x for x in man["windows"]["task1"] if x["half"] == half]:
            c = win["cutoff_index"]
            ball = z["ball"][c]
            vals = {s: team_values(z, s, c, ball, sign_home if s == "home" else -sign_home) for s in ("home", "away")}
            rows.append((win["id"], vals))
    assert [r[0] for r in rows] == list(w["ids"])
    p0 = w["p0"]
    out = np.full((len(rows), len(NAMES)), np.nan)
    for k, (_, v) in enumerate(rows):
        P, D = ("home", "away") if p0[k] == 1 else ("away", "home")
        for j, L in enumerate(("L1", "L2", "L3")):
            out[k, NAMES.index(f"{L}_P")] = v[P][j]; out[k, NAMES.index(f"{L}_D")] = v[D][j]
            out[k, NAMES.index(f"{L}_home")] = v["home"][j]; out[k, NAMES.index(f"{L}_away")] = v["away"][j]
    np.savez_compressed(ROOT / "outputs" / "windows" / f"{match}_load.npz", values=out, names=np.array(NAMES),
                        ids=w["ids"])
    return f"{match}: {len(rows)} windows; missing share per measure: " + \
        ", ".join(f"{n} {np.mean(~np.isfinite(out[:, i])):.2f}" for i, n in enumerate(NAMES) if n.endswith("_P"))


if __name__ == "__main__":
    for m in MATCHES:
        print(build(m), flush=True)
