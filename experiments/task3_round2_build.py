"""
[TASK 3 ROUND 2, 12 Dec] New clues, 3 per event, FIXED IN ADVANCE (before any result), from the team's ideas
(Task 3 plan of 12 Dec). Same windows as round 1 (official + 1-s training windows from
experiments/task3_build_features.py, read from outputs/task3/<match>.npz); only frames and events available up to the cutoff.

Shots (view of the team on the ball P; attacked goal = the round-1 validated direction, 99.7 % agreement):
  momentum_10s        metres the ball advanced toward the goal P attacks in the last 10 s (counterattack 40 vs 2)
  unmarked_near_goal  P players within 25 m of the attacked goal with no opponent within 3 m
  box_last_20s        1 if the ball was inside the attacked penalty area at any frame of the last 20 s, else 0
Fouls:
  time_since_switch   seconds since the ball last changed team (valid labels 1/2 only; max 120)
  duels_30s           TacklingGame events in the last 30 s, counted ONLY if their event time AND their availability
                      time are <= the cutoff (the kit's prefix() rule; some events arrive up to 7 s late)
  local_load          mean effort40 of the 4 players (both teams) nearest the ball at the cutoff

Checks (the script stops if one fails):
  - the windows are the round-1 windows (official = the kit's manifest);
  - no future: the new clues recomputed on the kit's prefix() are identical at sampled cutoffs (17 per half);
  - no late events: an extra count with the event time only (ignoring availability) is reported, to show how many
    duels the availability rule removes.
Run from the repository root after experiments/task3_build_features.py:  python experiments/task3_round2_build.py
Output: outputs/task3/round2_<match>.npz, outputs/task3/round2_build.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from task3_build_features import (MATCHES, OUT, HALF_L, BOX_DEPTH, BOX_HW, LOOKBACK, DIRECTION, cutoffs, last_finite,  # noqa: E402
                         team_on_ball, attacked_goal_x, load_half, prefix)

NEW_SHOT = ["momentum_10s", "unmarked_near_goal", "box_last_20s"]
NEW_FOUL = ["time_since_switch", "duels_30s", "local_load"]
NEW = NEW_SHOT + NEW_FOUL
MOMENTUM_S, BOX_S, DUEL_S = 10, 20, 30
NEAR_GOAL_M, MARK_M, NEAREST_K, MAX_SWITCH_S = 25.0, 3.0, 4, 120.0


def new_clues(tr, late_ok=False):
    """tr = the match up to the cutoff (last frame = cutoff). Values in NEW order."""
    c = len(tr["possession"]) - 1
    tc = float(tr["time"][c])
    out = dict.fromkeys(NEW, np.nan)
    et, ty = np.asarray(tr["event_time"], float), np.asarray(tr["event_type"])
    avail = np.asarray(tr["event_available_time"], float) <= tc
    ok = (ty == "TacklingGame") & (et > tc - DUEL_S) & (et <= tc) & (avail | late_ok)
    out["duels_30s"] = float(ok.sum())
    poss = np.asarray(tr["possession"][:c + 1])
    valid = np.flatnonzero((poss == 1) | (poss == 2))
    p0 = team_on_ball(tr["possession"], c)
    if len(valid):
        lab = poss[valid]
        ch = np.flatnonzero(lab[1:] != lab[:-1])
        last = valid[ch[-1] + 1] if len(ch) else 0
        out["time_since_switch"] = float(min((c - last) / 25.0, MAX_SWITCH_S))
    ball_all = np.asarray(tr["ball"], float)
    ball, kb = last_finite(ball_all, c)
    if not np.isfinite(ball).all():
        return [out[n] for n in NEW]
    xy = np.vstack([np.asarray(tr["home"][c], float), np.asarray(tr["away"][c], float)])
    ef = np.concatenate([np.asarray(tr["home_effort40"][c], float), np.asarray(tr["away_effort40"][c], float)])
    d = np.hypot(*(xy - ball).T)
    use = np.isfinite(d) & np.isfinite(ef)
    if use.sum() >= NEAREST_K:
        near = np.argsort(np.where(use, d, np.inf))[:NEAREST_K]
        out["local_load"] = float(ef[near].mean())
    if p0 is None:
        return [out[n] for n in NEW]
    P, D = ("home", "away") if p0 == 1 else ("away", "home")
    attack = attacked_goal_x(tr[P], c, LOOKBACK[DIRECTION])
    if not np.isfinite(attack):
        return [out[n] for n in NEW]
    s = np.sign(attack)
    b_old, k_old = last_finite(ball_all, max(c - MOMENTUM_S * 25, 0))
    if k_old >= 0:
        out["momentum_10s"] = float(s * (ball[0] - b_old[0]))
    xyP, xyD = np.asarray(tr[P][c], float), np.asarray(tr[D][c], float)
    near_goal = np.hypot(xyP[:, 0] - attack, xyP[:, 1]) <= NEAR_GOAL_M
    dD = np.hypot(xyP[:, None, 0] - xyD[None, :, 0], xyP[:, None, 1] - xyD[None, :, 1])
    with np.errstate(invalid="ignore"):
        marked = np.nanmin(np.where(np.isfinite(dD), dD, np.inf), axis=1) <= MARK_M
    out["unmarked_near_goal"] = float(np.sum(near_goal & ~marked))
    bb = ball_all[max(c - BOX_S * 25, 0):c + 1]
    fin = np.isfinite(bb).all(axis=1)
    inbox = fin & (np.abs(bb[:, 0] - attack) <= BOX_DEPTH) & (np.abs(bb[:, 1]) <= BOX_HW) & (np.sign(bb[:, 0]) == s)
    out["box_last_20s"] = float(inbox.any())
    return [out[n] for n in NEW]


if __name__ == "__main__":
    rng = np.random.default_rng(12)
    checked, mismatches, late_removed, report = 0, [], 0, {}
    for m in MATCHES:
        old = np.load(OUT / f"{m}.npz")
        store = {}
        for h in old["halves"]:
            data = load_half(m, h)
            n = len(data["time"])
            view = lambda c: {k: (v[:c + 1] if isinstance(v, np.ndarray) and v.ndim and len(v) == n else v)
                              for k, v in data.items()}
            for name, step in (("official", 750), ("S1", 25)):
                cut = old[f"{name}_{h}_cut"]
                assert np.array_equal(cut, cutoffs(data["active"], step)), "windows must be the round-1 windows"
                X = np.array([new_clues(view(c)) for c in cut], float)
                store[f"{name}_{h}_Xnew"] = X
                if name == "S1":
                    late = np.array([new_clues(view(c), late_ok=True)[NEW.index("duels_30s")] for c in cut])
                    late_removed += int(np.sum(late - X[:, NEW.index("duels_30s")]))
            for c in rng.choice(old[f"S1_{h}_cut"], 17, replace=False):                 # no future
                a, b = np.array(new_clues(view(c))), np.array(new_clues(prefix(data, c)))
                checked += 1
                if not np.array_equal(np.nan_to_num(a, nan=-999), np.nan_to_num(b, nan=-999)):
                    mismatches.append(f"{m} {h} cutoff {int(c)}")
        np.savez_compressed(OUT / f"round2_{m}.npz", names=np.array(NEW), **store)
        S1 = np.vstack([store[f"S1_{h}_Xnew"] for h in old["halves"]])
        report[m] = {n: {"empty_share": float(np.isnan(S1[:, i]).mean()), "median": float(np.nanmedian(S1[:, i]))}
                     for i, n in enumerate(NEW)}
        print(m, "done", flush=True)
    if mismatches:
        print("PREFIX CHECK FAILED at:", mismatches)
    assert not mismatches, "Prefix check failed"
    (OUT / "round2_build.json").write_text(json.dumps({"prefix_checked": checked, "prefix_identical": checked,
                                                       "late_duels_removed_S1": late_removed, "by_match": report}, indent=1))
    print(f"prefix check: {checked} of {checked} cutoffs identical with the kit's prefix()")
    print(f"duels removed by the availability rule (summed over 1-s windows): {late_removed}")
    for m in MATCHES:
        print(m, {n: (round(v['empty_share'], 3), round(v['median'], 2)) for n, v in report[m].items()})
