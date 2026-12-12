"""
[TASK 1 TESTS 3, 12 Dec evening, branch elena-final-tests-2026-12-12] Asked by Elena. Same method as
phase8_task1_tests.py (6 matches, each left out once, settings chosen inside the 5 training matches, kit scoring,
threshold 0.50). Base M1 = 10 Dec model + pass in flight.

  R1  M1 without proximity & pressing, support area and ball movement
  R2  R1 without the three "out of play" ball variables only (near_touchline, near_goalline, out_soon): the windows
      are chosen so that the ball stays in play for the 40 s after the cutoff, so the ball never goes out there
  K1  + contact with the ball (submission/phase8_features.py, second set)
  K2  load of the 3 opponents nearest to the ball carrier, last 10 s, instead of the team load; K2b: as well as it;
      K2c: the same over 40 s instead of the team load
  K3  + offside position of teammates
  K4  K1 + K2b + K3
  Combinations: R2 + K3, R2 + K1 + K3, R1 + K3
Also: how often the possession changes soon after a cutoff, by contact with the ball (football check).
Run from final_team_tech/:  python harness/phase8_task1_tests3.py      Results: outputs/phase8/task1_tests3.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness")); sys.path.insert(0, str(ROOT / "submission"))
import phase2_task1 as p2  # noqa: E402
import phase8_task1_tests as t8  # noqa: E402

Y, P0, MATCH, MATCHES = t8.Y, t8.P0, t8.MATCH, t8.MATCHES
_w = [np.load(ROOT / "outputs" / "windows_phase8" / f"{m}.npz") for m in MATCHES]
NAMES = list(_w[0]["names"]); NEW = np.concatenate([w["features"] for w in _w])


def new(*names):
    return np.column_stack([NEW[:, NAMES.index(n)] for n in names])


def groups_design(groups, replace=None, add=()):
    cols = []
    for g in groups:
        if replace and g in replace:
            cols.append(replace[g]); continue
        cols.append(t8.design([g]))
    return np.column_stack(cols + list(add))


ALL = list(t8.GROUPS)
WITHOUT3 = [g for g in ALL if g not in ("proximity & pressing", "support area", "ball movement")]
BALL_IN_PLAY = np.column_stack([t8.S * (t8.hs.col(t8.D, f) - np.nanmean(t8.hs.col(t8.D, f)))
                                if f in t8.hs.SIGNED else t8.hs.col(t8.D, f) for f in ["ball_speed", "ball_free"]])
CONTACT = new("d_opp_carrier", "opp_within_2m", "opponent_on_ball", "carrier_ball_dist")
OFFSIDE = new("offside_mates", "offside_mates_30m", "offside_open_options")
RUNS = {
    "M1 (10 Dec + pass in flight)": groups_design(ALL),
    "R1 without proximity & pressing, support area, ball movement": groups_design(WITHOUT3),
    "R2 without the out-of-play ball variables only": groups_design(ALL, {"ball movement": BALL_IN_PLAY}),
    "K1 + contact with the ball": groups_design(ALL, add=[CONTACT]),
    "K2 load of the 3 nearest opponents (10 s) instead of team load": groups_design(ALL, {"load": new("opp3_effort10")}),
    "K2b team load + load of the 3 nearest opponents (10 s)": groups_design(ALL, add=[new("opp3_effort10")]),
    "K2c load of the 3 nearest opponents (40 s) instead of team load": groups_design(ALL, {"load": new("opp3_effort40")}),
    "K3 + offside position of teammates": groups_design(ALL, add=[OFFSIDE]),
    "K4 + contact + nearest opponents' load + offside": groups_design(ALL, add=[CONTACT, new("opp3_effort10"), OFFSIDE]),
    "R2 + K3 offside": groups_design(ALL, {"ball movement": BALL_IN_PLAY}, add=[OFFSIDE]),
    "R2 + K1 contact + K3 offside": groups_design(ALL, {"ball movement": BALL_IN_PLAY}, add=[CONTACT, OFFSIDE]),
    "R1 + K3 offside": groups_design(WITHOUT3, add=[OFFSIDE]),
}


def football_check():
    """Share of windows where the possession has changed by 2 s, 10 s and 40 s after the cutoff, by contact."""
    keep = (Y == P0[:, None])
    changed = lambda s: 1 - keep[:, 25 * s - 1].astype(float)
    any_by = lambda s: (~keep[:, :25 * s]).any(axis=1).astype(float)
    groups = {"all windows": np.ones(len(Y), bool),
              "opponent nearest to the ball (< 2 m)": new("opponent_on_ball")[:, 0] == 1,
              "an opponent within 2 m of the carrier": new("opp_within_2m")[:, 0] >= 1,
              "nearest opponent 2-5 m from the carrier": (new("d_opp_carrier")[:, 0] > 2) & (new("d_opp_carrier")[:, 0] <= 5),
              "nearest opponent > 5 m from the carrier": new("d_opp_carrier")[:, 0] > 5,
              "ball in flight": t8.design(["pass in flight"])[:, 0] > 0.5}
    out = {}
    for name, rows in groups.items():
        out[name] = {"share of windows": float(rows.mean()),
                     "a change within 2 s": float(any_by(2)[rows].mean()),
                     "a change within 10 s": float(any_by(10)[rows].mean()),
                     "other team on the ball at 40 s": float(changed(40)[rows].mean())}
    return out


if __name__ == "__main__":
    res = {"football check": football_check()}
    for k, v in res["football check"].items():
        print(f"{k:42s} " + " | ".join(f"{a} {b:.2f}" for a, b in v.items()), flush=True)
    ref = None
    for name, X in RUNS.items():
        Q, inner, picks = t8.run(X)
        r = t8.report(t8.label(Q, 0.5, P0), {"C chosen": picks})
        ref = ref or r
        r["F1 better than M1 in"] = sum(r["by_match"][m]["f1"] > ref["by_match"][m]["f1"] for m in MATCHES)
        r["switch MAE better than M1 in"] = sum(r["by_match"][m]["switch_mae"] < ref["by_match"][m]["switch_mae"]
                                               for m in MATCHES)
        res[name] = r
        print(f"{name:66s} F1 {r['f1']:.3f} ({r['F1 better than M1 in']}/6) | MAE {r['switch_mae']:.2f} "
              f"({r['switch MAE better than M1 in']}/6) | bands " + " ".join(f"{b:.3f}" for b in r["bands"])
              + f" | switches {r['switches_predicted']:.2f}", flush=True)
    (t8.OUT / "task1_tests3.json").write_text(json.dumps(res, indent=1))
