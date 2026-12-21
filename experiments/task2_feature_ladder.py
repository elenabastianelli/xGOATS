"""
Task 2 results presented like the Team Tech 2 report (Table 6): the TT2 Ridge with the variables added step by step
(the same ladder as TT2), now on the Codabench windows, each match left out once, penalty chosen inside, smooth
(interpolated) output, MAE in percentage points in the 4 Codabench bands and over 0-40 s.
  S0 State              home control now, home on the ball, possession history (x home-on-ball sign)
  S1 + Zone & control   ball x towards the goal attacked, ball |y|
  S2 + Proximity & pressing
  S3 + Support area
  S4 + Ball movement and projection   ball speed, ball free, near lines, out soon; control trend 5 s; players
                                      projected 2 s and 5 s ahead
  S5 + Load             effort40 of home and away
Run from the repository root (environment xgoats-codabench):  python experiments/task2_feature_ladder.py   Results: outputs/phase3/
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import evaluation_harness as hs  # noqa: E402
import task2_ridge_ideas as p3  # noqa: E402
import load_analysis as p4  # noqa: E402

D, MATCH, MATCHES, S = p4.D, p4.MATCH, p4.MATCHES, p4.S
GROUPS = {"S0 State": hs.STATE, "S1 + Zone & control": ["ball_x", "ball_y_abs"],
          "S2 + Proximity & pressing": ["proximity_ratio", "pressure_carrier"], "S3 + Support area": ["support_area"],
          "S4 + Ball movement and projection": hs.BALL, "S5 + Load": []}


def design(train, steps):
    cols = [hs.col(D, "control_home_now") - 0.5, S]
    for st in steps:
        for f in GROUPS[st]:
            x = hs.col(D, f); cols.append(S * (x - np.nanmean(x[train])))
        if st == "S4 + Ball movement and projection":
            cols += [hs.col(D, f) for f in hs.DYNAMICS]
        if st == "S5 + Load":
            cols += [hs.col(D, "effort_home"), hs.col(D, "effort_away")]
    return np.column_stack(cols)


if __name__ == "__main__":
    ALL = np.ones(len(p4.P0), bool)
    rows = {}
    persist = np.repeat(p4.START[:, None], 1000, axis=1)
    mean_share = np.zeros_like(persist)
    for m in MATCHES:
        mean_share[MATCH == m] = p4.HOME[MATCH != m].mean()
    rows["Persistence (baseline)"] = persist
    rows["Mean home share (baseline)"] = mean_share
    staff = np.load(ROOT / "outputs" / "phase1" / "predictions.npz")["Staff baseline (kit)|task2"]
    rows["Staff baseline (Codabench starter kit)"] = staff
    steps = list(GROUPS)
    for k, st in enumerate(steps):
        use = steps[:k + 1]
        blocks = p4.lomo(lambda tr, use=use: design(tr, use), p4.T2,
                         lambda va, p: float(np.mean(np.abs(p3.staircase(p4.C_NOW[va][:, None] + p) - p4.HOME[va]))),
                         lambda te, p: p4.C_NOW[te][:, None] + p)
        rows[f"Ridge, {st}"] = p3.interpolate(blocks, p4.START)
        print(st, "done", flush=True)
    res = {k: p4.task2_scores(v, ALL) for k, v in rows.items()}
    (ROOT / "outputs" / "phase3").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "phase3" / "task2_ladder.json").write_text(json.dumps(res, indent=1))
    print(f"\n{'Model':42s} {'0-10':>6s} {'10-20':>6s} {'20-30':>6s} {'30-40':>6s} {'0-40':>6s}")
    for k, r in res.items():
        print(f"{k:42s} " + " ".join(f"{r[x]:6.2f}" for x in ("mae_0_10", "mae_10_20", "mae_20_30", "mae_30_40", "mae_0_40")))
