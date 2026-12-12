"""
[TASK 2 TESTS, 12 Dec, branch elena-final-tests-2026-12-12] Which kind of effort matters for pitch control, and the
control with offside. Final Task 2 model (Ridge on the change of the home share in each second, smooth output, alpha
chosen inside the training matches), 6 matches, each left out once, kit scoring.

  no load                   the final variables without load (= Mila's S4)
  load 40 s                 + effort_home, effort_away over the last 40 s (= the current final model)
  load 10 s                 + the same over the last 10 s, from positions as effort40 (submission/phase8_features.py)
  load 10 s, kit            + the same from the kit's acceleration arrays, which skip dead-ball frames (Mila's L1,
                            harness/build_load_measures.py)
  load 40 s + 10 s
  best + control w/ offside the best of the above + the home share with the offside players left out
Run from final_team_tech/:  python harness/phase8_task2_tests.py      Results: outputs/phase8/task2_tests.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "harness")); sys.path.insert(0, str(ROOT / "submission"))
import harness as hs  # noqa: E402
import phase3_task2 as p3  # noqa: E402
import phase4_load as p4  # noqa: E402

D, MATCH, MATCHES = p4.D, p4.MATCH, p4.MATCHES
ALL = np.ones(len(p4.P0), bool)
_w = [np.load(ROOT / "outputs" / "windows_phase8" / f"{m}.npz") for m in MATCHES]
NAMES = list(_w[0]["names"]); NEW = np.concatenate([w["features"] for w in _w])
new = lambda n: NEW[:, NAMES.index(n)]
_l = [np.load(ROOT / "outputs" / "windows" / f"{m}_load.npz") for m in MATCHES]       # harness/build_load_measures.py
LN = list(_l[0]["names"]); LV = np.concatenate([w["values"] for w in _l])
kit = lambda n: LV[:, LN.index(n)]


def design(train, load):
    S = p4.S

    def signed(names):
        return [S * (hs.col(D, f) - np.nanmean(hs.col(D, f)[train])) for f in names]
    cols = {"40": [hs.col(D, "effort_home"), hs.col(D, "effort_away")],
            "10": [new("effort10_home"), new("effort10_away")],
            "10kit": [kit("L1_home"), kit("L1_away")],
            "offside": [new("control_home_offside") - 0.5]}
    out = [c for k in load for c in cols[k]]
    out += [hs.col(D, "control_home_now") - 0.5, S] + signed(hs.STATE) + signed(["ball_x", "ball_y_abs"])
    out += signed(["proximity_ratio", "pressure_carrier"]) + signed(["support_area"])
    out += signed(hs.BALL) + [hs.col(D, f) for f in hs.DYNAMICS]
    return np.column_stack(out)


def task2(load):
    blocks = p4.lomo(lambda tr: design(tr, load), p4.T2,
                     lambda va, p: float(np.mean(np.abs(p3.staircase(p4.C_NOW[va][:, None] + p) - p4.HOME[va]))),
                     lambda te, p: p4.C_NOW[te][:, None] + p)
    pred = p3.interpolate(blocks, p4.START)
    return {"pooled": p4.task2_scores(pred, ALL), "by_match": {m: p4.task2_scores(pred, MATCH == m) for m in MATCHES}}


if __name__ == "__main__":
    res = {}
    for name, load in [("no load", []), ("load 40 s", ["40"]), ("load 10 s", ["10"]), ("load 40 s + 10 s", ["40", "10"]),
                       ("load 10 s, kit acceleration (Mila's L1)", ["10kit"]), ("load 40 s + 10 s kit", ["40", "10kit"]),
                       ("no load + control with offside", ["offside"]), ("load 10 s + control with offside", ["10", "offside"])]:
        res[name] = task2(load)
        p = res[name]["pooled"]
        print(f"{name:34s} " + " | ".join(f"{p[k]:.2f}" for k in ("mae_0_10", "mae_10_20", "mae_20_30", "mae_30_40", "mae_0_40")),
              flush=True)
    base = res["no load"]["by_match"]
    for name in res:
        better = sum(res[name]["by_match"][m]["mae_0_40"] < base[m]["mae_0_40"] for m in MATCHES)
        res[name]["better than no load in"] = better
        print(f"  {name}: better than no load in {better}/6 matches (0-40 s)")
    out = ROOT / "outputs" / "phase8"; out.mkdir(parents=True, exist_ok=True)
    (out / "task2_tests.json").write_text(json.dumps(res, indent=1))
