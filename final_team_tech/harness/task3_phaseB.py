"""
[TASK 3, 11 Dec, Mila] Phase B of the Task 3 plan: DESCRIPTIVE ONLY (correction 1). For each clue fixed in advance,
the event rate in the most "dangerous" windows (top 10 / 5 / 2 % of the clue), on the official windows and on the
1-s windows, overall and match by match. One clue at a time: a weak single-clue signal does not rule out that
combinations of clues help (Phase C runs regardless). Nothing here is used to choose clues.
Danger direction (fixed in advance): shots = small distance, large angle, more attackers in the box, ball moving toward
goal; fouls = small opponent distance, fast closing, more opponents within 5 m, more possession changes.
Run from final_team_tech/ after harness/task3_build.py:  python harness/task3_phaseB.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
from task3_build import MATCHES, NAMES, SHOT, FOUL, OUT  # noqa: E402

DANGER = {"dist_goal": -1, "goal_angle": 1, "attackers_in_box": 1, "ball_to_goal": 1,
          "opp_dist": -1, "closing_speed": 1, "opp_within_5m": 1, "switches_10s": 1}


def load(set_name):
    X, y, m = [], [], []
    for match in MATCHES:
        z = np.load(OUT / f"{match}.npz")
        for h in z["halves"]:
            X.append(z[f"{set_name}_{h}_X"]); y.append(z[f"{set_name}_{h}_y"]); m += [match] * len(z[f"{set_name}_{h}_y"])
    return np.vstack(X), np.vstack(y), np.array(m)


if __name__ == "__main__":
    res = {}
    for set_name in ("official", "S1"):
        X, y, m = load(set_name)
        res[set_name] = {"base_rate": {"shot": float(y[:, 0].mean()), "foul": float(y[:, 1].mean())}, "clues": {}}
        print(f"\n== {set_name}: {len(y)} windows; base rate shots {y[:, 0].mean():.1%}, fouls {y[:, 1].mean():.1%}")
        for event, k, clue_list in (("shot", 0, SHOT), ("foul", 1, FOUL)):
            for clue in clue_list:
                v = DANGER[clue] * X[:, NAMES.index(clue)]
                ok = np.isfinite(v)
                row = {}
                for top in (10, 5, 2):
                    cut = np.nanpercentile(v[ok], 100 - top)
                    sel = ok & (v >= cut)
                    by_match = {mm: (float(y[sel & (m == mm), k].mean()) if (sel & (m == mm)).sum() else None, int((sel & (m == mm)).sum()))
                                for mm in MATCHES}
                    row[f"top{top}"] = {"windows": int(sel.sum()), "rate": float(y[sel, k].mean()),
                                        "matches_above_50pct": int(sum(1 for r, n in by_match.values() if r is not None and r > 0.5)),
                                        "by_match": by_match}
                res[set_name]["clues"][clue] = row
                print(f"  {event:4s} {clue:16s} " + " | ".join(
                    f"top {t:2d}%: {row[f'top{t}']['rate']:.0%} of {row[f'top{t}']['windows']:4d} (>50% in {row[f'top{t}']['matches_above_50pct']}/6)"
                    for t in (10, 5, 2)))
    (OUT / "phaseB.json").write_text(json.dumps(res, indent=1))
