"""
[TASK 3, 11 Dec] Phase B of the Task 3 plan: DESCRIPTIVE ONLY (correction 1). For each clue fixed in advance,
the event rate in the most "dangerous" windows (top 10 / 5 / 2 % of the clue), on the official windows and on the
1-s windows, overall and match by match. One clue at a time: a weak single-clue signal does not rule out that
combinations of clues help (Phase C runs regardless). Nothing here is used to choose clues.
Danger direction (fixed in advance): shots = small distance, large angle, more attackers in the box, ball moving toward
goal; fouls = small opponent distance, fast closing, more opponents within 5 m, more possession changes.
[REVIEW] For each group: the ACTUAL share of windows selected (discrete clues have ties, so "top 2 %" can select more),
the number of windows and of DISTINCT events; a match counts as "> 50 %" only with minimum support (>= 10 windows and
>= 3 distinct events in that match). The attacked-goal clues are EXPLORATORY (added after a first look at Phase B).
Run from the repository root after experiments/task3_build_features.py:  python experiments/task3_single_feature_screening.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from task3_build_features import MATCHES, NAMES, SHOT, FOUL, OUT  # noqa: E402

DANGER = {"dist_goal": -1, "goal_angle": 1, "attackers_in_box": 1, "ball_to_goal": 1,
          "opp_dist": -1, "closing_speed": 1, "opp_within_5m": 1, "switches_10s": 1,
          "dist_attack": -1, "angle_attack": 1, "ball_to_attack": 1}
EXPLORATORY = ["dist_attack", "angle_attack", "ball_to_attack"]
MIN_WINDOWS, MIN_EVENTS = 10, 3


def load(set_name):
    X, y, m, ids = [], [], [], {"shot": [], "foul": []}
    for match in MATCHES:
        z = np.load(OUT / f"{match}.npz")
        for h in z["halves"]:
            X.append(z[f"{set_name}_{h}_X"]); y.append(z[f"{set_name}_{h}_y"]); m += [match] * len(z[f"{set_name}_{h}_y"])
            for e in ("shot", "foul"):
                ids[e].append(np.where(z[f"{set_name}_{h}_{e}_ids"] >= 0, z[f"{set_name}_{h}_{e}_ids"] + MATCHES.index(match) * 10 ** 7, -1))
    return np.vstack(X), np.vstack(y), np.array(m), {e: np.vstack(v) for e, v in ids.items()}


def distinct(id_rows):
    v = id_rows.ravel()
    return int(len(np.unique(v[v >= 0])))


if __name__ == "__main__":
    res = {}
    for set_name in ("official", "S1"):
        X, y, m, ids = load(set_name)
        res[set_name] = {"base_rate": {"shot": float(y[:, 0].mean()), "foul": float(y[:, 1].mean())}, "clues": {}}
        print(f"\n== {set_name}: {len(y)} windows; base rate shots {y[:, 0].mean():.1%}, fouls {y[:, 1].mean():.1%}")
        for event, k, clue_list in (("shot", 0, SHOT + EXPLORATORY), ("foul", 1, FOUL)):
            for clue in clue_list:
                v = DANGER[clue] * X[:, NAMES.index(clue)]
                ok = np.isfinite(v)
                row = {"exploratory": clue in EXPLORATORY}
                for top in (10, 5, 2):
                    cut = np.nanpercentile(v[ok], 100 - top)
                    sel = ok & (v >= cut)
                    by_match = {}
                    for mm in MATCHES:
                        s = sel & (m == mm)
                        by_match[mm] = {"windows": int(s.sum()), "rate": float(y[s, k].mean()) if s.sum() else None,
                                        "distinct_events": distinct(ids[event][s])}
                    supported = [b for b in by_match.values() if b["windows"] >= MIN_WINDOWS and b["distinct_events"] >= MIN_EVENTS]
                    row[f"top{top}"] = {"windows": int(sel.sum()), "share_selected": float(sel.sum() / ok.sum()),
                                        "rate": float(y[sel, k].mean()), "distinct_events": distinct(ids[event][sel]),
                                        "matches_above_50pct_with_support": int(sum(b["rate"] > 0.5 for b in supported)),
                                        "matches_with_support": len(supported), "by_match": by_match}
                res[set_name]["clues"][clue] = row
                print(f"  {event:4s} {clue:16s}{' (expl.)' if clue in EXPLORATORY else '        '} " + " | ".join(
                    f"top {t:2d}% -> {row[f'top{t}']['share_selected']:5.1%} sel: {row[f'top{t}']['rate']:4.0%} of {row[f'top{t}']['windows']:4d}"
                    f" ({row[f'top{t}']['distinct_events']:3d} ev; >50% in {row[f'top{t}']['matches_above_50pct_with_support']}/{row[f'top{t}']['matches_with_support']})"
                    for t in (10, 5, 2)))
    (OUT / "phaseB.json").write_text(json.dumps(res, indent=1))
