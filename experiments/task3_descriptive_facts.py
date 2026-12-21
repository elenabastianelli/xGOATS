"""
[TASK 3 ROUND 2, 12 Dec] Football facts, DESCRIPTIVE ONLY (not used by any model, not available on Codabench).
  1. Which team commits the fouls: the team that had the ball 1 s before the foul (last valid possession label in the
     2 s before that moment) or the other team.
  2. Roles of the players who foul and shoot, from the official starting positions in the DFL match information files
     (PlayingPosition: TW goalkeeper; IV*, LV, RV defenders; ST* forwards; every other code midfielder). "Per player" =
     divided by the number of STARTERS in that role (substitutes and minutes played are not counted: approximate).
Needs the DFL match information files (paths.DATA_DIR, or XGOATS_DATA_DIR) and the converted matches.
Run from the repository root:  python experiments/task3_descriptive_facts.py      Output: outputs/task3/facts.json
"""
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "pipeline"))
import paths  # noqa: E402
from task3_build_features import MATCHES, OUT, load_half  # noqa: E402


def role(code):
    if code == "TW":
        return "goalkeeper"
    if code.startswith("IV") or code in ("LV", "RV"):
        return "defender"
    if code.startswith("ST"):
        return "forward"
    return "midfielder"


if __name__ == "__main__":
    by_team, foul_role, shot_role, starters, unknown = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), 0
    for m in MATCHES:
        info = sorted(paths.DATA_DIR.glob(f"*matchinformation*{m}.xml"))
        assert info, f"match information file for {m} not found in {paths.DATA_DIR}"
        xml = info[0].read_text(encoding="utf-8")
        home = re.search(r'HomeTeamId="([^"]+)"', xml).group(1)
        pos = dict(re.findall(r'PersonId="([^"]+)"[^>]*?PlayingPosition="([^"]+)"', xml))
        for pid, st in re.findall(r'PersonId="([^"]+)"[^>]*?Starting="(true|false)"', xml):
            if st == "true" and pid in pos:
                starters[role(pos[pid])] += 1
        for h in ("firstHalf", "secondHalf"):
            d = load_half(m, h)
            t, poss = d["time"], d["possession"]
            for et, ty, at in zip(d["event_time"], d["event_type"], d["event_attributes"]):
                a = json.loads(at)
                if ty == "Foul" and "TeamFouler" in a:
                    k = int(np.searchsorted(t, et - 1.0))
                    lab = poss[max(k - 50, 0):k + 1]; lab = lab[(lab == 1) | (lab == 2)]
                    if len(lab):
                        had_ball = (lab[-1] == 1) == (a["TeamFouler"] == home)
                        by_team["fouler's team had the ball" if had_ball else "fouler's team did not have the ball"] += 1
                    if a.get("Fouler") in pos:
                        foul_role[role(pos[a["Fouler"]])] += 1
                    else:
                        unknown += 1
                if ty == "ShotAtGoal" and a.get("Player") in pos:
                    shot_role[role(pos[a["Player"]])] += 1
    per = {r: {"starters": starters[r], "fouls": foul_role[r], "shots": shot_role[r],
               "fouls_per_starter": round(foul_role[r] / starters[r], 2), "shots_per_starter": round(shot_role[r] / starters[r], 2)}
           for r in ("defender", "midfielder", "forward")}
    res = {"fouls_by_team": dict(by_team), "by_role": per, "fouls_unknown_fouler": unknown}
    (OUT / "facts.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
