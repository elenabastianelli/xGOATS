"""
[TASK 3 REVIEW 4b, 11 Dec] Are the precomputed input variables built from the past only?

The prefix() check cannot see whether a value BEFORE the cutoff was computed with frames AFTER it. Here, at sampled
cutoffs, speed, acceleration and effort40 (both teams) and the home Voronoi control are recomputed with the
converter's own functions from the positions CUT AT THE CUTOFF (frames 0..c only) and compared with the supplied
values at the cutoff frame. Identical values = those variables use only the past. The script stops if any differ.
Control: our converter fills control only on the frames Tasks 1-2 need (40 s before and after their cutoffs; checked
identical to the official public match there in Phase 1); elsewhere it is empty, while the official data has it for
every frame. Empty control is counted separately (a converter limitation, not a leak; no Task 3 clue uses control).
Not testable from our side (supplied by the provider, the same at test time): positions themselves (possible
smoothing) and the possession annotation.
Run from the repository root:  python experiments/task3_check_inputs.py      Output: outputs/task3/input_check.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline")); sys.path.insert(0, str(ROOT / "converter"))
import convert_to_codabench as cv  # noqa: E402
from task3_build_features import MATCHES, OUT, cutoffs, load_half  # noqa: E402

PER_HALF = 10


def same(a, b, tol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.all((np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= tol)))


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    res = {"speed": [0, 0], "acceleration": [0, 0], "effort40": [0, 0], "control": [0, 0]}
    control_empty = 0
    bad = []
    for m in MATCHES:
        for h in ("firstHalf", "secondHalf"):
            d = load_half(m, h)
            for c in rng.choice(cutoffs(d["active"], 25), PER_HALF, replace=False):
                act, dt = d["active"][:c + 1], np.diff(d["time"][:c + 1])
                for team in ("home", "away"):
                    sp, ac, ef, _ = cv.kinematics(d[team][:c + 1], act, dt)          # positions cut at the cutoff
                    for name, mine, given in (("speed", sp[c], d[f"{team}_speed"][c]),
                                              ("acceleration", ac[c], d[f"{team}_acceleration"][c]),
                                              ("effort40", ef[c], d[f"{team}_effort40"][c])):
                        ok = same(mine, given); res[name][0] += 1; res[name][1] += ok
                        if not ok:
                            bad.append(f"{name} {m} {h} {team} cutoff {int(c)}")
                if np.isnan(d["control"][c, 0]):                                      # not filled by our converter
                    control_empty += 1; continue
                share = cv.home_share(d["home"][c], d["away"][c])                     # positions at the cutoff only
                ok = same(share, d["control"][c, 0]); res["control"][0] += 1; res["control"][1] += ok
                if not ok:
                    bad.append(f"control {m} {h} cutoff {int(c)}")
    for name, (n, k) in res.items():
        print(f"{name:12s} identical when recomputed from the past only: {k} of {n}")
    print(f"control empty in our conversion at {control_empty} of {control_empty + res['control'][0]} sampled cutoffs (not compared)")
    (OUT / "input_check.json").write_text(json.dumps({"checked": res, "control_empty_not_compared": control_empty,
                                                      "mismatches": bad}, indent=1))
    if bad:
        print("INPUT CHECK FAILED:", bad[:20])
    assert not bad, "Input check failed"
    print("INPUT CHECK PASSED")
