"""
Acceptance checks of the final package (submission/): checks 2-5 of experiments/v4_check_submission.py, run on the
three models of submission/ (v4_check_submission.py itself still checks the v4 model).

2. Nothing uses the future: at tricky cutoffs (restarts, just after a possession change, an event becoming available
   exactly at the cutoff, start of a half), the Task 1, 2 and 3 outputs must be identical when (a) all data after the
   cutoff are scrambled and (b) the match is cut at the cutoff before prefix().
3. Formats: Task 1 int (1000,) in {1, 2}; Task 2 finite (1000, 2) in [0, 1], rows sum to 1; Task 3 int (2,) in {0, 1, 2}.
4. Repeatable: the same window twice -> identical outputs.  5. No memory between calls: A, B, A -> same A.

Run from the repository root (Python 3.11 + numpy):  python pipeline/check_submission.py   (exits with an error if a check fails)
Another folder:  python pipeline/check_submission.py --submission path/to/folder
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paths import CODABENCH_DIR, KIT_DIR as KIT  # noqa: E402  (folders outside git: see paths.py)

ap = argparse.ArgumentParser(description="Checks 2-5 of the final package.")
ap.add_argument("--submission", default=str(ROOT / "submission"))
SUB = Path(ap.parse_args().submission).resolve()
sys.path.insert(0, str(SUB)); sys.path.insert(0, str(KIT / "ingestion_program"))
from history import prefix  # noqa: E402
from forecast_model import ForecastModel  # noqa: E402
from control_model import ControlModel  # noqa: E402
from event_model import EventModel  # noqa: E402

FAIL = []
fm, cm, em = ForecastModel(str(SUB)), ControlModel(str(SUB)), EventModel(str(SUB))
rng = np.random.default_rng(0)
n_checked = 0
for match in ("J03WQQ", "J03WOH"):
    for half in ("firstHalf", "secondHalf"):
        with np.load(CODABENCH_DIR / match / f"{half}.npz") as z:
            data = {k: z[k] for k in z.files}
        act, poss, t = data["active"], data["possession"], data["time"]
        restarts = np.flatnonzero(np.diff(act.astype(int)) == 1) + 1
        switches = np.flatnonzero(np.diff(poss) != 0) + 1
        ev_frames = np.searchsorted(t, data["event_available_time"])
        cuts = sorted(set([300, 1000] + list(restarts[:3] + 2) + list(switches[5:8] + 1) + list(ev_frames[10:13])))
        cuts = [c for c in cuts if 300 <= c < len(t) - 1]
        for c in cuts:
            base = prefix(data, c)
            scrambled = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in data.items()}
            for k in ("home", "away", "ball", "control", "home_speed", "away_speed", "home_acceleration",
                      "away_acceleration", "home_effort40", "away_effort40"):       # everything after the cutoff -> noise
                scrambled[k][c + 1:] = rng.normal(0, 30, scrambled[k][c + 1:].shape)
            scrambled["possession"][c + 1:] = rng.integers(0, 3, len(t) - c - 1)
            scrambled["active"][c + 1:] = rng.integers(0, 2, len(t) - c - 1).astype(bool)
            cut_first = {k: (v[:c + 1] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(t) else v) for k, v in data.items()}
            keep_ev = (data["event_time"] <= t[c]) & (data["event_available_time"] <= t[c])
            for k in ("event_time", "event_available_time", "event_type", "event_attributes", "event_id"):
                cut_first[k] = data[k][keep_ev]
            outs = [(fm.predict(v), cm.predict(v), em.predict(v)) for v in (base, prefix(scrambled, c), prefix(cut_first, c))]
            ref = outs[0]
            for o in outs[1:]:
                if not all(np.array_equal(a, b) for a, b in zip(ref, o)):
                    FAIL.append(f"future/cut changes the result at {match} {half} cutoff {c}")
            p1, p2, p3 = ref
            if not (p1.shape == (1000,) and p1.dtype.kind in "iu" and np.isin(p1, [1, 2]).all()):
                FAIL.append(f"task 1 format at {match} {half} {c}")
            if not (p2.shape == (1000, 2) and np.isfinite(p2).all() and (p2 >= 0).all() and (p2 <= 1).all()
                    and np.allclose(p2.sum(axis=1), 1, atol=1e-6)):
                FAIL.append(f"task 2 format at {match} {half} {c}")
            if not (p3.shape == (2,) and p3.dtype.kind in "iu" and np.isin(p3, [0, 1, 2]).all()):
                FAIL.append(f"task 3 format at {match} {half} {c}")
            if not (np.array_equal(fm.predict(base), p1) and np.array_equal(cm.predict(base), p2)
                    and np.array_equal(em.predict(base), p3)):
                FAIL.append(f"not repeatable at {match} {half} {c}")
            n_checked += 1
        # memory: A, B, A
        a, b = prefix(data, cuts[0]), prefix(data, cuts[-1])
        first = (fm.predict(a), cm.predict(a)); fm.predict(b); cm.predict(b); again = (fm.predict(a), cm.predict(a))
        if not (np.array_equal(first[0], again[0]) and np.array_equal(first[1], again[1])):
            FAIL.append(f"memory between calls in {match} {half}")
print(f"2-5. {n_checked} cutoffs checked (future scrambled, match cut, formats, repeatable, no memory)")

if FAIL:
    print("CHECK FAILED:"); [print("  -", x) for x in FAIL]; raise SystemExit(1)
print("CHECK PASSED")
