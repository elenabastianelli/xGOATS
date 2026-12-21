"""
Project plan, phase 6 + code review (10 Dec; Task 1 = two-step model since 12 Dec): acceptance tests of the FINAL submission
(submission/ + final_weights.npz for Task 2 + task1_two_step.npz for Task 1).

1. Training = Codabench: for J03WMX and J03WQQ the kit's own ingestion program (what the server runs) predicts every
   window with our submission files; the predictions must equal those computed in the harness from the window table
   with the same weights (Task 1 labels exactly, through two_step.py: probabilities, count, decoding; Task 2 within 1e-9).
2. Nothing uses the future: at tricky cutoffs (restarts, start of a half, just after a possession change, an event
   becoming available exactly at the cutoff), every final variable (TT2 variables, pass in flight, carrier's role,
   10-minute tempo; v4: 5-minute tempo, momentum) and every output must be identical when (a) all
   data after the cutoff are scrambled and (b) the match is cut at the cutoff before prefix().
3. Formats: Task 1 int (1000,) in {1, 2}; Task 2 finite (1000, 2) in [0, 1], rows sum to 1; Task 3 int (2,) in {0, 1, 2}.
4. Repeatable: the same window twice -> identical outputs.  5. No memory between calls: A, B, A -> same A.
Run from the repository root (environment xgoats-codabench):  python experiments/v4_check_submission.py   (exits with an error if a test fails)
Another Task 1 weights file (13 Dec, e.g. a "_plus" variant):
    python experiments/v4_check_submission.py --task1 outputs/two_step/pca_role_load_plus.npz
(the submission folder is copied to outputs/check_final/submission with that file as task1_two_step.npz).
"""
import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paths import CODABENCH_DIR, KIT_DIR as KIT  # noqa: E402  (folders outside git: see paths.py)
SUB = ROOT / "submission"
sys.path.insert(0, str(SUB)); sys.path.insert(0, str(KIT / "ingestion_program")); sys.path.insert(0, str(ROOT / "pipeline"))
import tt2_features as tf  # noqa: E402
import t1_extra_features as tx  # noqa: E402
import t1_football_features as tff  # noqa: E402
import two_step as ts  # noqa: E402
from history import prefix  # noqa: E402
import evaluation_harness as hs  # noqa: E402
import train_two_step as tt  # noqa: E402  (window table + pass in flight + role + tempo)
_s = importlib.util.spec_from_file_location("kit_ingestion", KIT / "ingestion_program" / "ingestion.py")
ingestion = importlib.util.module_from_spec(_s); _s.loader.exec_module(ingestion)
from forecast_model import ForecastModel  # noqa: E402
from control_model import ControlModel  # noqa: E402
from event_model import EventModel  # noqa: E402

FAIL = []
OUT = ROOT / "outputs" / "check_final"
_ap = argparse.ArgumentParser(description="Acceptance checks of the final submission.")
_ap.add_argument("--task1", help="Task 1 weights to check instead of submission/task1_two_step.npz")
ARGS = _ap.parse_args()
if OUT.exists():
    shutil.rmtree(OUT)
if ARGS.task1:
    shutil.copytree(SUB, OUT / "submission", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ARGS.task1, OUT / "submission" / "task1_two_step.npz")
    SUB = OUT / "submission"
W = dict(np.load(SUB / "final_weights.npz"))
W1 = dict(np.load(SUB / "task1_two_step.npz"))
print(f"Task 1 weights: {ARGS.task1 or 'submission/task1_two_step.npz'} "
      f"(variant {W1.get('variant', '?')}, plus block: {bool(int(W1.get('use_plus', 0)))}, "
      f"momentum block: {bool(int(W1.get('use_momentum', 0)))}); Task 2 variables: {len(W['task2_features'])}")


def harness_predictions(D, rows):
    # the same models applied with plain NumPy to the window table (the training path)
    values = {n: hs.col(D, n)[rows] for n in D["names"]}
    p0 = D["p0"][rows].astype(int)
    q = ts.probabilities(ts.design({b: tt.RAW[b][rows] for b in tt.RAW}, W1), W1)
    n = np.array([ts.n_changes(t, W1) for t in tt.TEMPO[rows]])
    lab = ts.frame_labels(np.array([ts.decode_hybrid(a, b) for a, b in zip(q, n)]), p0)   # 14 Dec: hybrid
    s = np.where(p0 == 1, 1.0, -1.0)
    now = values["control_home_now"]
    start = D["control_at_cutoff"][rows]; start = np.where(np.isfinite(start), start, now)   # exact control (13 Dec)
    cols = {"control_now": start - 0.5, "home_on_ball": s}
    for f, mu in zip(W["task2_centre_names"], W["task2_centre_values"]):
        cols[f"home_on_ball_x_{f}"] = s * (values[f] - mu)
    for f in hs.DYNAMICS:
        cols[f] = values[f]
    cols["effort_home"], cols["effort_away"] = values["effort_home"], values["effort_away"]   # load (10 Dec, load kept)
    if "tempo_5min" in values:
        cols["tempo_5min"] = values["tempo_5min"]                                            # v4
    x2 = np.column_stack([cols[n] for n in W["task2_features"]])
    x2 = np.where(np.isfinite(x2), x2, W["task2_median"])
    blocks = start[:, None] + ((x2 - W["task2_mean"]) / W["task2_scale"]) @ W["task2_coef"].T + W["task2_intercept"]
    home = np.clip(np.array([tf.interpolate_blocks(b, st) for b, st in zip(blocks, start)]), 0, 1)
    return lab, home


# ---------------------------------------------------------------- 1. training = Codabench
D = tt.D                                                # hs.load() + pass in flight, role, tempo columns
for match in ("J03WMX", "J03WQQ"):
    inp = OUT / match / "input"; inp.mkdir(parents=True)
    man = json.loads((CODABENCH_DIR / match / "manifest.json").read_text())
    man["windows"].setdefault("task3", [])          # converted matches have no Task 3 windows; the kit expects the key
    (inp / "manifest.json").write_text(json.dumps(man))
    for h in man["halves"]:
        (inp / f"{h}.npz").symlink_to(CODABENCH_DIR / match / f"{h}.npz")
    ingestion.run(inp, SUB, OUT / match / "predictions")
    rows = D["match"] == match
    lab_h, home_h = harness_predictions(D, rows)
    lab_k = np.concatenate([np.load(OUT / match / "predictions" / f"task1_{h}.npz")["prediction"] for h in man["halves"]])
    home_k = np.concatenate([np.load(OUT / match / "predictions" / f"task2_{h}.npz")["prediction"][:, :, 0] for h in man["halves"]])
    flips, dmax = int((lab_h != lab_k).sum()), float(np.abs(home_h - home_k).max())
    print(f"1. {match}: Task 1 labels different {flips} of {lab_h.size}; Task 2 max |diff| {dmax:.2e}")
    if flips or dmax > 1e-9:
        FAIL.append(f"training vs Codabench differ in {match}")

# ---------------------------------------------------------------- 2-5. future, formats, repeatability, memory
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
            for k in ("event_time", "event_available_time", "event_type", "event_attributes", "event_id"):
                keep_ev = (data["event_time"] <= t[c]) & (data["event_available_time"] <= t[c])
                cut_first[k] = data[k][keep_ev]
            outs = []
            for variant in (base, prefix(scrambled, c), prefix(cut_first, c)):
                f = tf.cutoff_features(variant)
                p0 = int(f["p0"])
                feats = {**f, **tf.lagged_features(f, variant), **tx.extra_features(variant, p0, f["time_since_switch"]),
                         **ts.carrier_role(variant, p0), "tempo_10min": ts.tempo(variant),
                         **tff.pass_shares(variant, p0), "tempo_5min": ts.tempo(variant, ts.TEMPO5_FRAMES),
                         **ts.momentum(variant, p0)}
                outs.append((feats, fm.predict(variant), cm.predict(variant), em.predict(variant)))
            ref = outs[0]
            for o in outs[1:]:
                same_feats = all((np.isnan(ref[0][k]) and np.isnan(o[0][k])) if isinstance(ref[0][k], float) and np.isnan(ref[0][k])
                                 else ref[0][k] == o[0][k] for k in ref[0])
                if not (same_feats and np.array_equal(ref[1], o[1]) and np.array_equal(ref[2], o[2]) and np.array_equal(ref[3], o[3])):
                    FAIL.append(f"future/cut changes the result at {match} {half} cutoff {c}")
            p1, p2, p3 = ref[1], ref[2], ref[3]
            if not (p1.shape == (1000,) and p1.dtype.kind in "iu" and np.isin(p1, [1, 2]).all()):
                FAIL.append(f"task 1 format at {match} {half} {c}")
            if not (p2.shape == (1000, 2) and np.isfinite(p2).all() and (p2 >= 0).all() and (p2 <= 1).all()
                    and np.allclose(p2.sum(axis=1), 1, atol=1e-6)):
                FAIL.append(f"task 2 format at {match} {half} {c}")
            if not (p3.shape == (2,) and p3.dtype.kind in "iu" and np.isin(p3, [0, 1, 2]).all()):
                FAIL.append(f"task 3 format at {match} {half} {c}")
            if not (np.array_equal(fm.predict(base), p1) and np.array_equal(cm.predict(base), p2)):
                FAIL.append(f"not repeatable at {match} {half} {c}")
            n_checked += 1
        # memory: A, B, A
        a, b = prefix(data, cuts[0]), prefix(data, cuts[-1])
        first = (fm.predict(a), cm.predict(a)); fm.predict(b); cm.predict(b); again = (fm.predict(a), cm.predict(a))
        if not (np.array_equal(first[0], again[0]) and np.array_equal(first[1], again[1])):
            FAIL.append(f"memory between calls in {match} {half}")
print(f"2-5. {n_checked} cutoffs checked (future scrambled, match cut, formats, repeatable, no memory)")

if FAIL:
    print("FINAL CHECK FAILED:"); [print("  -", x) for x in FAIL]; raise SystemExit(1)
print("FINAL CHECK PASSED")
