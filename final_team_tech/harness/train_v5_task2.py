"""19 Dec: this script rebuilds the FIRST Day 3 Task 2 model. submission/ now holds Flavio's final Day 3 Task 2
(movement model, task2c, motion2_coef.npz), which has no training script yet, so this script only writes with --out.

Copy of flavio_submission/T1_G4__T2combo_day3/train_t2.py (Flavio, 18 Dec). Only change: it writes into submission/
(or into the folder given with --out) instead of its own folder, and finds final_team_tech/ by itself.

Rebuild the Task 2 weights (the task2_* and task2b_* entries of final_weights.npz) of the final package v5 (submission/) from
the 6 released matches. The other entries of final_weights.npz (Task 3, shared settings) are kept as they are.

Run from final_team_tech/ (the team's v4 harness, Python 3.11 + numpy), after the usual feature builds:
    python harness/train_v5_task2.py --out DIR

Task 2 model (18 Dec):
- The team's Ridge design (23 clues: effort, control now, home on ball, signed clues, control trend, projected change
  2 s and 5 s, tempo_5min) plus 12 new clues from t2_extra.py: projected control 1, 2, 3, 4 s ahead (players keep
  their speed over the last 0.4 s), control now against the mean of the last 1, 5, 15, 30 s and of the match so far,
  and the change of control over the last 1, 2, 5 s.
- Two Ridge models (alpha = 100), both trained with the weight tempo^4 (tempo = mean of the possession changes per
  minute over the last 5 and 10 minutes):
    task2  : without the two effort clues  -> used for the first 10 s
    task2b : with the effort clues         -> used for 10-40 s
- control_model.py then shrinks the predicted change (x0.9 at the cutoff, 0.6 at 10 s, 0.75 at 20 s, 0.8 at 30-40 s)
  and pulls the forecast towards 50/50 from 10 s on (up to 30 % at 40 s).
The effort and the new clues are computed with the submission's own functions (tt2_features.cutoff_features,
t2_extra.extra_clues) on each training window, so training and prediction use exactly the same numbers."""
import json
import argparse
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]                  # final_team_tech/
SUB = ROOT / "submission"
_a = argparse.ArgumentParser()
_a.add_argument("--out", help="folder for final_weights.npz (default: submission/)")
_out = _a.parse_args().out
OUT = Path(_out).resolve() if _out else SUB
if OUT == SUB.resolve():   # 19 Dec: submission/ now holds Flavio's final Task 2 (task2c + motion2_coef.npz), not this model
    sys.exit("train_v5_task2.py rebuilds the first Day 3 Task 2 model and would overwrite the final one in submission/. "
             "Give --out DIR to write it elsewhere.")
OUT.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(SUB), str(ROOT / "harness")]
import train_final as tf  # noqa: E402
import npmodels as nm  # noqa: E402
import harness as hs  # noqa: E402
import train_two_step as tt  # noqa: E402
from paths import CODABENCH_DIR  # noqa: E402
import importlib.util  # noqa: E402

_s = importlib.util.spec_from_file_location("f_tt2", SUB / "tt2_features.py"); tt2 = importlib.util.module_from_spec(_s); _s.loader.exec_module(tt2)
_s = importlib.util.spec_from_file_location("f_t2x", SUB / "t2_extra.py"); t2x = importlib.util.module_from_spec(_s); _s.loader.exec_module(t2x)

ALPHA = 100.0

D = tf.load()
ids = [str(i) for i in D["ids"]]
assert ids == [str(i) for i in tt.D["ids"]]
idx = {i: k for k, i in enumerate(ids)}

# effort (as the submission computes it) and the 12 new clues, window by window
effort = np.full((len(ids), 2), np.nan)
E = np.full((len(ids), len(t2x.EXTRA_NAMES)), np.nan)
for m in hs.MATCHES:
    man = json.loads((CODABENCH_DIR / m / "manifest.json").read_text())
    for h in man["halves"]:
        with np.load(CODABENCH_DIR / m / f"{h}.npz") as z:
            Z = {k: z[k] for k in z.files}
        for w in man["windows"]["task1"]:
            if w["half"] != h or w["id"] not in idx:
                continue
            e = w["cutoff_index"] + 1
            tr = {k: (v[:e] if v.ndim > 0 else v) for k, v in Z.items()}
            f = tt2.cutoff_features(tr)
            effort[idx[w["id"]]] = [f["effort_home"], f["effort_away"]]
            o = t2x.extra_clues(tr)
            E[idx[w["id"]]] = [o[n] for n in t2x.EXTRA_NAMES]
names_all = list(D["names"])
D["features"] = D["features"].copy()
for j, n in enumerate(("effort_home", "effort_away")):
    D["features"][:, names_all.index(n)] = effort[:, j]

ALL = np.ones(len(ids), bool)
C_NOW = tf.t2_base(D)
T2 = D["task2_target"].reshape(-1, 40, 25).mean(axis=2) - C_NOW[:, None]
X2, means = tf.t2_design(D, ALL)
base_names = (list(tf.T2_LOAD) + ["control_now", "home_on_ball"] + [f"home_on_ball_x_{f}" for f in hs.SIGNED]
              + list(hs.DYNAMICS) + ["tempo_5min"])
assert X2.shape[1] == len(base_names)

t5 = D["features"][:, names_all.index("tempo_5min")].astype(float)
t5 = np.where(np.isfinite(t5) & (t5 > 0), t5, np.nanmedian(t5))
t10 = np.nan_to_num(tt.TEMPO, nan=np.nanmedian(tt.TEMPO))
s = (0.5 * (t5 + t10)) ** 4


def fit_ridge_w(X, Y, alpha, s):
    """npmodels.fit_ridge with a weight per row (standardized Z, intercept = weighted mean of Y)."""
    p = nm.fit_prepare(X); Z = nm.prepare(p, X); Y = np.asarray(Y, float)
    s = s / s.mean(); ym = (s[:, None] * Y).sum(0) / s.sum()
    B = np.linalg.solve(Z.T @ (Z * s[:, None]) + alpha * np.eye(Z.shape[1]), Z.T @ ((Y - ym) * s[:, None]))
    return {**p, "coef": B, "intercept": ym}


_base = OUT / "final_weights.npz" if (OUT / "final_weights.npz").exists() else SUB / "final_weights.npz"
w = dict(np.load(_base, allow_pickle=False))   # other entries (Task 3, shared settings) kept
for key, drop_effort in (("task2", True), ("task2b", False)):
    X, nm_ = X2, list(base_names)
    if drop_effort:
        keep = [i for i, n in enumerate(base_names) if n not in tf.T2_LOAD]
        X, nm_ = X2[:, keep], [base_names[i] for i in keep]
    X = np.column_stack([X, E]); nm_ = nm_ + list(t2x.EXTRA_NAMES)
    m = fit_ridge_w(X, T2, ALPHA, s)
    w[f"{key}_median"], w[f"{key}_mean"], w[f"{key}_scale"] = m["median"], m["mean"], m["scale"]
    w[f"{key}_coef"], w[f"{key}_intercept"] = m["coef"].T, m["intercept"]
    w[f"{key}_alpha"], w[f"{key}_features"] = np.array(ALPHA), np.array(nm_)
w["task2_centre_values"] = np.array([means[f] for f in hs.SIGNED])
np.savez(OUT / "final_weights.npz", **w)
print("saved", OUT / "final_weights.npz")
