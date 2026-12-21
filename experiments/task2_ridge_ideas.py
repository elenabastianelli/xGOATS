"""
Project plan, phase 3: Task 2 (pitch control), idea A: frame-level interpolation (roadmap priority "Should";
Task 2 idea A of the team plan).

The starting-model Ridge (TT2, 22 variables, home view) is unchanged. It forecasts 40 values: the home share
averaged over each second after the cutoff. Its output is changed from a staircase (each value repeated over its 25
frames) to a line: each value placed at the middle of its second (frame 13 of 25 = 0.52 s, 1.52 s, ...) and joined by
straight lines, starting from the current control at the cutoff (frame 0). After the last middle point the line stays
flat. Same harness (official windows, each match left out once, alpha chosen inside, kit scoring). NumPy only.
Run from the repository root (environment xgoats-codabench):  python experiments/task2_ridge_ideas.py      Results: outputs/phase3/
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import numpy_models as nm  # noqa: E402
import evaluation_harness as hs  # noqa: E402

OUT = ROOT / "outputs" / "phase3"
D = hs.load()
MATCH = hs.MATCH = D["match"]
MATCHES = hs.MATCHES
C_NOW = hs.col(D, "control_home_now")
HOME = D["task2_target"]
home_ctrl = HOME.reshape(-1, 40, 25).mean(axis=2)
T2 = home_ctrl - C_NOW[:, None]
FRAMES = np.arange(1, 1001)                     # forecast frames 1..1000 after the cutoff
CENTRES = np.arange(40) * 25 + 13               # middle frame of each second


def staircase(blocks):
    return np.repeat(np.clip(blocks, 0, 1), 25, axis=1)


def interpolate(blocks, start):
    out = np.empty((len(blocks), 1000))
    for i in range(len(blocks)):
        out[i] = np.interp(FRAMES, np.r_[0, CENTRES], np.r_[start[i], blocks[i]])
    return np.clip(out, 0, 1)


def bands(pred, rows):
    err = 100 * np.abs(pred - HOME[rows])
    return [float(err[:, k * 250:(k + 1) * 250].mean()) for k in range(4)]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    blocks = np.zeros((len(C_NOW), 40))
    for test in MATCHES:
        te, tr = MATCH == test, MATCH != test
        best, best_loss = None, np.inf
        for a in hs.ALPHAS:                                  # same inner choice of alpha as the starting model
            ls = []
            for v in [m for m in MATCHES if m != test]:
                itr, iva = tr & (MATCH != v), MATCH == v
                Xi = hs.task2_design(D, itr)
                p = C_NOW[iva][:, None] + nm.predict_ridge(nm.fit_ridge(Xi[itr], T2[itr], a), Xi[iva])
                ls.append(float(np.mean(np.abs(staircase(p) - HOME[iva]))))
            if np.mean(ls) < best_loss:
                best, best_loss = a, np.mean(ls)
        X2 = hs.task2_design(D, tr)
        blocks[te] = C_NOW[te][:, None] + nm.predict_ridge(nm.fit_ridge(X2[tr], T2[tr], best), X2[te])
    start = D["control_at_cutoff"]                           # exact control at the cutoff (what predict() sees)
    start = np.where(np.isfinite(start), start, C_NOW)
    preds = {"Persistence (baseline)": np.repeat(start[:, None], 1000, axis=1),
             "Starting model (staircase)": staircase(blocks),
             "A. Interpolation": interpolate(blocks, start)}
    ALL = np.ones(len(C_NOW), bool)
    res = {k: {"pooled": bands(v, ALL), **{m: bands(v[MATCH == m], MATCH == m) for m in MATCHES}}
           for k, v in preds.items()}
    diff = {m: [a - b for a, b in zip(res["A. Interpolation"][m], res["Starting model (staircase)"][m])] for m in MATCHES}
    (OUT / "task2_interpolation.json").write_text(json.dumps({"scores": res, "diff_vs_start": diff}, indent=1))
    print(f"{'model':30s} {'0-10':>6s} {'10-20':>6s} {'20-30':>6s} {'30-40':>6s}  (control MAE, percentage points)")
    for k, r in res.items():
        print(f"{k:30s} " + " ".join(f"{x:6.2f}" for x in r["pooled"]))
    print("\nA minus staircase, by match (negative = better):")
    for m in MATCHES:
        print(f"  {m}: " + " ".join(f"{x:+.3f}" for x in diff[m]))
    print("better in (of 6) per band:", [int(sum(diff[m][k] < 0 for m in MATCHES)) for k in range(4)])
