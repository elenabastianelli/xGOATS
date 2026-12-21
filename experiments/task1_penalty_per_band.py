"""
[TASK 1 FEATURES, 11 Dec] Same as task1_new_features.py, but the penalty C of the 40 per-second logistic
regressions is chosen separately for each 10-s band (0-10, 10-20, 20-30, 30-40 s), on log-loss inside the 5 training
matches (never the test match). Reason: with many variables the late seconds overfit; a stronger penalty there
lets the data decide how much the variables can say about 20-40 s.
Run from the repository root after pipeline/build_task1_extra_features.py:  python experiments/task1_penalty_per_band.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline")); sys.path.insert(0, str(ROOT / "submission"))
import task1_initial_ideas as p2  # noqa: E402
import evaluation_harness as hs  # noqa: E402
import t1_extra_features as tx  # noqa: E402
from task1_new_features import X0, block, scores, BANDS  # noqa: E402  (builds nothing heavy at import)

Y, P0, MATCH, MATCHES, KEEP = p2.Y, p2.P0, p2.MATCH, p2.MATCHES, p2.KEEP_MAJ
GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
SEC_BANDS = [range(0, 10), range(10, 20), range(20, 30), range(30, 40)]


def band_nested(X):
    p2.X = X
    Q = np.zeros((len(Y), 40)); picks = {}
    for test in MATCHES:
        te, pool = MATCH == test, [m for m in MATCHES if m != test]
        loss = {C: np.zeros(4) for C in GRID}
        for C in GRID:
            for v in pool:
                tr, va = (MATCH != test) & (MATCH != v), MATCH == v
                pr = p2.direct_pred(p2.direct_fit(tr, C), va)
                for k, secs in enumerate(SEC_BANDS):
                    loss[C][k] += p2.logloss(KEEP[va][:, list(secs)], pr[:, list(secs)]) / len(pool)
        best = [min(GRID, key=lambda C: loss[C][k]) for k in range(4)]
        picks[test] = best
        for C in set(best):
            pr = p2.direct_pred(p2.direct_fit(MATCH != test, C), te)
            for k, secs in enumerate(SEC_BANDS):
                if best[k] == C:
                    Q[np.ix_(te, list(secs))] = pr[:, list(secs)]
    return Q, picks


if __name__ == "__main__":
    ref = json.loads((ROOT / "outputs" / "phase7" / "task1_features.json").read_text())["final model (now)"]
    VARIANTS = {"final model, C per band": None, "+ B, C per band": ("B",), "+ A + B, C per band": ("A", "B"),
                "+ all (A-F), C per band": ("A", "B", "C", "D", "E", "E2", "F")}
    res = {}
    for name, bs in VARIANTS.items():
        X = X0 if bs is None else np.column_stack([X0, block(*bs)])
        Q, picks = band_nested(X)
        for th in (0.5, 0.40):
            r = scores(p2.rule_threshold(Q, P0, (th, 0.0))); r["C_per_band"] = picks
            key = f"{name}, threshold {th:.2f}"; res[key] = r
            d = {m: r["by_match"][m] - ref["by_match"][m] for m in MATCHES}
            print(f"{key:44s} F1 {r['f1']:.4f} ({r['f1'] - ref['f1']:+.4f}) | bands " + " ".join(f"{v:.3f}" for v in r["bands"])
                  + f" | MAE {r['switch_mae']:.2f} | vs final model: better in {sum(v > 0 for v in d.values())}/6, worst {min(d.values()):+.3f}", flush=True)
        print("   C per band (0-10, 10-20, 20-30, 30-40):", picks, flush=True)
    (ROOT / "outputs" / "phase7" / "task1_bandC.json").write_text(json.dumps(res, indent=1))
