"""
[TASK 1 v2 REVIEW, 11 Dec, Mila] Elena's open point 1: choose the threshold of v2 FAIRLY.

v2 = final model + block B (pass in flight) + penalty C per 10-s band (Elena, phase7_task1_bandC.py). Elena fixed the
threshold at 0.40 from the calibration of all 6 matches. Here it is chosen inside the training matches only:
  for each test match (6 rounds):
    - the penalty per band is chosen on the 5 training matches (exactly as Elena: inner leave-one-match-out, log-loss);
    - the inner predictions (each training match predicted by a model fitted on the other 4) are used to try the
      thresholds 0.30, 0.32, ..., 0.50 and keep the best one;
    - the test match is predicted once with that threshold (it never helped choose anything).
"Best" is tried in two ways: (a) macro F1 only; (b) the team rule = relative F1 gain + relative switch-MAE gain over
persistence (phase2_task1.balanced), because Codabench grades both.
Compared with the 10 Dec model (threshold 0.50) and Elena's v2 (threshold 0.40 fixed), match by match.
Run from final_team_tech/ after harness/build_t1_extra.py:  python harness/phase7_task1_threshold_fair.py
Results: outputs/phase7/task1_threshold_fair.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness")); sys.path.insert(0, str(ROOT / "submission"))
import phase2_task1 as p2  # noqa: E402
from phase7_task1_features import X0, block, scores  # noqa: E402
from phase7_task1_bandC import GRID, SEC_BANDS  # noqa: E402

Y, P0, MATCH, MATCHES, KEEP = p2.Y, p2.P0, p2.MATCH, p2.MATCHES, p2.KEEP_MAJ
THRESHOLDS = [round(0.30 + 0.02 * i, 2) for i in range(11)]          # 0.30 ... 0.50
CRITERIA = {"F1 only": lambda rows, lab: p2.f1(Y[rows], lab),
            "team rule (F1 + switch MAE)": lambda rows, lab: p2.balanced(Y[rows], lab, P0[rows])}


def fit_by_band(train, rows, best):
    """Predict `rows` with the 40 regressions fitted on `train`, each band using its own penalty."""
    Q = np.zeros((rows.sum(), 40))
    for C in set(best):
        pr = p2.direct_pred(p2.direct_fit(train, C), rows)
        for k, secs in enumerate(SEC_BANDS):
            if best[k] == C:
                Q[:, list(secs)] = pr[:, list(secs)]
    return Q


def v2_fair():
    p2.X = np.column_stack([X0, block("B")])
    Q = np.zeros((len(Y), 40))
    inner_q, picks_C = {}, {}
    for test in MATCHES:
        pool = [m for m in MATCHES if m != test]
        loss = {C: np.zeros(4) for C in GRID}
        pred = {}
        for C in GRID:                                   # Elena's inner choice of C per band, keeping the predictions
            for v in pool:
                tr, va = (MATCH != test) & (MATCH != v), MATCH == v
                pred[C, v] = p2.direct_pred(p2.direct_fit(tr, C), va)
                for k, secs in enumerate(SEC_BANDS):
                    loss[C][k] += p2.logloss(KEEP[va][:, list(secs)], pred[C, v][:, list(secs)]) / len(pool)
        best = [min(GRID, key=lambda C: loss[C][k]) for k in range(4)]
        picks_C[test] = best
        inner = np.zeros((len(Y), 40))                   # each training match predicted without itself, chosen C per band
        for v in pool:
            for k, secs in enumerate(SEC_BANDS):
                inner[np.ix_(MATCH == v, list(secs))] = pred[best[k], v][:, list(secs)]
        inner_q[test] = inner
        Q[MATCH == test] = fit_by_band(MATCH != test, MATCH == test, best)
    return Q, inner_q, picks_C


if __name__ == "__main__":
    # 10 Dec model, exactly as in phase7_task1_features.py ("final model (now)", threshold 0.50)
    p2.X = X0
    direct = p2.nested(p2.direct_fit, p2.direct_pred, lambda va, p: p2.logloss(KEEP[va], p), [0.01, 0.1, 1.0])
    Q0 = np.zeros((len(Y), 40))
    for t, (te, pr, g, inner) in direct.items():
        Q0[te] = pr
    pers = np.repeat(P0[:, None], 1000, axis=1).astype(np.int64)
    res = {"persistence": scores(pers), "10 Dec model (threshold 0.50)": scores(p2.rule_threshold(Q0, P0, (0.5, 0.0)))}

    Q, inner_q, picks_C = v2_fair()
    res["v2, threshold 0.40 fixed (Elena)"] = scores(p2.rule_threshold(Q, P0, (0.40, 0.0)))
    res["v2, threshold 0.50"] = scores(p2.rule_threshold(Q, P0, (0.50, 0.0)))
    for crit, f in CRITERIA.items():
        lab = np.zeros((len(Y), 1000), dtype=np.int64); picks = {}
        for test in MATCHES:
            rows = MATCH != test
            sc = {t: f(rows, p2.rule_threshold(inner_q[test][rows], P0[rows], (t, 0.0))) for t in THRESHOLDS}
            picks[test] = max(sc, key=sc.get)
            lab[MATCH == test] = p2.rule_threshold(Q[MATCH == test], P0[MATCH == test], (picks[test], 0.0))
        key = f"v2, threshold chosen fairly by {crit}"
        res[key] = scores(lab); res[key]["threshold_per_test_match"] = picks
    res["v2 C per band (0-10, 10-20, 20-30, 30-40)"] = picks_C

    ref, pr = res["10 Dec model (threshold 0.50)"], res["persistence"]
    fb, mb = pr["f1"], float(p2.n_switches(Y).mean())
    for name, r in res.items():
        if "f1" not in r:
            continue
        r["team_rule"] = (r["f1"] - fb) / fb + (mb - r["switch_mae"]) / mb
        better = sum(r["by_match"][m] > ref["by_match"][m] for m in MATCHES)
        beats_p = sum(r["by_match"][m] > pr["by_match"][m] for m in MATCHES)
        print(f"{name:52s} F1 {r['f1']:.3f} | bands " + " ".join(f"{v:.3f}" for v in r["bands"])
              + f" | MAE {r['switch_mae']:.2f} | team rule {r['team_rule']:+.3f} | F1 better than 10 Dec in {better}/6,"
              f" than persistence in {beats_p}/6" + (f" | thresholds {r['threshold_per_test_match']}" if "threshold_per_test_match" in r else ""),
              flush=True)
    print("v2 C per band:", picks_C)
    print("F1 by match:", {n: {m: round(r["by_match"][m], 3) for m in MATCHES} for n, r in res.items() if "f1" in r})
    out = ROOT / "outputs" / "phase7"; out.mkdir(parents=True, exist_ok=True)
    (out / "task1_threshold_fair.json").write_text(json.dumps(res, indent=1))
