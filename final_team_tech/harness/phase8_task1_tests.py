"""
[TASK 1 TESTS, 12 Dec, branch elena-final-tests-2026-12-12] Elena's questions of 12 Dec, on the official windows
(6 matches, each left out once, every setting chosen inside the 5 training matches, kit scoring).

Base model M1 = 10 Dec model + pass in flight (block B): direct logistic regression, one per second, threshold 0.50,
one penalty C from 0.01 / 0.1 / 1 chosen on log-loss inside the training matches.

  E1  M1 (check: 0.688 / 2.49)
  E2  game state x penalty: M1 with / without the game-state group, one C / C per 10-s band
  E3  M1 + projection (control trend over 5 s, control with players moved 2 s and 5 s ahead; Task 2 variables, here
      from the view of the team on the ball)
  E4  M1 + free passing lanes (block D of t1_extra_features.py)
  E5  M1 with a fractional target (share of each second kept, instead of yes / no)              (Mila's idea 1)
  E6  M1 with two thresholds, 0-20 s and 20-40 s, chosen inside the training matches: lowest switch MAE with
      F1 >= F1 at 0.50 - 0.002                                                                  (Mila's idea 2)
  E7  E5 + E6
Also: why persistence scores 0.685, and how many switches each model predicts per window (real: 2.84).
Run from final_team_tech/:  python harness/phase8_task1_tests.py        Results: outputs/phase8/task1_tests.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness")); sys.path.insert(0, str(ROOT / "submission"))
import harness as hs  # noqa: E402
import npmodels as nm  # noqa: E402
import phase2_task1 as p2  # noqa: E402
from phase7_task1_features import block  # noqa: E402

D, Y, P0, MATCH, MATCHES = p2.D, p2.Y, p2.P0, p2.MATCH, p2.MATCHES
KEEP, K = p2.KEEP_MAJ, hs.kept_share(D)
S = np.where(P0 == 1, 1.0, -1.0)
ONE_C, BAND_C = [0.01, 0.1, 1.0], [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
SEC_BANDS = [range(0, 10), range(10, 20), range(20, 30), range(30, 40)]
OUT = ROOT / "outputs" / "phase8"

GROUPS = {"load": ["effort_P", "effort_D"], "game state": hs.STATE,
          "zone & control": ["ball_x", "ball_y_abs", "control_P"],
          "proximity & pressing": ["proximity_ratio", "pressure_carrier"], "support area": ["support_area"],
          "ball movement": hs.BALL, "recent change (3 s)": ["pressure_change_3s", "ball_progress_3s", "control_change_3s"],
          "pass in flight": "B"}
EXTRA = {"projection": np.column_stack([S * hs.col(D, f) for f in hs.DYNAMICS]),
         "free passing lanes": block("D")}


def design(groups, extra=()):
    cols = []
    for g in groups:
        cols += [block("B")] if GROUPS[g] == "B" else [hs.col(D, f)[:, None] for f in GROUPS[g]]
    cols += [EXTRA[e] for e in extra]
    return np.column_stack(cols)


def fit_pred(X, tr, te, Cs, y):
    p = nm.fit_prepare(X[tr]); Z = nm.prepare(p, X[tr]); Zt = nm.prepare(p, X[te])
    return np.column_stack([nm.predict_logistic(nm.fit_logistic(Z, y[tr, b], Cs[b]), Zt) for b in range(40)])


def logloss(y, q):
    q = np.clip(q, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def run(X, y=KEEP, band=False):
    """Outer predictions Q and, for each left-out match, the inner predictions of its 5 training matches."""
    grid = BAND_C if band else ONE_C
    Q, inner, picks = np.zeros((len(Y), 40)), {}, {}
    for test in MATCHES:
        pool = [m for m in MATCHES if m != test]
        pred, loss = {}, {C: np.zeros(4) for C in grid}
        for C in grid:
            for v in pool:
                tr, va = (MATCH != test) & (MATCH != v), MATCH == v
                pred[C, v] = fit_pred(X, tr, va, [C] * 40, y)
                for k, secs in enumerate(SEC_BANDS):
                    loss[C][k] += logloss(y[va][:, list(secs)], pred[C, v][:, list(secs)]) / len(pool)
        if band:
            best = [min(grid, key=lambda C: loss[C][k]) for k in range(4)]
        else:
            best = [min(grid, key=lambda C: loss[C].sum())] * 4
        Cs = [best[k] for k in range(4) for _ in SEC_BANDS[k]]
        picks[test] = best
        inner[test] = np.zeros((len(Y), 40))
        for v in pool:
            for k, secs in enumerate(SEC_BANDS):
                inner[test][np.ix_(MATCH == v, list(secs))] = pred[best[k], v][:, list(secs)]
        te = MATCH == test
        Q[te] = fit_pred(X, MATCH != test, te, Cs, y)
    return Q, inner, picks


def label(Q, t, p0):
    t = np.broadcast_to(np.asarray(t, float), (40,))
    return p2.labels_keep(Q >= t[None, :], p0)


def thr(t_early, t_late):
    return [t_early] * 20 + [t_late] * 20


def scores(lab, rows=None):
    rows = np.ones(len(Y), bool) if rows is None else rows
    y, p = Y[rows], lab[rows]
    return {"f1": p2.f1(y, p), "switch_mae": p2.smae(y, p),
            "bands": [p2.f1(y[:, 250 * k:250 * (k + 1)], p[:, 250 * k:250 * (k + 1)]) for k in range(4)],
            "switches_predicted": float(p2.n_switches(p).mean())}


def report(lab, extra=None):
    r = scores(lab)
    r["by_match"] = {m: scores(lab, MATCH == m) for m in MATCHES}
    if extra:
        r.update(extra)
    return r


def horizon_threshold(Q, inner):
    """Two thresholds chosen inside the training matches: lowest switch MAE with F1 >= F1(0.50) - 0.002."""
    lab, picks = np.zeros_like(Y), {}
    for test in MATCHES:
        rows = MATCH != test
        q, p0 = inner[test][rows], P0[rows]
        f_ref = p2.f1(Y[rows], label(q, 0.5, p0))
        best, best_mae = (0.5, 0.5), p2.smae(Y[rows], label(q, 0.5, p0))
        for te_ in (0.50, 0.55, 0.60, 0.65):
            for tl in (0.45, 0.50):
                lb = label(q, thr(te_, tl), p0)
                if p2.f1(Y[rows], lb) >= f_ref - 0.002 and p2.smae(Y[rows], lb) < best_mae:
                    best, best_mae = (te_, tl), p2.smae(Y[rows], lb)
        picks[test] = best
        lab[MATCH == test] = label(Q[MATCH == test], thr(*best), P0[MATCH == test])
    return lab, picks


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    pers = np.repeat(P0[:, None], 1000, axis=1).astype(np.int64)
    res["persistence"] = report(pers, {"frames where the team on the ball at the cutoff still has it":
                                       float((Y == P0[:, None]).mean()),
                                       "switches_real": float(p2.n_switches(Y).mean()),
                                       "windows with no switch": float((p2.n_switches(Y) == 0).mean())})
    full = list(GROUPS)
    no_state = [g for g in full if g != "game state"]
    runs = {"E1 M1 (10 Dec + pass in flight)": (design(full), KEEP, False),
            "E2 M1 without game state, one C": (design(no_state), KEEP, False),
            "E2 M1, C per band": (design(full), KEEP, True),
            "E2 M1 without game state, C per band": (design(no_state), KEEP, True),
            "E3 M1 + projection": (design(full, ["projection"]), KEEP, False),
            "E4 M1 + free passing lanes": (design(full, ["free passing lanes"]), KEEP, False),
            "E5 M1, fractional target": (design(full), K, False)}
    cache = {}
    for name, (X, y, band) in runs.items():
        Q, inner, picks = run(X, y, band)
        cache[name] = (Q, inner)
        res[name] = report(label(Q, 0.5, P0), {"C chosen": picks})
        r = res[name]; print(f"{name:42s} F1 {r['f1']:.3f} | MAE {r['switch_mae']:.2f} | bands "
                             + " ".join(f"{b:.3f}" for b in r["bands"]) + f" | switches {r['switches_predicted']:.2f}",
                             flush=True)
    for name, src in [("E6 M1, threshold by horizon", "E1 M1 (10 Dec + pass in flight)"),
                      ("E7 fractional target + threshold by horizon", "E5 M1, fractional target")]:
        lab, picks = horizon_threshold(*cache[src])
        res[name] = report(lab, {"thresholds chosen (0-20 s, 20-40 s)": picks})
        r = res[name]; print(f"{name:42s} F1 {r['f1']:.3f} | MAE {r['switch_mae']:.2f} | bands "
                             + " ".join(f"{b:.3f}" for b in r["bands"]) + f" | switches {r['switches_predicted']:.2f}"
                             + f" | {picks}", flush=True)
    (OUT / "task1_tests.json").write_text(json.dumps(res, indent=1))
    print({k: v for k, v in res["persistence"].items() if k != "by_match"})
