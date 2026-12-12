"""
[TASK 1 TESTS 2, 12 Dec, branch elena-final-tests-2026-12-12] New variables (submission/phase8_features.py, built by
harness/build_phase8_features.py) and a two-part model for the switch count. Same tests as phase8_task1_tests.py
(6 matches, each left out once, every setting chosen inside the 5 training matches, kit scoring). Base M1 = 10 Dec
model + pass in flight, threshold 0.50.

  N1  load over the last 10 s instead of 40 s (team on the ball and defending team)
  N2  load over 40 s and over 10 s together
  N3  load of the players in the pressing duel (defenders in the carrier's pressure zone, and the carrier) instead
      of the team load; N3b: both
  N4  + the carrier's own space (Voronoi cell), next to the support area
  N5  control with offside instead of control_P; N5b: both
  C1  two-part model. (a) How many possession changes: Ridge regression of the number of changes in the 40 s on the
      same variables (alpha chosen inside the training matches by the error on the count), rounded.
      C2: the same with a median regression (least absolute deviation), since the score is an absolute error. (b) When: the
      40 one-second probabilities of M1. The 40-s sequence is the one with exactly that number of changes that is
      most often right second by second given the probabilities (exact search, dynamic programming).
Run from final_team_tech/:  python harness/phase8_task1_tests2.py      Results: outputs/phase8/task1_tests2.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness")); sys.path.insert(0, str(ROOT / "submission"))
import npmodels as nm  # noqa: E402
import phase2_task1 as p2  # noqa: E402
import phase8_task1_tests as t8  # noqa: E402

Y, P0, MATCH, MATCHES, KEEP = t8.Y, t8.P0, t8.MATCH, t8.MATCHES, t8.KEEP
_w = [np.load(ROOT / "outputs" / "windows_phase8" / f"{m}.npz") for m in MATCHES]
NEW_NAMES = list(_w[0]["names"])
NEW = np.concatenate([w["features"] for w in _w])
_l = [np.load(ROOT / "outputs" / "windows" / f"{m}_load.npz") for m in MATCHES]       # harness/build_load_measures.py
LN = list(_l[0]["names"]); LV = np.concatenate([w["values"] for w in _l])
assert all((w["ids"] == np.load(ROOT / "outputs" / "windows" / f"{m}.npz")["ids"]).all() for w, m in zip(_w, MATCHES))


def new(*names):
    return np.column_stack([NEW[:, NEW_NAMES.index(n)] for n in names])


def with_groups(replace=None, add=()):
    """M1 design with some groups replaced or columns added. replace = {group: matrix}."""
    cols = []
    for g in t8.GROUPS:
        if replace and g in replace:
            if replace[g] is not None:
                cols.append(replace[g])
            continue
        cols.append(t8.design([g]))
    cols += list(add)
    return np.column_stack(cols)


def zone_with(control):
    return np.column_stack([t8.hs.col(t8.D, "ball_x"), t8.hs.col(t8.D, "ball_y_abs"), control])


# ---------------------------------------------------------------- two-part model for the switch count

def count_model(X):
    """Ridge on the number of changes, alpha chosen inside the training matches by the count MAE; rounded."""
    n = p2.n_switches(Y).astype(float)
    out = np.zeros(len(Y)); picks = {}
    for test in MATCHES:
        pool = [m for m in MATCHES if m != test]
        err = {}
        for a in (1.0, 10.0, 100.0, 1000.0):
            e = []
            for v in pool:
                tr, va = (MATCH != test) & (MATCH != v), MATCH == v
                pr = nm.predict_ridge(nm.fit_ridge(X[tr], n[tr], a), X[va])
                e.append(np.mean(np.abs(np.clip(np.rint(pr), 0, 39) - n[va])))
            err[a] = np.mean(e)
        a = min(err, key=err.get); picks[test] = a
        te = MATCH == test
        out[te] = nm.predict_ridge(nm.fit_ridge(X[MATCH != test], n[MATCH != test], a), X[te])
    return np.clip(np.rint(out), 0, 39).astype(int), picks


def fit_lad(X, y, alpha, iters=60):
    """Median (least absolute deviation) regression with a ridge penalty, by iteratively reweighted least squares."""
    p = nm.fit_prepare(X); Z = np.column_stack([np.ones(len(X)), nm.prepare(p, X)])
    pen = np.r_[0.0, np.full(Z.shape[1] - 1, alpha)]
    w = np.linalg.solve(Z.T @ Z + np.diag(pen), Z.T @ y)
    for _ in range(iters):
        r = np.maximum(np.abs(y - Z @ w), 0.25)
        Zw = Z / r[:, None]
        w = np.linalg.solve(Zw.T @ Z + np.diag(pen), Zw.T @ y)
    return p, w


def predict_lad(model, X):
    p, w = model
    return np.column_stack([np.ones(len(X)), nm.prepare(p, X)]) @ w


def count_model_lad(X):
    """Median regression of the number of changes; penalty chosen inside the training matches by the count MAE."""
    n = p2.n_switches(Y).astype(float)
    out = np.zeros(len(Y)); picks = {}
    for test in MATCHES:
        pool = [m for m in MATCHES if m != test]
        err = {}
        for a in (1.0, 10.0, 100.0, 1000.0, 10000.0):
            e = []
            for v in pool:
                tr, va = (MATCH != test) & (MATCH != v), MATCH == v
                pr = predict_lad(fit_lad(X[tr], n[tr], a), X[va])
                e.append(np.mean(np.abs(np.clip(np.rint(pr), 0, 39) - n[va])))
            err[a] = np.mean(e)
        a = min(err, key=err.get); picks[test] = a
        te = MATCH == test
        out[te] = predict_lad(fit_lad(X[MATCH != test], n[MATCH != test], a), X[te])
    return np.clip(np.rint(out), 0, 39).astype(int), picks


def decode(Q, n_changes, p0):
    """For each window: the keep/lose sequence over 40 s with exactly n changes that maximises the expected number of
    seconds labelled right (sum of q for 'keep', 1 - q for 'lose')."""
    N, T = Q.shape
    K = int(n_changes.max())
    reward = np.stack([1 - Q, Q], axis=2)                            # [:, b, 0] lose, [:, b, 1] keep
    neg = -1e18
    dp = np.full((N, K + 1, 2), neg); dp[:, 0, :] = reward[:, 0, :]
    back = np.zeros((N, T, K + 1, 2), dtype=np.int8)                 # 0 = same label before, 1 = changed
    for b in range(1, T):
        new_dp = np.full_like(dp, neg)
        for lab in (0, 1):
            stay = dp[:, :, lab]
            change = np.concatenate([np.full((N, 1), neg), dp[:, :-1, 1 - lab]], axis=1)
            pick = change > stay
            new_dp[:, :, lab] = np.where(pick, change, stay) + reward[:, b, lab][:, None]
            back[:, b, :, lab] = pick
        dp = new_dp
    rows = np.arange(N)
    lab = np.argmax(dp[rows, n_changes, :], axis=1)
    k = n_changes.copy()
    keep = np.zeros((N, T), bool)
    for b in range(T - 1, -1, -1):
        keep[:, b] = lab == 1
        ch = back[rows, b, k, lab].astype(bool) if b > 0 else np.zeros(N, bool)
        k = np.where(ch, k - 1, k); lab = np.where(ch, 1 - lab, lab)
    return p2.labels_keep(keep, p0)


if __name__ == "__main__":
    res = {}
    effort10 = new("effort10_P", "effort10_D")
    press = new("press_effort40_D", "press_effort10_D", "carrier_effort40", "carrier_effort10")
    runs = {"M1": t8.design(list(t8.GROUPS)),
            "N1 load 10 s instead of 40 s": with_groups({"load": effort10}),
            "N1b load 10 s (kit acceleration, Mila's L1) instead of 40 s": with_groups(
                {"load": np.column_stack([LV[:, LN.index("L1_P")], LV[:, LN.index("L1_D")]])}),
            "N2 load 40 s + 10 s": with_groups(add=[effort10]),
            "N3 load of the pressing duel instead of team load": with_groups({"load": press}),
            "N3b team load + pressing duel": with_groups(add=[press]),
            "N4 + carrier space": with_groups(add=[new("carrier_area")]),
            "N5 control with offside instead of control_P": with_groups({"zone & control": zone_with(new("control_P_offside")[:, 0])}),
            "N5b control_P + control with offside": with_groups(add=[new("control_P_offside")])}
    Qs = {}
    for name, X in runs.items():
        Q, inner, picks = t8.run(X)
        Qs[name] = Q
        res[name] = t8.report(t8.label(Q, 0.5, P0), {"C chosen": picks})
        r = res[name]
        print(f"{name:52s} F1 {r['f1']:.3f} | MAE {r['switch_mae']:.2f} | bands " + " ".join(f"{b:.3f}" for b in r["bands"])
              + f" | switches {r['switches_predicted']:.2f}", flush=True)
    X = runs["M1"]
    real = p2.n_switches(Y)
    for cname, fn in [("C1 mean (Ridge)", count_model), ("C2 median (LAD)", count_model_lad)]:
        n_hat, picks = fn(X)
        res[f"{cname} count model alone"] = {"count MAE": float(np.mean(np.abs(n_hat - real))), "penalty": picks,
                                             "predicted mean": float(n_hat.mean()), "real mean": float(real.mean())}
        print(res[f"{cname} count model alone"], flush=True)
        lab = decode(Qs["M1"], n_hat, P0)
        key = f"{cname} two-part model (count + M1 timing)"
        res[key] = t8.report(lab)
        r = res[key]
        print(f"{key:52s} F1 {r['f1']:.3f} | MAE {r['switch_mae']:.2f} | bands "
              + " ".join(f"{b:.3f}" for b in r["bands"]) + f" | switches {r['switches_predicted']:.2f}", flush=True)
    (t8.OUT / "task1_tests2.json").write_text(json.dumps(res, indent=1))
