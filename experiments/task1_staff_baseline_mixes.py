"""
[TESTS, 12 Dec evening] Mixes of the staff baseline (starting kit) and our Task 1 model. Same evaluation as the other
phase8 tests: 6 matches, each left out once, settings chosen inside the 5 training matches, kit scoring.

  S0   staff baseline as in the kit: its 44 variables, Ridge (alpha = 10) on the share of each second's 25 frames
       with Home on the ball, Home if >= 0.5
  S0b  the same with alpha chosen inside the training matches (lowest squared error)
  H1   S0b + our variables (R2 + offside), turned to the Home view: S and S x each variable (S = +1 if Home has the
       ball at the cutoff, -1 if Away)
  H1o  the staff recipe (linear Ridge, Home view) with our variables only
  L1   our variables, linear Ridge on the share of each second kept by the team on the ball, keep if >= 0.5
  O    our model R2 + offside (logistic per second, threshold 0.50)
  O+S  our model + the staff variables (as they are and x S)
Run from the repository root:  python experiments/task1_staff_baseline_mixes.py      Results: outputs/phase8/hybrid.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline")); sys.path.insert(0, str(ROOT / "submission"))
import numpy_models as nm  # noqa: E402
import task1_initial_ideas as p2  # noqa: E402
import task1_recipes_a as t8  # noqa: E402
import task1_recipes_c as t3  # noqa: E402

Y, P0, MATCH, MATCHES, S = t8.Y, t8.P0, t8.MATCH, t8.MATCHES, t8.S
XS = np.concatenate([np.load(ROOT / "outputs" / "windows_staff" / f"{m}.npz")["features"] for m in MATCHES])
XO = t3.RUNS["R2 + K3 offside"]
N = len(Y)
HOME = (Y.reshape(N, 40, 25) == 1).mean(axis=2)
KEEPSHARE = (Y.reshape(N, 40, 25) == P0[:, None, None]).mean(axis=2)
ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0]


def ridge_lomo(X, T, alpha=None):
    out, picks = np.zeros_like(T), {}
    for test in MATCHES:
        if alpha is None:
            pool = [m for m in MATCHES if m != test]
            err = {a: 0.0 for a in ALPHAS}
            for a in ALPHAS:
                for v in pool:
                    tr, va = (MATCH != test) & (MATCH != v), MATCH == v
                    err[a] += np.mean((nm.predict_ridge(nm.fit_ridge(X[tr], T[tr], a), X[va]) - T[va]) ** 2)
            a = min(err, key=err.get)
        else:
            a = alpha
        picks[test] = a
        te = MATCH == test
        out[te] = nm.predict_ridge(nm.fit_ridge(X[MATCH != test], T[MATCH != test], a), X[te])
    return out, picks


def home_labels(H):
    return np.repeat(np.where(H >= 0.5, 1, 2), 25, axis=1).astype(np.int64)


def signed(X):
    return S[:, None] * (X - np.nanmean(X, axis=0))


if __name__ == "__main__":
    res = {}
    runs = {}
    H, pk = ridge_lomo(XS, HOME, 10.0); runs["S0 staff baseline (kit recipe, alpha 10)"] = (home_labels(H), pk, H)
    H, pk = ridge_lomo(XS, HOME); runs["S0b staff baseline, alpha chosen"] = (home_labels(H), pk, H)
    XH = np.column_stack([XS, S, signed(XO)])
    H, pk = ridge_lomo(XH, HOME); runs["H1 staff + our variables (linear, Home view)"] = (home_labels(H), pk, H)
    H, pk = ridge_lomo(np.column_stack([S, signed(XO)]), HOME); runs["H1o staff recipe, our variables only"] = (home_labels(H), pk, H)
    K, pk = ridge_lomo(XO, KEEPSHARE); runs["L1 our variables, linear on the kept share"] = (t8.label(K, 0.5, P0), pk, K)
    Q, _, pk = t8.run(XO); runs["O our model R2 + offside (logistic)"] = (t8.label(Q, 0.5, P0), pk, Q)
    Q, _, pk = t8.run(np.column_stack([XO, XS, signed(XS)])); runs["O+S our model + staff variables"] = (t8.label(Q, 0.5, P0), pk, Q)
    ref_s = ref_o = None
    for name, (lab, pk, raw) in runs.items():
        r = t8.report(lab, {"penalty chosen": {k: (v if np.isscalar(v) else list(v)) for k, v in pk.items()}})
        res[name] = r
        ref_s = ref_s or r
        if name.startswith("O our"):
            ref_o = r
        near = float(np.mean(np.abs(raw - 0.5) < 0.1))
        r["share of seconds with a forecast within 0.1 of the 0.5 threshold"] = near
        print(f"{name:52s} F1 {r['f1']:.3f} | MAE {r['switch_mae']:.2f} | bands " + " ".join(f"{b:.3f}" for b in r["bands"])
              + f" | switches {r['switches_predicted']:.2f} | near 0.5: {near:.2f}", flush=True)
    for name, r in res.items():
        r["F1 better than staff in"] = sum(r["by_match"][m]["f1"] > ref_s["by_match"][m]["f1"] for m in MATCHES)
        r["MAE better than staff in"] = sum(r["by_match"][m]["switch_mae"] < ref_s["by_match"][m]["switch_mae"] for m in MATCHES)
        print(f"  {name}: vs staff F1 {r['F1 better than staff in']}/6, MAE {r['MAE better than staff in']}/6")
    (t8.OUT / "hybrid.json").write_text(json.dumps(res, indent=1))
