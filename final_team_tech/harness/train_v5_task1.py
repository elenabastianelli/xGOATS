"""Copy of flavio_submission/T1_G4__T2combo_day3/train_t1.py (Flavio, 18 Dec). Only change: it writes into submission/
(or into the folder given with --out) instead of its own folder, and finds final_team_tech/ by itself.

Rebuild the Task 1 weights (task1_two_step.npz) of the final package v5 (submission/) from the 6 released matches.

Run from final_team_tech/ (the team's v4 harness, Python 3.11 + numpy), after the usual feature builds:
    python harness/build_t1_extra.py
    python harness/build_two_step_features.py
    python harness/build_football_features.py
    python harness/train_v5_task1.py

Same model as Y5 (pca_role_noload_plus, 40 per-second logistic regressions, C = 0.001), but every training window
gets an importance weight, so the model learns mostly from high-tempo moments. Two different weights are used:

    weight for the 40 logistic regressions  = tempo^2 * (1 + 0.3 * changes)
    weight for the PCA of the 24 clues       = tempo^2 * (1 + 1.0 * changes)

    tempo   = mean of the possession changes per minute of play over the last 5 and the last 10 minutes before the
              cutoff (past only)
    changes = number of possession changes in the 40 s after the cutoff in that training window (its known
              label, used for training only, never at prediction time)

Weights are scaled to mean 1, so C keeps its meaning.
Part B (count): tempo_k = total changes / total tempo (Poisson maximum likelihood), tempo = mean of the 5- and
10-minute tempo, no extra factor. At prediction time forecast_model.py adds the 3-second smoothing, and two_step.py
places the first change where the keep probability first drops below 0.55."""
import argparse
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]                  # final_team_tech/
SUB = ROOT / "submission"
_a = argparse.ArgumentParser()
_a.add_argument("--out", help="folder for task1_two_step.npz (default: submission/)")
_out = _a.parse_args().out
OUT = Path(_out).resolve() if _out else SUB
OUT.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(ROOT / "harness"), str(SUB)]
import train_two_step as tt  # noqa: E402
import npmodels as nm  # noqa: E402

C = 0.001
VARIANT = "pca_role_noload_plus"
PCA_K = 6


def fit_weighted_logistic(Z, y, C, s, iters=50, tol=1e-10):
    """npmodels.fit_logistic with a weight s per row (penalty and C unchanged)."""
    n, k = Z.shape
    A = np.column_stack([np.ones(n), Z])
    w = np.zeros(k + 1)
    pen = np.r_[0.0, np.ones(k)]
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(A @ w)))
        g = C * A.T @ (s * (p - y)) + pen * w
        H = C * (A * (s * p * (1 - p))[:, None]).T @ A + np.diag(pen)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < tol:
            break
    return w


rows = np.ones(len(tt.MATCH), bool)
names = [str(n) for n in tt.D["names"]]
t10 = np.nan_to_num(tt.TEMPO, nan=np.nanmedian(tt.TEMPO))
t5 = tt.D["features"][:, names.index("tempo_5min")].astype(float)
t5 = np.where(np.isfinite(t5) & (t5 > 0), t5, np.nanmedian(t5))
tempo = 0.5 * (t5 + t10)
s = tempo ** 2 * (1 + 0.3 * tt.NSW.astype(float))
s = s / s.mean()
s_pca = tempo ** 2 * (1 + 1.0 * tt.NSW.astype(float))

# design: the team's preprocessing, then the PCA refitted with the weights
w, _ = tt.fit_design(rows, tt.VARIANTS[VARIANT])
sn = s_pca / s_pca.sum()
z = nm.prepare({k: w[f"rest_{k}"] for k in ("median", "mean", "scale")}, tt.RAW["rest"][rows])
mu = (sn[:, None] * z).sum(0)
zc = z - mu
_, sv, Vt = np.linalg.svd(np.sqrt(sn)[:, None] * zc, full_matrices=False)
V = Vt[:PCA_K].T
pr = zc @ V
sd = np.sqrt((sn[:, None] * (pr - (sn[:, None] * pr).sum(0)) ** 2).sum(0))
sd[sd == 0] = 1
w["pca_mean"], w["pca_V"], w["pca_sd"] = mu, V, sd
w["pca_explained"] = float((sv[:PCA_K] ** 2).sum() / (sv ** 2).sum())
Z = tt.design_rows(w, rows)

fits = [fit_weighted_logistic(Z, tt.KEEP[:, b], C, s) for b in range(40)]
w["coef"] = np.array([f[1:] for f in fits])
w["intercept"] = np.array([f[0] for f in fits])
w["C"] = C

# part B: Poisson maximum-likelihood k = total changes / total tempo (tempo = mean of the 5- and 10-minute tempo,
# as in forecast_model.py), no extra factor
tb = np.nanmean([tt.D["features"][:, names.index("tempo_5min")].astype(float), tt.TEMPO], axis=0)
ok = np.isfinite(tb) & (tb > 0)
w["tempo_k"] = round(float(tt.NSW[ok].sum() / tb[ok].sum()), 4)   # 0.5401, as uploaded
w["tempo_median"] = float(np.nanmedian(tb))
w["tempo_window_minutes"] = 7.5
w["variant"] = VARIANT
w["trained_on"] = np.array(sorted(set(tt.MATCH)))
np.savez(OUT / "task1_two_step.npz", **w)
print("saved", OUT / "task1_two_step.npz", "C =", C, "tempo_k =", round(w["tempo_k"], 4))
