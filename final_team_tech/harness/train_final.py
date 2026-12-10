"""
FINAL_PLAN Phase 6: fit the final models on all 6 matches and save the Codabench weights.

  Task 1  direct logistic regression, one per second (40), target = "the team on the ball at the cutoff keeps the
          majority of the second"; variables = the 18 TT2 variables (WITH load) + 3 lagged variables; threshold 0.5
  Task 2  Ridge on the change of the home share in each second; variables = TT2 step S4 (WITHOUT load), home view,
          signed variables centred on the training windows; output interpolated (in control_model.py)
  Task 3  official baseline [0, 0] (no weights)
Penalties: chosen by leaving each match out once (the 6 folds), then the model is refitted on all windows.
Everything the Codabench files need is saved: variable names in order, medians, means, scales, coefficients,
intercepts, centring values, threshold. NumPy only.
Run from final_project/ in xgoats-codabench:  python harness/train_final.py      Output: submission/final_weights.npz
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
import npmodels as nm  # noqa: E402
import harness as hs  # noqa: E402

LAGS = ["pressure_change_3s", "ball_progress_3s", "control_change_3s"]
T1_VARS = hs.T1_VARS + LAGS
T2_NAMES = ["control_now", "home_on_ball"] + [f"home_on_ball_x_{f}" for f in hs.SIGNED] + hs.DYNAMICS


def t2_design(D, train):
    s = np.where(D["p0"] == 1, 1.0, -1.0)
    cols = [hs.col(D, "control_home_now") - 0.5, s]
    means = {}
    for f in hs.SIGNED:
        x = hs.col(D, f); means[f] = float(np.nanmean(x[train])); cols.append(s * (x - means[f]))
    cols += [hs.col(D, f) for f in hs.DYNAMICS]
    return np.column_stack(cols), means


if __name__ == "__main__":
    D = hs.load()
    match = D["match"]
    M = hs.MATCHES
    ALL = np.ones(len(match), bool)

    # ---- Task 1
    X1 = np.column_stack([hs.col(D, f) for f in T1_VARS])
    keep = (hs.kept_share(D) > 0.5).astype(float)
    loss = {}
    for C in (0.01, 0.1, 1.0):
        ls = []
        for v in M:
            tr, va = match != v, match == v
            p = nm.fit_prepare(X1[tr]); Ztr, Zva = nm.prepare(p, X1[tr]), nm.prepare(p, X1[va])
            q = np.column_stack([nm.predict_logistic(nm.fit_logistic(Ztr, keep[tr, b], C), Zva) for b in range(40)])
            q = np.clip(q, 1e-9, 1 - 1e-9)
            ls.append(float(-np.mean(keep[va] * np.log(q) + (1 - keep[va]) * np.log(1 - q))))
        loss[C] = float(np.mean(ls))
    C1 = min(loss, key=loss.get)
    p1 = nm.fit_prepare(X1)
    Z1 = nm.prepare(p1, X1)
    fits = [nm.fit_logistic(Z1, keep[:, b], C1) for b in range(40)]
    print(f"task 1: C chosen {C1} (mean left-out log-loss {loss})", flush=True)

    # ---- Task 2
    C_NOW = hs.col(D, "control_home_now")
    T2 = D["task2_target"].reshape(-1, 40, 25).mean(axis=2) - C_NOW[:, None]
    loss2 = {}
    for a in hs.ALPHAS:
        ls = []
        for v in M:
            tr, va = match != v, match == v
            X2, _ = t2_design(D, tr)
            pred = C_NOW[va][:, None] + nm.predict_ridge(nm.fit_ridge(X2[tr], T2[tr], a), X2[va])
            ls.append(float(np.mean(np.abs(np.repeat(np.clip(pred, 0, 1), 25, axis=1) - D["task2_target"][va]))))
        loss2[a] = float(np.mean(ls))
    A2 = min(loss2, key=loss2.get)
    X2, means = t2_design(D, ALL)
    m2 = nm.fit_ridge(X2, T2, A2)
    print(f"task 2: alpha chosen {A2} (mean left-out MAE {loss2})", flush=True)

    w = {"task1_features": np.array(T1_VARS), "task1_median": p1["median"], "task1_mean": p1["mean"],
         "task1_scale": p1["scale"], "task1_coef": np.array([f["coef"] for f in fits]),
         "task1_intercept": np.array([f["intercept"] for f in fits]), "task1_C": C1, "task1_threshold": 0.5,
         "task2_features": np.array(T2_NAMES), "task2_median": m2["median"], "task2_mean": m2["mean"],
         "task2_scale": m2["scale"], "task2_coef": m2["coef"].T, "task2_intercept": m2["intercept"],
         "task2_alpha": A2, "task2_centre_names": np.array(hs.SIGNED),
         "task2_centre_values": np.array([means[f] for f in hs.SIGNED])}
    np.savez(ROOT / "submission" / "final_weights.npz", **w)
    (ROOT / "outputs" / "final_training.json").write_text(json.dumps(
        {"task1_C": C1, "task1_loss": loss, "task2_alpha": A2, "task2_loss": loss2, "windows": int(len(match))}, indent=1))
    print("saved submission/final_weights.npz:", {k: (v.shape if hasattr(v, "shape") else v) for k, v in w.items()})
