"""
Project plan, phase 6: fit the final models on all 6 matches and save the Codabench weights.

12 Dec: the final Task 1 model is now the two-step model (submission/two_step.py, weights task1_two_step.npz from
pipeline/train_two_step.py). The Task 1 part of final_weights.npz below is the 10 Dec model: still written, for
comparison, but no longer used by forecast_model.py. control_model.py (Task 2) still uses final_weights.npz.

  Task 1  direct logistic regression, one per second (40), target = "the team on the ball at the cutoff keeps the
          majority of the second"; variables = LOAD FIRST, then the other 16 TT2 variables + 3 lagged variables;
          threshold 0.5
  Task 2  Ridge on the change of the home share in each second; variables = LOAD FIRST, then the other TT2
          variables (TT2 step S5 = the full TT2 model), home view, signed variables centred on the training windows;
          output interpolated (in control_model.py). 13 Dec: base = the kit's exact control at the cutoff
  Task 3  official baseline [0, 0] (no weights)
14 Dec: the load (effort_P/D, effort_home/away) comes from Savitzky-Golay smoothed positions
(submission/tt2_features.py): rebuild outputs/windows (pipeline/build_windows.py) before training.
v4 (14 Dec, an idea from an exploratory team branch): Task 2 gets one more variable, tempo_5min (possession changes per minute of play
over the last 5 minutes, two_step.tempo), the last column; it is read from outputs/windows_twostep
(pipeline/build_two_step_features.py), so build that before training.
Load stays in both models: the course asks what effort buys, so the submitted models keep it (10 Dec evening, team decision;
A 10 Dec proposal for Task 2 was S4 without load: 0-40 s MAE 8.39 vs 8.53 with load, see docs/04-task2-pitch-control.md).
Penalties: chosen by leaving each match out once (the 6 folds), then the model is refitted on all windows.
Everything the Codabench files need is saved: variable names in order, medians, means, scales, coefficients,
intercepts, centring values, threshold. NumPy only.
Run from the repository root (Python 3.11 + the kit's requirements):
    python pipeline/train_v4_models.py                     # all 6 matches -> submission/final_weights.npz (Final Evaluation)
    python pipeline/train_v4_models.py --exclude J03WPY    # 5 matches -> outputs/final_weights_without_J03WPY.npz
The Codabench Model Testing leaderboard scores J03WPY (10 Dec check: two leaderboard rows reproduced exactly), so a
model trained on all 6 matches gets an in-sample score there. To check a model on that leaderboard fairly, copy
submission/ to a new folder, replace final_weights.npz with the file trained without J03WPY, and package that folder.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import numpy_models as nm  # noqa: E402
import evaluation_harness as hs  # noqa: E402

LAGS = ["pressure_change_3s", "ball_progress_3s", "control_change_3s"]
T1_LOAD = ["effort_P", "effort_D"]                                     # load first (staff feedback)
T1_VARS = T1_LOAD + [v for v in hs.T1_VARS if v not in T1_LOAD] + LAGS
T2_LOAD = ["effort_home", "effort_away"]                               # load first, and kept in Task 2
T2_NAMES = T2_LOAD + ["control_now", "home_on_ball"] + [f"home_on_ball_x_{f}" for f in hs.SIGNED] + hs.DYNAMICS + \
    ["tempo_5min"]                                                     # v4


def load():
    """hs.load() + tempo_5min from outputs/windows_twostep (v4)."""
    D = hs.load()
    parts = [np.load(ROOT / "outputs" / "windows_twostep" / f"{m}.npz") for m in hs.MATCHES]
    assert (np.concatenate([p["ids"] for p in parts]) == D["ids"]).all()
    names = [str(s) for s in parts[0]["names"]]
    x = np.concatenate([p["features"] for p in parts])[:, names.index("tempo_5min")]
    D["features"] = np.column_stack([D["features"], x]); D["names"] = list(D["names"]) + ["tempo_5min"]
    return D


def t2_base(D):
    # 13 Dec: the forecast starts from the kit's exact control at the cutoff (what control_model.py reads in
    # tracking["control"]); our grid control only if it is missing, as in control_model.py
    c_now = hs.col(D, "control_home_now")
    return np.where(np.isfinite(D["control_at_cutoff"]), D["control_at_cutoff"], c_now)


def t2_design(D, train, tempo5=True):
    # tempo5=False: the v3 design (without tempo_5min), for the comparisons in load_savitzky_golay.py and v4_evaluation.py
    s = np.where(D["p0"] == 1, 1.0, -1.0)
    cols = [hs.col(D, f) for f in T2_LOAD] + [t2_base(D) - 0.5, s]
    means = {}
    for f in hs.SIGNED:
        x = hs.col(D, f); means[f] = float(np.nanmean(x[train])); cols.append(s * (x - means[f]))
    cols += [hs.col(D, f) for f in hs.DYNAMICS]
    if tempo5:
        cols.append(hs.col(D, "tempo_5min"))
    return np.column_stack(cols), means


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fit the final models and save the Codabench weights.")
    ap.add_argument("--exclude", choices=hs.MATCHES, help="leave this match out of training (e.g. J03WPY)")
    args = ap.parse_args()
    D = load()
    if args.exclude:                                   # keep only the windows of the other matches
        keep_rows = D["match"] != args.exclude
        D = {k: (v[keep_rows] if isinstance(v, np.ndarray) and len(v) == len(keep_rows) else v) for k, v in D.items()}
    match = D["match"]
    M = [m for m in hs.MATCHES if m != args.exclude]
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
    C_NOW = t2_base(D)                                     # 13 Dec: exact kit control at the cutoff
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
    target = ROOT / "outputs" / f"final_weights_without_{args.exclude}.npz" if args.exclude else \
        ROOT / "outputs" / "v4" / "final_weights.npz"            # never into submission/ (final models)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, **w)
    (ROOT / "outputs" / f"final_training{'_without_' + args.exclude if args.exclude else ''}.json").write_text(json.dumps(
        {"task1_C": C1, "task1_loss": loss, "task2_alpha": A2, "task2_loss": loss2, "windows": int(len(match)),
         "matches": M}, indent=1))
    print(f"saved {target.relative_to(ROOT)}:", {k: (v.shape if hasattr(v, "shape") else v) for k, v in w.items()})
