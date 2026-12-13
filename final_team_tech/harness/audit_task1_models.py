"""Audit Task 1 logistic assumptions and tune tree alternatives by match.

Run from the repository root with the project environment's Python:
    python final_team_tech/harness/audit_task1_models.py

This optional audit needs xgboost in addition to the repository requirements.
On macOS, XGBoost also needs the OpenMP runtime (libomp).

Outer leave-one-match-out folds estimate performance. Within each outer training
set, leave-one-match-out folds choose hyperparameters by mean match log loss.
For forest and XGBoost, the winning configuration's inner held-out
probabilities choose a threshold using the team's equal-weight relative F1
and switch-MAE improvement over persistence. Thresholds never see the outer
held-out match. A final full-data choice is also reported for future fitting.
All preprocessing is fitted within its fold. Results are exploratory because
only six matches are available and model families are compared on these folds.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import SplineTransformer
from xgboost import XGBClassifier

from check_task1_nonlinearity import FEATURES, MATCHES, ROOT, load_windows, score
from check_task1_trees import impute
import npmodels as nm


LOGISTIC = [{"C": c} for c in (0.01, 0.1, 1.0)]
FOREST = [
    {"n_estimators": 150, "max_depth": 6, "min_samples_leaf": 15, "max_features": 0.8},
    {"n_estimators": 150, "max_depth": 10, "min_samples_leaf": 10, "max_features": 0.8},
    {"n_estimators": 150, "max_depth": None, "min_samples_leaf": 25, "max_features": 0.8},
]
XGBOOST = [
    {"n_estimators": 100, "max_depth": 2, "learning_rate": 0.05, "min_child_weight": 20},
    {"n_estimators": 200, "max_depth": 2, "learning_rate": 0.05, "min_child_weight": 20},
    {"n_estimators": 150, "max_depth": 3, "learning_rate": 0.05, "min_child_weight": 40},
]
CURVED = ("time_since_switch", "ball_x", "pressure_carrier", "ball_speed", "effort_P", "effort_D")
THRESHOLDS = tuple(round(0.20 + 0.02 * i, 2) for i in range(31))


def logloss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def predict(kind, params, xtr, ytr, xte):
    if kind in ("logistic", "spline_logistic"):
        prep = nm.fit_prepare(xtr)
        ztr, zte = nm.prepare(prep, xtr), nm.prepare(prep, xte)
        if kind == "spline_logistic":
            ix = [FEATURES.index(f) for f in CURVED]
            spl = SplineTransformer(n_knots=4, degree=2, include_bias=False,
                                    knots="quantile", extrapolation="constant")
            extra_tr = spl.fit_transform(ztr[:, ix])
            extra_te = spl.transform(zte[:, ix])
            ztr, zte = np.column_stack((ztr, extra_tr)), np.column_stack((zte, extra_te))
            prep2 = nm.fit_prepare(ztr)
            ztr, zte = nm.prepare(prep2, ztr), nm.prepare(prep2, zte)
        return np.column_stack([
            nm.predict_logistic(nm.fit_logistic(ztr, ytr[:, b], params["C"]), zte)
            for b in range(40)
        ])
    xtr, xte = impute(xtr, xte)
    if kind == "forest":
        model = RandomForestRegressor(**params, n_jobs=4, random_state=42)
        model.fit(xtr, ytr)
        return np.clip(model.predict(xte), 0, 1)
    if kind == "xgboost":
        # A horizon column lets one classifier learn a probability for each second.
        def expanded(x):
            return np.column_stack((np.repeat(x, 40, axis=0),
                                    np.tile(np.arange(40), len(x))))
        model = XGBClassifier(**params, objective="binary:logistic", eval_metric="logloss",
                              tree_method="hist", subsample=0.8, colsample_bytree=0.8,
                              reg_lambda=1.0, n_jobs=4, random_state=42)
        model.fit(expanded(xtr), ytr.ravel())
        return model.predict_proba(expanded(xte))[:, 1].reshape(-1, 40)
    raise ValueError(kind)


def tune(kind, configs, x, y, match, outer):
    remaining = [m for m in MATCHES if m != outer] if outer is not None else MATCHES
    pool = np.isin(match, remaining)
    folds = [(pool & (match != m), match == m) for m in remaining]
    losses = []
    inner_predictions = []
    for params in configs:
        oof = np.full_like(y, np.nan)
        fold_losses = []
        for tr, va in folds:
            oof[va] = predict(kind, params, x[tr], y[tr], x[va])
            fold_losses.append(logloss(y[va], oof[va]))
        losses.append(float(np.mean(fold_losses)))
        inner_predictions.append(oof)
    best = int(np.argmin(losses))
    return configs[best], losses, inner_predictions[best][pool]


def choose_threshold(y, p0, q):
    """Use the repository's predeclared two-metric rule on inner predictions."""
    fb, mb, _, _ = score(y, p0, np.ones_like(q))
    candidates = {}
    for threshold in THRESHOLDS:
        f1, mae, predicted, actual = score(y, p0, (q >= threshold).astype(float))
        combined = (f1 - fb) / fb + (mb - mae) / mb
        candidates[threshold] = {"combined": float(combined), "macro_f1": float(f1),
                                 "switch_mae": float(mae), "predicted_switches": float(predicted),
                                 "actual_switches": float(actual)}
    # Prefer the default threshold if multiple candidates produce identical labels.
    selected = max(THRESHOLDS, key=lambda t: (candidates[t]["combined"], -abs(t - 0.5)))
    return selected, {str(t): v for t, v in candidates.items()}


def diagnostics(x, keep, match, predictions):
    missing = {f: float(np.mean(~np.isfinite(x[:, i]))) for i, f in enumerate(FEATURES)}
    xfilled, _ = impute(x, x[:1])
    sd = np.std(xfilled, axis=0)
    nonconstant = sd > 1e-12
    scaled = (xfilled[:, nonconstant] - xfilled[:, nonconstant].mean(axis=0)) / sd[nonconstant]
    corr = np.corrcoef(xfilled[:, nonconstant], rowvar=False)
    names = np.asarray(FEATURES)[nonconstant]
    pairs = sorted(({"features": [str(names[i]), str(names[j])], "r": float(corr[i, j])}
                    for i in range(len(names)) for j in range(i)
                    if np.isfinite(corr[i, j]) and abs(corr[i, j]) >= 0.9),
                   key=lambda a: -abs(a["r"]))
    p = predictions["logistic"]
    cal = []
    for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 40)):
        cal.append({"seconds": [lo, hi], "observed": float(keep[:, lo:hi].mean()),
                    "predicted": float(p[:, lo:hi].mean()),
                    "brier": float(np.mean((keep[:, lo:hi] - p[:, lo:hi]) ** 2))})
    bins = []
    cuts = np.quantile(p.ravel(), np.linspace(0, 1, 11))
    for i in range(10):
        mask = (p >= cuts[i]) & ((p <= cuts[i + 1]) if i == 9 else (p < cuts[i + 1]))
        bins.append({"mean_prediction": float(p[mask].mean()),
                     "observed": float(keep[mask].mean()), "n": int(mask.sum())})
    # Match-specific class counts test whether an inner/outer fit could be separated.
    class_counts = {m: {"keep": int(keep[match == m].sum()),
                        "switch": int((1 - keep[match == m]).sum())} for m in MATCHES}
    fold_min_class_count = {}
    for m in MATCHES:
        train_counts = keep[match != m].sum(axis=0)
        ntrain = int(np.sum(match != m))
        fold_min_class_count[m] = int(np.minimum(train_counts, ntrain - train_counts).min())
    return {"missing_fraction": missing, "zero_variance_features": list(np.asarray(FEATURES)[~nonconstant]),
            "high_correlation_pairs": pairs, "matrix_rank": int(np.linalg.matrix_rank(xfilled)),
            "standardized_condition_number": float(np.linalg.cond(scaled)),
            "class_counts": class_counts, "minimum_per_second_class_count_in_outer_training": fold_min_class_count,
            "calibration_by_horizon": cal,
            "calibration_deciles": bins,
            "extreme_logistic_probability_fraction": float(np.mean((p < 0.01) | (p > 0.99)))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--windows", type=Path, default=ROOT / "outputs" / "windows")
    ap.add_argument("--output", type=Path, default=ROOT / "outputs" / "task1_model_audit.json")
    args = ap.parse_args()
    x, y, p0, match = load_windows(args.windows)
    keep = ((y.reshape(-1, 40, 25) == p0[:, None, None]).mean(axis=2) > 0.5).astype(float)
    configs = {"logistic": LOGISTIC, "forest": FOREST, "xgboost": XGBOOST}
    predictions = {name: np.empty_like(keep) for name in (*configs, "spline_logistic")}
    predictions.update({f"{name}_tuned_threshold": np.empty_like(keep)
                        for name in ("forest", "xgboost")})
    selections = {}
    for heldout in MATCHES:
        train, test = match != heldout, match == heldout
        selections[heldout] = {}
        for kind, choices in configs.items():
            best, losses, inner_q = tune(kind, choices, x, keep, match, heldout)
            selections[heldout][kind] = {"best": best, "inner_logloss": losses}
            predictions[kind][test] = predict(kind, best, x[train], keep[train], x[test])
            if kind in ("forest", "xgboost"):
                threshold, candidate_scores = choose_threshold(y[train], p0[train], inner_q)
                selections[heldout][kind].update({"threshold": threshold,
                                                   "inner_threshold_scores": candidate_scores})
                predictions[f"{kind}_tuned_threshold"][test] = (
                    predictions[kind][test] >= threshold).astype(float)
        # Focused functional-form check: same selected C and folds, train-only spline knots.
        params = selections[heldout]["logistic"]["best"]
        predictions["spline_logistic"][test] = predict("spline_logistic", params,
                                                        x[train], keep[train], x[test])
        print(f"finished held-out match {heldout}", flush=True)
    final_selection = {}
    for kind in ("forest", "xgboost"):
        best, losses, oof = tune(kind, configs[kind], x, keep, match, None)
        threshold, candidate_scores = choose_threshold(y, p0, oof)
        final_selection[kind] = {"best": best, "inner_logloss": losses,
                                 "threshold": threshold, "threshold_scores": candidate_scores}
    results = {"n_windows": len(x), "n_matches": len(MATCHES), "features": FEATURES,
               "configs": configs, "threshold_grid": THRESHOLDS, "selection": selections,
               "final_full_data_selection": final_selection, "metrics": {},
               "diagnostics": diagnostics(x, keep, match, predictions)}
    for kind, p in predictions.items():
        results["metrics"][kind] = {}
        probability = predictions[kind.removesuffix("_tuned_threshold")]
        for m in ("pooled",) + MATCHES:
            rows = np.ones(len(x), bool) if m == "pooled" else match == m
            f1, mae, predicted, actual = score(y[rows], p0[rows], p[rows])
            results["metrics"][kind][m] = {
                "macro_f1": float(f1), "switch_mae": float(mae),
                "predicted_switches": float(predicted), "actual_switches": float(actual),
                "logloss": logloss(keep[rows], probability[rows]),
                "brier": float(np.mean((keep[rows] - probability[rows]) ** 2))}
    results["metrics"]["persistence"] = {}
    for m in ("pooled",) + MATCHES:
        rows = np.ones(len(x), bool) if m == "pooled" else match == m
        f1, mae, predicted, actual = score(y[rows], p0[rows], np.ones_like(keep[rows]))
        results["metrics"]["persistence"][m] = {
            "macro_f1": float(f1), "switch_mae": float(mae),
            "predicted_switches": float(predicted), "actual_switches": float(actual)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    print("\nPooled out-of-match metrics (trees shown at 0.5 and nested tuned thresholds):")
    for name, records in results["metrics"].items():
        q = records["pooled"]
        print(f"{name:18s} F1 {q['macro_f1']:.3f}  switch MAE {q['switch_mae']:.2f}"
              f"  predicted switches {q['predicted_switches']:.2f}  logloss {q.get('logloss', float('nan')):.3f}")
    print(f"Saved {args.output}")
    print("Full-data choices for future fitting:",
          {kind: {"hyperparameters": record["best"], "threshold": record["threshold"]}
           for kind, record in final_selection.items()})


if __name__ == "__main__":
    main()
