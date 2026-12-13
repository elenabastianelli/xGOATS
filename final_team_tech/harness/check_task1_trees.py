"""Evaluate tree models for possession on six held-out matches.

Run from the repository root:
    python final_team_tech/harness/check_task1_trees.py

Uses the feature windows created by build_windows.py. For each of six rounds,
one entire match is held out. The other five supply training features, labels,
and imputation medians. Hyperparameters and the 0.5 decision threshold are
fixed below; no held-out labels are used to choose settings. This is an
exploratory comparison, so selecting a winner from its results would require
new matches for an unbiased final test.
"""

from pathlib import Path
import argparse

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestRegressor

from check_task1_nonlinearity import MATCHES, load_windows, predict as logistic_predict, score

ROOT = Path(__file__).resolve().parents[1]


def impute(train, test):
    median = np.nanmedian(train, axis=0)
    median = np.where(np.isfinite(median), median, 0.0)
    return (np.where(np.isfinite(train), train, median),
            np.where(np.isfinite(test), test, median))


def forest_predict(train_x, train_y, test_x):
    model = RandomForestRegressor(n_estimators=150, max_depth=8, min_samples_leaf=15,
                                  max_features=0.8, n_jobs=4, random_state=42)
    model.fit(train_x, train_y)
    return np.clip(model.predict(test_x), 0.0, 1.0)


def boosted_predict(train_x, train_y, test_x):
    out = np.empty((len(test_x), 40))
    for second in range(40):
        model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=8, learning_rate=0.05,
                                                min_samples_leaf=30, l2_regularization=1.0,
                                                early_stopping=False, random_state=42)
        model.fit(train_x, train_y[:, second])
        out[:, second] = model.predict_proba(test_x)[:, 1]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, default=ROOT / "outputs" / "windows")
    args = parser.parse_args()
    try:
        x, y, p0, match = load_windows(args.windows)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    keep = ((y.reshape(-1, 40, 25) == p0[:, None, None]).mean(axis=2) > 0.5).astype(float)
    predictions = {name: np.empty((len(x), 40)) for name in ("logistic", "random forest", "boosted trees")}
    for match_name in MATCHES:
        train, test = match != match_name, match == match_name
        train_x, test_x = impute(x[train], x[test])
        predictions["logistic"][test] = logistic_predict(x, keep, train, test, False, 0.01)
        predictions["random forest"][test] = forest_predict(train_x, keep[train], test_x)
        predictions["boosted trees"][test] = boosted_predict(train_x, keep[train], test_x)
        print(f"finished held-out match {match_name}", flush=True)
    print("\nEntire-match holdout; F1 higher is better, switch MAE lower is better")
    print("model / match                  macro F1  switch MAE  predicted  actual switches/window")
    for name, q in predictions.items():
        for match_name in ("pooled",) + MATCHES:
            rows = np.ones(len(x), bool) if match_name == "pooled" else match == match_name
            f1, mae, predicted, actual = score(y[rows], p0[rows], q[rows])
            print(f"{name + ' / ' + match_name:30s} {f1:8.3f} {mae:11.2f} {predicted:10.2f} {actual:10.2f}")
    f1, _, _, actual = score(y, p0, np.ones((len(x), 40)))
    print(f"{'persistence / pooled':30s} {f1:8.3f} {actual:11.2f} {0.0:10.2f} {actual:10.2f}")


if __name__ == "__main__":
    main()
