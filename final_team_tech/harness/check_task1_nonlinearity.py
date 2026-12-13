"""Compare linear and nonlinear Task 1 logits on held-out matches.

Run from the repository root:
    python final_team_tech/harness/check_task1_nonlinearity.py

Requires the six outputs/windows/<match>.npz files made by build_windows.py.
The nonlinear model adds predeclared quadratic and interaction terms to the
final model's input features. Both models use the same L2 penalty and decision
threshold, so this is a focused check of the feature-response shape, not a
search for the best possible model. No held-out match is used for preprocessing.
"""

from pathlib import Path
import argparse
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import npmodels as nm  # noqa: E402

MATCHES = ("J03WMX", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9")
LOAD = ("effort_P", "effort_D")
STATE = ("time_since_switch", "switches_40s", "switches_120s", "poss_share_60s", "poss_share_300s")
BALL = ("ball_speed", "ball_free", "near_touchline", "near_goalline", "out_soon")
FEATURES = LOAD + STATE + ("ball_x", "ball_y_abs", "control_P", "proximity_ratio", "pressure_carrier",
                           "support_area") + BALL + ("pressure_change_3s", "ball_progress_3s", "control_change_3s")
# Keep the expansion small: six curvature checks and two football interactions.
CURVED = ("time_since_switch", "ball_x", "pressure_carrier", "ball_speed", "effort_P", "effort_D")
INTERACTIONS = (("pressure_carrier", "ball_free"), ("pressure_carrier", "effort_D"))


def load_windows(folder):
    missing = [folder / f"{m}.npz" for m in MATCHES if not (folder / f"{m}.npz").is_file()]
    if missing:
        raise FileNotFoundError("Missing window files, starting with " + str(missing[0]) +
                                ". Generate them with harness/build_windows.py using the course data and kit.")
    xs, ys, p0s, match = [], [], [], []
    for m in MATCHES:
        with np.load(folder / f"{m}.npz", allow_pickle=False) as d:
            names = list(d["feature_names"].astype(str))
            x = d["features"]
            if "extra_features" in d.files:
                names += list(d["extra_names"].astype(str))
                x = np.column_stack((x, d["extra_features"]))
            absent = set(FEATURES) - set(names)
            if absent:
                raise ValueError(f"{m}: missing required features {sorted(absent)}")
            xs.append(x[:, [names.index(f) for f in FEATURES]])
            ys.append(d["task1_target"].astype(np.int64))
            p0s.append(d["p0"].astype(np.int64))
            match.extend([m] * len(xs[-1]))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(p0s), np.asarray(match)


def augment(z):
    columns = [z]
    columns += [z[:, FEATURES.index(f), None] ** 2 for f in CURVED]
    columns += [(z[:, FEATURES.index(a)] * z[:, FEATURES.index(b)])[:, None]
                for a, b in INTERACTIONS]
    return np.column_stack(columns)


def predict(x, keep, train, test, nonlinear, c):
    prep = nm.fit_prepare(x[train])
    ztr, zte = nm.prepare(prep, x[train]), nm.prepare(prep, x[test])
    if nonlinear:
        # Standardize the new terms too, using training rows only.
        xtr, xte = augment(ztr), augment(zte)
        prep2 = nm.fit_prepare(xtr)
        ztr, zte = nm.prepare(prep2, xtr), nm.prepare(prep2, xte)
    return np.column_stack([nm.predict_logistic(nm.fit_logistic(ztr, keep[train, b], c), zte)
                            for b in range(40)])


def score(y, p0, q):
    labels = np.repeat(np.where(q >= 0.5, p0[:, None], 3 - p0[:, None]), 25, axis=1)
    f1 = []
    for team in (1, 2):
        tp = np.count_nonzero((y == team) & (labels == team))
        fp = np.count_nonzero((y != team) & (labels == team))
        fn = np.count_nonzero((y == team) & (labels != team))
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    actual_sw = np.count_nonzero(np.diff(y, axis=1), axis=1)
    predicted_sw = np.count_nonzero(np.diff(labels, axis=1), axis=1)
    return np.mean(f1), np.mean(np.abs(actual_sw - predicted_sw)), np.mean(predicted_sw), np.mean(actual_sw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, default=ROOT / "outputs" / "windows")
    parser.add_argument("--C", type=float, default=0.01, help="L2 logistic C for both models (default: final model's C)")
    args = parser.parse_args()
    if args.C <= 0:
        parser.error("--C must be positive")
    try:
        x, y, p0, match = load_windows(args.windows)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    keep = ((y.reshape(-1, 40, 25) == p0[:, None, None]).mean(axis=2) > 0.5).astype(float)
    predictions = {name: np.empty((len(x), 40)) for name in ("linear", "nonlinear")}
    for m in MATCHES:
        train, test = match != m, match == m
        for name in predictions:
            predictions[name][test] = predict(x, keep, train, test, name == "nonlinear", args.C)
    print("Held-out match evaluation; F1 higher is better, switch MAE lower is better")
    print("model / match             macro F1   switch MAE   predicted   actual switches/window")
    for name, q in predictions.items():
        for m in ("pooled",) + MATCHES:
            rows = np.ones(len(x), bool) if m == "pooled" else match == m
            f1, mae, predicted, actual = score(y[rows], p0[rows], q[rows])
            print(f"{name + ' / ' + m:25s} {f1:8.3f} {mae:12.2f} {predicted:11.2f} {actual:11.2f}")
    f1, _, _, actual = score(y, p0, np.ones((len(x), 40)))
    print(f"{'persistence / pooled':25s} {f1:8.3f} {actual:12.2f} {0.0:11.2f} {actual:11.2f}")
    print("Interpretation: a nonlinear gain on held-out matches supports missing curvature/interactions; "
          "it does not prove that the relationship is nonlinear or that switch timing is predictable.")


if __name__ == "__main__":
    main()
