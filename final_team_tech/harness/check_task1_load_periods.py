"""Compare Task 1 load lookback periods on the final logistic model.

Run from the repository root with the project Python environment:
    python final_team_tech/harness/check_task1_load_periods.py

The official converted match data and outputs/windows/*.npz must exist. Cached
load values are written to outputs/windows_load_periods/. Only effort_P and
effort_D change; all other final-model features and the 0.5 rule stay fixed.
Each outer test match is untouched while C is selected on the other five
matches by inner leave-one-match-out log loss. The lookback itself is also
selected within those inner folds for the nested-selected result.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "submission"))
from paths import CODABENCH_DIR  # noqa: E402
from phase8_features import mean_or_nan, player_effort  # noqa: E402
from check_task1_nonlinearity import FEATURES, MATCHES, load_windows, score  # noqa: E402
import npmodels as nm  # noqa: E402

PERIODS = (5, 10, 15, 20, 30, 40)
CS = (0.01, 0.1, 1.0)
KINDS = ("no_load",) + tuple(f"{seconds}s" for seconds in PERIODS)


def build_load_cache(folder, windows):
    folder.mkdir(parents=True, exist_ok=True)
    max_difference = 0.0
    for match in MATCHES:
        target = folder / f"{match}.npz"
        with np.load(windows / f"{match}.npz", allow_pickle=False) as w:
            ids = w["ids"].astype(str)
            p0 = w["p0"]
            original = w["features"]
            names = list(w["feature_names"].astype(str))
            expected = original[:, [names.index("effort_P"), names.index("effort_D")]]
        if target.is_file():
            with np.load(target, allow_pickle=False) as cached:
                values = cached["values"]
                if (not np.array_equal(ids, cached["ids"]) or
                        not np.array_equal(cached["periods"], PERIODS)):
                    raise ValueError(f"Stale load cache: {target}; rerun with --rebuild")
        else:
            man = json.loads((CODABENCH_DIR / match / "manifest.json").read_text())
            id_to_row = {sample_id: i for i, sample_id in enumerate(ids)}
            values = np.full((len(ids), len(PERIODS), 2), np.nan)
            for half in man["halves"]:
                with np.load(CODABENCH_DIR / match / f"{half}.npz", allow_pickle=False) as data:
                    xy = (data["home"], data["away"])
                for window in (v for v in man["windows"]["task1"] if v["half"] == half):
                    row = id_to_row[window["id"]]
                    c = int(window["cutoff_index"])
                    team_order = (0, 1) if p0[row] == 1 else (1, 0)
                    for j, seconds in enumerate(PERIODS):
                        for k, team in enumerate(team_order):
                            values[row, j, k] = mean_or_nan(player_effort(xy[team], c, seconds * 25))
            if not np.isfinite(values[:, :, :]).all():
                raise ValueError(f"Missing or non-finite load value in {match}")
            np.savez_compressed(target, ids=ids, periods=np.array(PERIODS), values=values)
        difference = float(np.max(np.abs(values[:, PERIODS.index(40)] - expected)))
        max_difference = max(max_difference, difference)
        if not np.allclose(values[:, PERIODS.index(40)], expected, atol=1e-8, rtol=0):
            raise ValueError(f"40-second values do not reproduce the original features in {match}: max diff {difference}")
        print(f"{match}: {len(ids)} windows; 40-second check max difference {difference:.2g}", flush=True)
    return max_difference


def logistic_prediction(x, keep, train, test, c):
    prep = nm.fit_prepare(x[train])
    ztrain, ztest = nm.prepare(prep, x[train]), nm.prepare(prep, x[test])
    return np.column_stack([nm.predict_logistic(nm.fit_logistic(ztrain, keep[train, second], c), ztest)
                            for second in range(40)])


def logloss(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def outer_fit(x, keep, match, heldout):
    pool = match != heldout
    losses = {}
    for c in CS:
        losses[c] = float(np.mean([
            logloss(keep[match == validation],
                    logistic_prediction(x, keep, pool & (match != validation), match == validation, c))
            for validation in MATCHES if validation != heldout
        ]))
    best = min(CS, key=losses.get)
    return logistic_prediction(x, keep, pool, ~pool, best), best, losses


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--windows", type=Path, default=ROOT / "outputs" / "windows")
    ap.add_argument("--cache", type=Path, default=ROOT / "outputs" / "windows_load_periods")
    ap.add_argument("--output", type=Path, default=ROOT / "outputs" / "task1_load_periods.json")
    ap.add_argument("--rebuild", action="store_true", help="Recompute the cached load values")
    args = ap.parse_args()
    if args.rebuild:
        for match in MATCHES:
            (args.cache / f"{match}.npz").unlink(missing_ok=True)
    difference = build_load_cache(args.cache, args.windows)
    x, y, p0, match = load_windows(args.windows)
    keep = ((y.reshape(-1, 40, 25) == p0[:, None, None]).mean(axis=2) > 0.5).astype(float)
    loads = np.concatenate([np.load(args.cache / f"{m}.npz")["values"] for m in MATCHES])
    designs = {"no_load": x[:, 2:]}
    for j, seconds in enumerate(PERIODS):
        variant = x.copy()
        variant[:, :2] = loads[:, j, :]
        designs[f"{seconds}s"] = variant
    predictions = {name: np.empty_like(keep) for name in (*KINDS, "nested_selected")}
    choices = {}
    for heldout in MATCHES:
        rows = match == heldout
        choices[heldout] = {}
        for name in KINDS:
            q, c, loss = outer_fit(designs[name], keep, match, heldout)
            predictions[name][rows] = q
            choices[heldout][name] = {"C": c, "inner_logloss": {str(k): v for k, v in loss.items()}}
        chosen = min((name for name in KINDS if name != "no_load"),
                     key=lambda name: choices[heldout][name]["inner_logloss"][str(choices[heldout][name]["C"])])
        choices[heldout]["selected_period"] = chosen
        predictions["nested_selected"][rows] = predictions[chosen][rows]
        print(f"held out {heldout}: selected {chosen}", flush=True)
    metrics = {}
    for name, q in predictions.items():
        metrics[name] = {}
        for heldout in ("pooled",) + MATCHES:
            rows = np.ones(len(x), bool) if heldout == "pooled" else match == heldout
            f1, mae, predicted, actual = score(y[rows], p0[rows], q[rows])
            metrics[name][heldout] = {"macro_f1": float(f1), "switch_mae": float(mae),
                                      "predicted_switches": float(predicted),
                                      "actual_switches": float(actual),
                                      "logloss": logloss(keep[rows], q[rows])}
    result = {"periods_seconds": PERIODS, "n_windows": len(x), "n_matches": len(MATCHES),
              "max_40s_reproduction_difference": difference, "choices": choices, "metrics": metrics}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print("\nPooled held-out results; higher F1 and lower switch MAE/logloss are better:")
    for name in predictions:
        m = metrics[name]["pooled"]
        print(f"{name:16s} F1 {m['macro_f1']:.3f}  switch MAE {m['switch_mae']:.2f}  "
              f"predicted switches {m['predicted_switches']:.2f}  logloss {m['logloss']:.3f}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
