"""Compare load lookbacks for the previously tuned forest and XGBoost models.

Run check_task1_load_periods.py and audit_task1_models.py first. This focused
comparison keeps each outer fold's 40-second-selected tree hyperparameters and
the 0.5 threshold fixed, changing only effort_P and effort_D. It therefore
tests sensitivity to the lookback, not a fully retuned tree pipeline for each
lookback. A nested result chooses the period by inner match-level log loss.
Requires XGBoost and, on macOS, libomp.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_task1_models import logloss, predict
from check_task1_nonlinearity import MATCHES, ROOT, load_windows, score
from check_task1_load_periods import PERIODS


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--windows", type=Path, default=ROOT / "outputs" / "windows")
    ap.add_argument("--cache", type=Path, default=ROOT / "outputs" / "windows_load_periods")
    ap.add_argument("--audit", type=Path, default=ROOT / "outputs" / "task1_model_audit.json")
    ap.add_argument("--output", type=Path, default=ROOT / "outputs" / "task1_tree_load_periods.json")
    args = ap.parse_args()
    x, y, p0, match = load_windows(args.windows)
    keep = ((y.reshape(-1, 40, 25) == p0[:, None, None]).mean(axis=2) > 0.5).astype(float)
    with args.audit.open() as stream:
        audit = json.load(stream)
    chunks = []
    for m in MATCHES:
        with np.load(args.cache / f"{m}.npz", allow_pickle=False) as data:
            if not np.array_equal(data["periods"], PERIODS):
                raise ValueError(f"Unexpected load periods for {m}")
            with np.load(args.windows / f"{m}.npz", allow_pickle=False) as windows:
                if not np.array_equal(data["ids"], windows["ids"]):
                    raise ValueError(f"Window alignment mismatch for {m}")
            chunks.append(data["values"])
    loads = np.concatenate(chunks)
    designs = {}
    for j, seconds in enumerate(PERIODS):
        variant = x.copy()
        variant[:, :2] = loads[:, j, :]
        designs[f"{seconds}s"] = variant
    predictions = {kind: {period: np.empty_like(keep) for period in designs}
                   for kind in ("forest", "xgboost")}
    nested = {kind: np.empty_like(keep) for kind in predictions}
    choices = {kind: {} for kind in predictions}
    for heldout in MATCHES:
        tr, te = match != heldout, match == heldout
        for kind in predictions:
            params = audit["selection"][heldout][kind]["best"]
            inner_losses = {}
            for period, variant in designs.items():
                predictions[kind][period][te] = predict(kind, params, variant[tr], keep[tr], variant[te])
                fold_losses = []
                for validation in MATCHES:
                    if validation == heldout:
                        continue
                    fit = tr & (match != validation)
                    val = match == validation
                    inner_q = predict(kind, params, variant[fit], keep[fit], variant[val])
                    fold_losses.append(logloss(keep[val], inner_q))
                inner_losses[period] = float(np.mean(fold_losses))
            chosen = min(inner_losses, key=inner_losses.get)
            nested[kind][te] = predictions[kind][chosen][te]
            choices[kind][heldout] = {"selected_period": chosen, "inner_logloss": inner_losses}
        print(f"finished held-out match {heldout}", flush=True)
    metrics = {}
    for kind, by_period in predictions.items():
        metrics[kind] = {}
        for period, q in by_period.items():
            metrics[kind][period] = {}
            for heldout in ("pooled",) + MATCHES:
                rows = np.ones(len(x), bool) if heldout == "pooled" else match == heldout
                f1, mae, predicted, actual = score(y[rows], p0[rows], q[rows])
                metrics[kind][period][heldout] = {
                    "macro_f1": float(f1), "switch_mae": float(mae),
                    "predicted_switches": float(predicted), "actual_switches": float(actual),
                    "logloss": logloss(keep[rows], q[rows])}
        metrics[kind]["nested_selected"] = {}
        for heldout in ("pooled",) + MATCHES:
            rows = np.ones(len(x), bool) if heldout == "pooled" else match == heldout
            f1, mae, predicted, actual = score(y[rows], p0[rows], nested[kind][rows])
            metrics[kind]["nested_selected"][heldout] = {
                "macro_f1": float(f1), "switch_mae": float(mae),
                "predicted_switches": float(predicted), "actual_switches": float(actual),
                "logloss": logloss(keep[rows], nested[kind][rows])}
        original = audit["metrics"][kind]["pooled"]
        reproduced = metrics[kind]["40s"]["pooled"]
        for field in ("macro_f1", "switch_mae", "predicted_switches", "logloss"):
            if not np.isclose(reproduced[field], original[field], atol=1e-10):
                raise ValueError(f"{kind} 40s result differs from the original audit: {field}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"periods_seconds": PERIODS, "metrics": metrics, "choices": choices,
                                       "note": "40s-selected hyperparameters held fixed across periods"}, indent=2))
    for kind, records in metrics.items():
        print(f"\n{kind} (held-out matches, threshold 0.5):")
        for period, by_match in records.items():
            q = by_match["pooled"]
            print(f"{period:4s} F1 {q['macro_f1']:.3f}  switch MAE {q['switch_mae']:.2f}  "
                  f"predicted switches {q['predicted_switches']:.2f}  logloss {q['logloss']:.3f}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
