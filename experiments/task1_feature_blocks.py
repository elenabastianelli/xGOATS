"""
Project plan, phase 2, Task 1, idea D and the feature-engineering block (team feature-engineering plan).
Both blocks were defined before testing (3 variables each):
  D  (lagged variables)        pressure change, ball progress, control change: now minus 3 s ago
  FE (feature engineering)     pressure change (3 s), opponent closing speed (1 s), numerical superiority within 10 m
Each block is added to three models and compared with the SAME model without the block, match by match:
  Ridge, threshold 0.5 (starting model) · A. tuned Ridge · C. direct logistic regression, 0.5
Same harness as task1_initial_ideas.py (official windows, each match left out once, choices on the training matches only).
Run from the repository root (environment xgoats-codabench):  python experiments/task1_feature_blocks.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import task1_initial_ideas as p2  # noqa: E402
import evaluation_harness as hs  # noqa: E402

BLOCKS = {"none": [],
          "D (lagged)": ["pressure_change_3s", "ball_progress_3s", "control_change_3s"],
          "FE (feature engineering)": ["pressure_change_3s", "opponent_closing_speed", "numerical_superiority_10m"]}
TH_GRID = [(round(t, 2), m) for t in np.arange(0.30, 0.701, 0.02) for m in (0.0, 0.02, 0.05, 0.10, 0.15)]
D = p2.D
labels = {}
for block, extra in BLOCKS.items():
    p2.X = np.column_stack([hs.col(D, f) for f in hs.T1_VARS + extra])
    ridge = p2.nested(p2.ridge_fit, p2.ridge_pred, lambda va, p: float(np.mean((p - p2.K[va]) ** 2)), hs.ALPHAS)
    labels[(block, "Ridge, 0.5")] = p2.assemble(ridge, p2.rule_threshold, None, (0.5, 0.0))[0]
    labels[(block, "A. tuned Ridge")] = p2.assemble(ridge, p2.rule_threshold, TH_GRID, (0.5, 0.0))[0]
    direct = p2.nested(p2.direct_fit, p2.direct_pred, lambda va, p: p2.logloss(p2.KEEP_MAJ[va], p), [0.01, 0.1, 1.0])
    labels[(block, "C. direct logistic, 0.5")] = p2.assemble(direct, p2.rule_threshold, None, (0.5, 0.0))[0]
    print(block, "done", flush=True)

rows = []
for (block, model), lab in labels.items():
    r = {"block": block, "model": model, "macro_f1": p2.f1(p2.Y, lab), "switch_mae": p2.smae(p2.Y, lab),
         "criterion": p2.balanced(p2.Y, lab, p2.P0)}
    if block != "none":
        r.update(p2.paired(lab, labels[("none", model)]))
    rows.append(r)
out = ROOT / "outputs" / "phase2"; out.mkdir(parents=True, exist_ok=True)
(out / "task1_blocks.json").write_text(json.dumps(rows, indent=1))
print(f"{'block':26s} {'model':26s} {'F1':>6s} {'MAE':>5s} {'crit':>6s} | vs same model without block: F1 mean/worst/better · MAE mean/worst/better")
for r in rows:
    s = (f"{r['F1 diff mean']:+.4f}/{r['F1 worst match']:+.4f}/{r['F1 better in']}  "
         f"{r['MAE diff mean']:+.2f}/{r['MAE worst match']:+.2f}/{r['MAE better in']}") if "F1 diff mean" in r else ""
    print(f"{r['block']:26s} {r['model']:26s} {r['macro_f1']:.3f} {r['switch_mae']:5.2f} {r['criterion']:6.3f} | {s}")
