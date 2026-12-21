"""
Code review (10 Dec), required: load ablation on the PROPOSED Task 1 model.

Model: direct logistic regression (one per second; "team on the ball keeps the majority of the second"), threshold 0.5,
with the 3 lagged variables (pressure change, ball progress, control change over 3 s). Fitted twice, same windows,
same folds (each match left out once), same penalty choice on the training matches:
  WITH load     = the 18 TT2 variables (incl. effort_P, effort_D) + 3 lagged variables
  WITHOUT load  = the 16 TT2 variables without effort_P / effort_D + 3 lagged variables
Decision rule (fixed before running): keep load only if it helps in most of the 6 matches without clearly worsening
the other official metric; if the difference is tiny or mixed, drop it (equal results -> simpler model).
Run from the repository root (environment xgoats-codabench):  python experiments/task1_load_check.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import task1_initial_ideas as p2  # noqa: E402
import evaluation_harness as hs  # noqa: E402

LAGS = ["pressure_change_3s", "ball_progress_3s", "control_change_3s"]
LOAD = ["effort_P", "effort_D"]
SETS = {"WITH load": hs.T1_VARS + LAGS, "WITHOUT load": [v for v in hs.T1_VARS if v not in LOAD] + LAGS}

labels = {}
for name, vars_ in SETS.items():
    p2.X = np.column_stack([hs.col(p2.D, f) for f in vars_])
    direct = p2.nested(p2.direct_fit, p2.direct_pred, lambda va, p: p2.logloss(p2.KEEP_MAJ[va], p), [0.01, 0.1, 1.0])
    labels[name] = p2.assemble(direct, p2.rule_threshold, None, (0.5, 0.0))[0]
    print(name, "done", flush=True)

res = {n: {"macro_f1": p2.f1(p2.Y, l), "switch_mae": p2.smae(p2.Y, l), "criterion": p2.balanced(p2.Y, l, p2.P0),
           "by_match": {m: {"macro_f1": p2.f1(p2.Y[p2.MATCH == m], l[p2.MATCH == m]),
                            "switch_mae": p2.smae(p2.Y[p2.MATCH == m], l[p2.MATCH == m])} for m in p2.MATCHES}}
       for n, l in labels.items()}
diff = p2.paired(labels["WITH load"], labels["WITHOUT load"])          # WITH minus WITHOUT, per match
out = ROOT / "outputs" / "phase2"; out.mkdir(parents=True, exist_ok=True)
(out / "task1_load_final.json").write_text(json.dumps({"results": res, "with_minus_without": diff}, indent=1))
for n, r in res.items():
    print(f"{n:14s} macro F1 {r['macro_f1']:.4f}   switch MAE {r['switch_mae']:.3f}   criterion {r['criterion']:.3f}")
print("WITH minus WITHOUT, per match:", json.dumps(diff))
for m in p2.MATCHES:
    a, b = res["WITH load"]["by_match"][m], res["WITHOUT load"]["by_match"][m]
    print(f"  {m}: F1 {a['macro_f1'] - b['macro_f1']:+.4f}   switch MAE {a['switch_mae'] - b['switch_mae']:+.3f}")
