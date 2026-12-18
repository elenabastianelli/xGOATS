"""Rebuild PR4's Task 1 weights (task1_two_step.npz) from the 6 released matches.

Run from final_team_tech/ (Elena's v4 harness, Python 3.11 + numpy), after the usual feature builds:
    python harness/build_t1_extra.py
    python harness/build_two_step_features.py
    python harness/build_football_features.py
    python flavio_submission/PR4_C0001_count115/train_pr4.py

It trains Mila's pca_role_noload_plus variant (PCA(6) of rest features + role + pass shares, no load, no momentum)
on all 6 matches with a fixed logistic regularisation C = 0.001 instead of the default grid, then fits the
tempo-based change count (part B) as usual. The x1.15 on the change count is applied at prediction time
(COUNT_SCALE in forecast_model.py), not here."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "submission")]
import train_two_step as tt  # noqa: E402

C = 0.001
VARIANT = "pca_role_noload_plus"
rows = np.ones(len(tt.MATCH), bool)
w = tt.fit_part_b(rows, tt.fit_part_a(rows, tt.VARIANTS[VARIANT], C))
w["variant"] = VARIANT
w["trained_on"] = np.array(sorted(set(tt.MATCH)))
out = HERE / "task1_two_step.npz"
np.savez(out, **w)
print("saved", out, "C =", C, "variant =", VARIANT)
