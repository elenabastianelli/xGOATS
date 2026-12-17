"""Rebuild Y5's Task 1 weights (task1_two_step.npz) from the 6 released matches.

Run from final_team_tech/ (the team's v4 harness, Python 3.11 + numpy), after the usual feature builds:
    python harness/build_t1_extra.py
    python harness/build_two_step_features.py
    python harness/build_football_features.py
    python flavio_submission/Y5_K5_tempo5_count130/train_y5.py

Part A: the team's pca_role_noload_plus variant on all 6 matches with a fixed C = 0.001.
Part B: tempo_k = weighted median of (true changes / tempo) as in fit_part_b, but with the tempo of the last 5 minutes
(column tempo_5min of the window features). The x1.30 on the count and the 5-second smoothing are applied at prediction
time in forecast_model.py."""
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
names = [str(n) for n in tt.D["names"]]
t5 = tt.D["features"][:, names.index("tempo_5min")].astype(float)
ok = np.isfinite(t5) & (t5 > 0)
r, wt = tt.NSW[ok] / t5[ok], t5[ok]
o = np.argsort(r)
cw = np.cumsum(wt[o])
w["tempo_k"] = float(r[o][np.searchsorted(cw, cw[-1] / 2)])
w["tempo_median"] = float(np.nanmedian(t5))
w["tempo_window_minutes"] = 5.0
w["variant"] = VARIANT
w["trained_on"] = np.array(sorted(set(tt.MATCH)))
np.savez(HERE / "task1_two_step.npz", **w)
print("saved", HERE / "task1_two_step.npz", "C =", C, "tempo_k (5 min) =", round(w["tempo_k"], 4))
