"""Task 2 (final, 10 Dec, load kept; base changed 13 Dec): Ridge on the change of the home Voronoi share in each of the
40 seconds, all TT2 variables WITH load (load = the first columns; TT2 step S5), home view. 13 Dec: the forecast starts
from the kit's EXACT control at the cutoff (tracking["control"], the same Voronoi as the target) instead of our 1-m grid
Voronoi at 5 Hz (harness/phase9_task2_control_level.py: 0-10 s 3.94 -> 3.87, better in 6 of 6 matches). The 40
forecasts (1-s averages) are placed at the middle of each second and joined by straight lines from the exact control at
the cutoff (smooth output), clipped to [0, 1]; Away = 1 - Home. 14 Dec: the load is the Savitzky-Golay effort
(tt2_features.effort_at_cutoff); each match left out, 0-40 s MAE 8.52 -> 8.37 (better in 5 of 6). v4 (14 Dec, idea
from Flavio's branch): one more variable, tempo_5min = possession changes per minute of play over the last 5 minutes
(two_step.tempo); each match left out, 0-40 s MAE 8.37 -> 8.16 (better in 4 of 6; 0-10 s better in 6 of 6).
Weights: final_weights.npz (harness/train_final.py)."""
from pathlib import Path
import numpy as np
from t2_extra import extra_clues
from tt2_features import cutoff_features, interpolate_blocks, ridge_predict, task2_row
from two_step import TEMPO5_FRAMES, tempo


class ControlModel:
    def __init__(self, submission_dir):
        with np.load(Path(submission_dir) / "final_weights.npz", allow_pickle=False) as w:
            self.w = {k: w[k] for k in w.files}
        self.centre = dict(zip(self.w["task2_centre_names"].tolist(), self.w["task2_centre_values"].tolist()))

    def predict(self, tracking):
        f = cutoff_features(tracking)
        now = f["control_home_now"]                            # mean of the last second (as in training)
        if not np.isfinite(now):
            now = float(np.asarray(tracking["control"])[-1, 0])
        start = float(np.asarray(tracking["control"])[-1, 0])  # exact control at the cutoff (start of the line)
        if not np.isfinite(start):
            start = now
        # base = exact control at the cutoff (13 Dec); effort_home/away included
        row = task2_row(f, self.centre, base=start)
        row["tempo_5min"] = tempo(tracking, TEMPO5_FRAMES)                   # v4
        row.update(extra_clues(tracking))                                    # 18 Dec
        _p0 = ridge_predict(self.w, "task2", row)                           # no effort: first 10 s
        _p1 = ridge_predict(self.w, "task2b", row)                          # with effort: 10-40 s
        _p2 = ridge_predict(self.w, "task2c", row)
        _d = np.concatenate([_p0[:10], _p1[10:30], _p2[30:]])
        _mv = [row.get(f"mv{t}", np.nan) for t in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30)]
        if np.all(np.isfinite(_mv)):                                         # 19 Dec: 20% learned-movement forecast, 0-30 s only (0.5 / 0.4 / 0.1 for 0-10 / 10-20 / 20-30 s)
            _pr = np.interp(np.arange(40) + 0.5, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30], [0.0] + list(_mv))
            _mw = np.r_[np.full(10, 0.5), np.full(10, 0.4), np.full(10, 0.1)]
            _d[:30] = (1 - _mw) * _d[:30] + _mw * _pr[:30]
        blocks = start + _d
        home = np.clip(interpolate_blocks(blocks, start), 0, 1)
        _f = np.arange(len(home))
        home = start + (home - start) * np.interp(_f, [0, 125, 249, 250, 500, 749, 750, 999], [1.0, 1.0, 0.8, 0.9, 0.9, 0.9, 1.0, 1.0])
        _a = np.interp(_f, [0, 250, 749, 999], [0.0, 0.0, 0.2 * 499 / 749, 0.4])   # 19 Dec: stronger pull to own average in 30-40 s only
        _own = start + row.get("call", 0.0) if np.isfinite(row.get("call", np.nan)) else 0.5   # 19 Dec: match's own average control
        _own = float(np.clip(_own, 0, 1))
        home = np.clip((1 - _a) * home + _a * _own, 0, 1)
        return np.column_stack([home, 1 - home])
