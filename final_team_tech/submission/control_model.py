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
        blocks = start + np.concatenate([_p0[:10], _p1[10:]])
        home = np.clip(interpolate_blocks(blocks, start), 0, 1)
        _f = np.arange(len(home))
        home = start + (home - start) * np.interp(_f, [0, 250, 500, 750, 999], [0.9, 0.6, 0.75, 0.8, 0.8])
        _a = np.interp(_f, [0, 250, 999], [0.0, 0.0, 0.3])
        home = np.clip((1 - _a) * home + _a * 0.5, 0, 1)
        return np.column_stack([home, 1 - home])
