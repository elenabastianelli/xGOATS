"""Task 2 (final, 10 Dec, load kept; base changed 13 Dec): Ridge on the change of the home Voronoi share in each of the
40 seconds, all TT2 variables WITH load (load = the first columns; TT2 step S5), home view. 13 Dec: the forecast starts
from the kit's EXACT control at the cutoff (tracking["control"], the same Voronoi as the target) instead of our 1-m grid
Voronoi at 5 Hz (harness/phase9_task2_control_level.py: 0-10 s 3.94 -> 3.87, better in 6 of 6 matches). The 40
forecasts (1-s averages) are placed at the middle of each second and joined by straight lines from the exact control at
the cutoff (smooth output), clipped to [0, 1]; Away = 1 - Home. 14 Dec: the load is the Savitzky-Golay effort
(tt2_features.effort_at_cutoff); each match left out, 0-40 s MAE 8.52 -> 8.37 (better in 5 of 6). v4 (14 Dec, idea
from Flavio's branch): one more variable, tempo_5min = possession changes per minute of play over the last 5 minutes
(two_step.tempo); each match left out, 0-40 s MAE 8.37 -> 8.16 (better in 4 of 6; 0-10 s better in 6 of 6).
18 Dec: + who reaches the ball's path first (reach_margin_path, t1_extra_features; round 2 T2): each match
left out, mean of the 6 match MAEs 8.244 -> 8.213 (better in 5 of 6). Weights: final_weights.npz
(scripts_2026-12-18/t2_build_reach_weights.py)."""
from pathlib import Path
import numpy as np
from tt2_features import cutoff_features, interpolate_blocks, ridge_predict, task2_row
from two_step import TEMPO5_FRAMES, tempo
from t1_extra_features import extra_features  # 18 Dec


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
        f["reach_margin_path"] = extra_features(tracking, int(f["p0"]), f["time_since_switch"])["reach_margin_path"]  # 18 Dec: T2
        row = task2_row(f, self.centre, base=start)
        row["tempo_5min"] = tempo(tracking, TEMPO5_FRAMES)                   # v4
        blocks = start + ridge_predict(self.w, "task2", row)
        home = np.clip(interpolate_blocks(blocks, start), 0, 1)
        return np.column_stack([home, 1 - home])
