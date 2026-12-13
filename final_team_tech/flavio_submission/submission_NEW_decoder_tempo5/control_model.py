"""Task 2 (final, 10 Dec, load kept): Ridge on the change of the home Voronoi share in each of the 40 seconds, all
TT2 variables WITH load (load = the first columns; TT2 step S5), home view. The 40 forecasts (1-s averages) are
placed at the middle of each second and joined by straight lines from the current control at the cutoff (smooth output), clipped to [0, 1];
Away = 1 - Home. Weights: final_weights.npz (harness/train_final.py)."""
from pathlib import Path
import numpy as np
from tt2_features import cutoff_features, interpolate_blocks, ridge_predict, task2_row

TEMPO5_FRAMES = 5 * 60 * 25


def tempo_5min(tracking):
    # possession changes per minute of play over the last 5 minutes (NaN if less than 0.5 min of play)
    poss = np.asarray(tracking["possession"])[-TEMPO5_FRAMES:]
    ok = np.asarray(tracking["active"], bool)[-TEMPO5_FRAMES:] & (poss > 0)
    minutes = ok.sum() / 25 / 60
    if minutes < 0.5:
        return np.nan
    both = ok[1:] & ok[:-1]
    return float(np.sum((poss[1:] != poss[:-1]) & both) / minutes)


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
        row = task2_row(f, self.centre)
        row["tempo_5min"] = tempo_5min(tracking)
        blocks = now + ridge_predict(self.w, "task2", row)   # effort_home/away and tempo_5min included
        home = np.clip(interpolate_blocks(blocks, start), 0, 1)
        return np.column_stack([home, 1 - home])
