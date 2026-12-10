"""Task 2: team_tech2.py final Ridge -> change of the home Voronoi share in 40 one-second blocks, added to the
current share (mean of the last second), clipped to [0, 1], each block repeated for 25 frames; Away = 1 - Home."""
from pathlib import Path
import numpy as np
from tt2_features import cutoff_features, ridge_predict, task2_row


class ControlModel:
    def __init__(self, submission_dir):
        with np.load(Path(submission_dir) / "tt2_weights.npz", allow_pickle=False) as w:
            self.w = {k: w[k] for k in w.files}
        self.centre = dict(zip(self.w["task2_centre_names"].tolist(), self.w["task2_centre_values"].tolist()))

    def predict(self, tracking):
        f = cutoff_features(tracking)
        now = f["control_home_now"]
        if not np.isfinite(now):
            now = float(np.asarray(tracking["control"])[-1, 0])
        home = np.clip(now + ridge_predict(self.w, "task2", task2_row(f, self.centre)), 0, 1)
        home = np.repeat(home, 25)
        return np.column_stack([home, 1 - home])
