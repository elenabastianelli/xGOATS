"""Task 1: team_tech2.py final Ridge (all 18 features) -> share kept by the team on the ball in 40 one-second
blocks -> >= 0.5 keeps it -> each label repeated for 25 frames (team_tech2.py labels_from_keep)."""
from pathlib import Path
import numpy as np
from tt2_features import cutoff_features, ridge_predict


class ForecastModel:
    def __init__(self, submission_dir):
        with np.load(Path(submission_dir) / "tt2_weights.npz", allow_pickle=False) as w:
            self.w = {k: w[k] for k in w.files}

    def predict(self, tracking):
        f = cutoff_features(tracking)
        share = np.clip(ridge_predict(self.w, "task1", f), 0, 1)
        p0 = f["p0"]
        labels = np.where(share >= 0.5, p0, 3 - p0)
        return np.repeat(labels, 25).astype(np.int64)
