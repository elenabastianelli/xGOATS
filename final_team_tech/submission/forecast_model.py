"""Task 1 (final, 10 Dec; load as the first columns): direct logistic regression, one per second (40). Variables: load first
(effort40 of the team on the ball and of the defending team), the other 16 TT2 variables + 3 lagged variables (pressure, ball progress and control: now minus 3 s ago), all from the history up to the
cutoff. Probability >= 0.5 -> the team on the ball at the cutoff keeps that second; each second repeated for 25
frames. Weights: final_weights.npz (harness/train_final.py)."""
from pathlib import Path
import numpy as np
from tt2_features import cutoff_features, lagged_features, logistic_predict


class ForecastModel:
    def __init__(self, submission_dir):
        with np.load(Path(submission_dir) / "final_weights.npz", allow_pickle=False) as w:
            self.w = {k: w[k] for k in w.files}

    def predict(self, tracking):
        f = cutoff_features(tracking)
        values = {**f, **lagged_features(f, tracking)}
        keep = logistic_predict(self.w, "task1", values) >= float(self.w["task1_threshold"])
        p0 = int(f["p0"])
        labels = np.where(keep, p0, 3 - p0)
        return np.repeat(labels, 25).astype(np.int64)
