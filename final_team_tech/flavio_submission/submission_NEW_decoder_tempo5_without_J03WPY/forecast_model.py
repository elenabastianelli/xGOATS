"""Task 1 (final, 12 Dec): two-step model (two_step.py). Part A, "where": 40 logistic regressions, one per second,
give the probability that the team on the ball at the cutoff keeps each second. Variables: load first (effort40 of the
team on the ball and of the defending team), then the first 6 principal components of the other 24 variables (game
state, zone, pressing, support, ball movement, change over the last 3 s, pass in flight), then the ball carrier's role.
Part B, "how many": N = round(k x possession changes per minute of play over the last 10 minutes). Part C: the keep/lose
sequence with exactly N changes that is right on the most seconds on average. All from the history up to the cutoff;
nothing is kept between calls. Weights: task1_two_step.npz (harness/train_two_step.py); the variant (PCA or not, load
or not, role or not) is written in that file."""
from pathlib import Path
import numpy as np
from tt2_features import cutoff_features, lagged_features
from t1_extra_features import extra_features
import two_step as ts


# Two settings added on top of the team's two-step model (chosen on the 6 released matches, leave-one-match-out):
LATE_SHRINK = 0.3   # later seconds of the 40 s are made more cautious: P(lose the ball) is scaled by 1 - 0.3 * (t/39)^2
COUNT_SCALE = 0.8   # predict 80 % of the changes that the tempo rule gives


class ForecastModel:
    def __init__(self, submission_dir):
        with np.load(Path(submission_dir) / "task1_two_step.npz", allow_pickle=False) as w:
            self.w = {k: w[k] for k in w.files}
        self.names = ts.names_of(self.w)

    def predict(self, tracking):
        f = cutoff_features(tracking)
        p0 = int(f["p0"])
        values = {**f, **lagged_features(f, tracking), **extra_features(tracking, p0, f["time_since_switch"]),
                  **ts.carrier_role(tracking, p0)}
        raw = {b: np.array([[values[n] for n in names]], dtype=float) for b, names in self.names.items()}
        q = ts.probabilities(ts.design(raw, self.w), self.w)
        t = np.arange(q.shape[1]) / (q.shape[1] - 1)
        q = 1.0 - (1.0 - q) * (1.0 - LATE_SHRINK * t ** 2)[None, :]
        n = int(np.clip(np.rint(COUNT_SCALE * ts.n_changes(ts.tempo(tracking), self.w)), 0, 39))
        keep = ts.decode(q, [n])
        return ts.frame_labels(keep, [p0])[0]
