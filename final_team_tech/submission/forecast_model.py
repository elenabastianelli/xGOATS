"""Task 1 (final, 12 Dec; 14 Dec: hybrid decoding, "_plus" variables, smoothed load): two-step model (two_step.py).
Part A, "where": 40 logistic regressions, one per second, give the probability that the team on the ball at the
cutoff keeps each second. Variables: load first (effort over the last 40 s of the team on the ball and of the
defending team, from Savitzky-Golay smoothed positions since 14 Dec), then the first 6 principal components of the other 24 variables (game
state, zone, pressing, support, ball movement, change over the last 3 s, pass in flight), then the ball carrier's role.
Part B, "how many": N = round(k x possession changes per minute of play over the last 10 minutes). Part C (14 Dec,
two_step.decode_hybrid): the first change where the probability of keeping first drops below 0.5, then the keep/lose
sequence with the other N - 1 changes that is right on the most seconds on average. All from the history up to the cutoff;
nothing is kept between calls. Weights: task1_two_step.npz (harness/train_two_step.py); the variant (PCA or not, load
or not, role or not, the 4 "plus" variables or not) is written in that file. Plus variants (13 Dec): long and short
pass share of the team on the ball (t1_football_features.pass_shares) and the players behind / ahead of the ball
(t1_extra_features, block E), as 4 more columns of part A. v4 (14 Dec): the momentum of the match (two_step.momentum:
where the ball has been over the last 10 minutes, seen by the team on the ball) as 2 more columns, after the role."""
from pathlib import Path
import numpy as np
from tt2_features import cutoff_features, lagged_features
from t1_extra_features import extra_features
from t1_football_features import pass_shares
import two_step as ts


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
        if "plus" in self.names:
            values.update(pass_shares(tracking, p0))
        if "momentum" in self.names:
            values.update(ts.momentum(tracking, p0))
        raw = {b: np.array([[values[n] for n in names]], dtype=float) for b, names in self.names.items()}
        q = ts.probabilities(ts.design(raw, self.w), self.w)
        keep = ts.decode_hybrid(q[0], ts.n_changes(ts.tempo(tracking), self.w))
        return ts.frame_labels(keep[None], [p0])[0]
