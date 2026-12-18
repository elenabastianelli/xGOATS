"""PR4 - Task 1 forecast (Day 1 Codabench: F1 0.5745, switch MAE 1.7566).

Base: Mila's pca_role_noload_plus model (13 Dec: PCA of rest features + role + pass shares, no load, no momentum),
retrained on all 6 matches with logistic regularisation C = 0.001 (weights in task1_two_step.npz).
Change count = round(1.15 x Elena's tempo-based count); decoding with Elena's hybrid decoder.
No share blend (BLEND_MAX = 0). The optional parts below (4 extra clues in task1_extra4.npz, two-part model in
task1_twopart.npz) are switched OFF (USE_EXTRA4 = USE_TWOPART = False); their files are loaded but not used.
See README.md for how the settings were chosen."""
from pathlib import Path
import numpy as np
from tt2_features import cutoff_features, lagged_features
from t1_extra_features import extra_features
from t1_football_features import pass_shares
import two_step as ts
from newfeat import features as nf_features

BLEND_MAX = 0.0
POWER = 0.0
COUNT_SCALE = 1.15
USE_EXTRA4 = False
USE_TWOPART = False
FPS = 25


def share_half(tracking, p0, last_frames=None):
    poss = np.asarray(tracking["possession"])
    ok = np.asarray(tracking["active"], bool) & (poss > 0)
    if last_frames is not None:
        poss, ok = poss[-last_frames:], ok[-last_frames:]
    if ok.sum() < 30 * FPS:
        return np.nan
    return float(np.mean(poss[ok] == int(p0)))


def share_mix(tracking, p0):
    s = share_half(tracking, p0)
    s10 = share_half(tracking, p0, 10 * 60 * FPS)
    if np.isfinite(s) and np.isfinite(s10):
        return 0.5 * s + 0.5 * s10
    return s


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class ForecastModel:
    def __init__(self, submission_dir):
        with np.load(Path(submission_dir) / "task1_two_step.npz", allow_pickle=False) as w:
            self.w = {k: w[k] for k in w.files}
        self.names = ts.names_of(self.w)
        with np.load(Path(submission_dir) / "task1_extra4.npz", allow_pickle=False) as e:
            self.e = {k: e[k] for k in e.files}
        with np.load(Path(submission_dir) / "task1_twopart.npz", allow_pickle=False) as t:
            self.t = {k: t[k] for k in t.files}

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
        Z = ts.design(raw, self.w)
        q = ts.probabilities(Z, self.w)[0]
        if USE_EXTRA4:
            nf = nf_features(tracking, p0)
            extra = {"reach_margin_path": values.get("reach_margin_path", np.nan), "nf_ev_unsucc_P_5min": nf.get("ev_unsucc_P_5min", np.nan),
                     "switches_40s": values.get("switches_40s", np.nan), "d_behind_ball": values.get("d_behind_ball", np.nan)}
            e = self.e
            x = np.array([float(extra[str(n)]) for n in e["names"]], dtype=float)
            x = np.where(np.isfinite(x), x, e["median"])
            x = (np.clip(x, e["lo"], e["hi"]) - e["mean"]) / e["scale"]
            q = 1.0 / (1.0 + np.exp(-(e["coef"] @ np.concatenate([Z[0], x]) + e["intercept"])))
        if USE_TWOPART:
            q = 1.0 / (1.0 + np.exp(-0.5 * (_logit(q) + _logit(self._twopart(Z[0])))))
        if BLEND_MAX > 0:
            s = share_mix(tracking, p0)
            if np.isfinite(s):
                a = BLEND_MAX * (np.arange(40) / 39.0) ** POWER
                q = (1 - a) * q + a * s
        n = ts.n_changes(ts.tempo(tracking), self.w)
        n = int(np.clip(np.rint(COUNT_SCALE * n), 0, 39))
        keep = ts.decode_hybrid(q, n)
        return ts.frame_labels(keep[None], [p0])[0]

    def _twopart(self, z):
        t = self.t
        kb = int(t["kb"])
        wh, wr = t["wh"], t["wr"]
        h = 1.0 / (1.0 + np.exp(-(t["B"] @ wh[:5] + z @ wh[5:])))
        S = np.cumprod(1 - h)
        f = h * np.concatenate([[1.0], S[:-1]])
        rg = 1.0 / (1.0 + np.exp(-(t["Blg"] @ wr[:kb] + z @ wr[kb:])))
        out = S.copy()
        for b in range(40):
            for k in range(b):
                out[b] += f[k] * rg[b - k - 1]
        return out
