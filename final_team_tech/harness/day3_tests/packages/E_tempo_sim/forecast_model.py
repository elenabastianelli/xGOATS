"""P1: Mila base with stronger regularisation C=0.003.

Built on Mila's pca_role_noload_plus base (13 Dec, no load, no momentum), weights task1_two_step.npz trained on all 6 matches.
Optional parts: share blend (BLEND_MAX, POWER), change count scale (COUNT_SCALE), 4 extra clues (task1_extra4.npz), two-part model
(task1_twopart.npz); decoding with Elena's hybrid decoder."""
from pathlib import Path
import numpy as np
from tt2_features import cutoff_features, lagged_features
from t1_extra_features import extra_features
from t1_football_features import pass_shares
import two_step as ts
from newfeat import features as nf_features

BLEND_MAX = 0.0
POWER = 0.0
COUNT_SCALE = 1.0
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
        # tempo-similarity bank (19 Dec): one model per tempo centre, trained with weights exp(-0.5((tau - centre)/h)^2)
        self.centres = np.asarray(self.w["bank_centres"], float) if "bank_centres" in self.w else None
        self.bank = [] if self.centres is None else [
            {k[len(f"b{c}__"):]: v for k, v in self.w.items() if k.startswith(f"b{c}__")} for c in range(len(self.centres))]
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
        _t = [ts.tempo(tracking, m * 60 * FPS) for m in [5, 10]]
        _t = [v for v in _t if np.isfinite(v)]
        if self.bank:
            # keep probabilities of the two centres nearest the window's tempo, linearly interpolated (flat outside)
            tau = float(np.mean(_t)) if _t else float(self.w["tempo_median"])
            cs = self.centres
            tc = min(max(tau, cs[0]), cs[-1])
            j = int(np.clip(np.searchsorted(cs, tc) - 1, 0, len(cs) - 2))
            a = (tc - cs[j]) / (cs[j + 1] - cs[j])
            qs = [ts.probabilities(ts.design(raw, m), m)[0] for m in (self.bank[j], self.bank[j + 1])]
            q = (1 - a) * qs[0] + a * qs[1]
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
        q = np.convolve(np.pad(q, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
        n = ts.n_changes(float(np.mean(_t)) if _t else float("nan"), self.w)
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
