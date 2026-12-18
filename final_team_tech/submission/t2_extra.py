"""Task 2 extra clues (18 Dec): projected control 1-4 s ahead (constant-velocity players, velocity over the last
0.4 s), control history and control trends. Used by control_model.py only; Task 1 does not import this file."""
import numpy as np
from tt2_features import grid_home_share

FPS = 25
EXTRA_NAMES = ["pc1", "pc2", "pc3", "pc4", "cm1", "cm5", "cm15", "cm30", "call", "cd1", "cd2", "cd5"]


def extra_clues(tracking):
    home = np.asarray(tracking["home"], float); away = np.asarray(tracking["away"], float)
    ctrl = np.asarray(tracking["control"], float)[:, 0]
    c = len(ctrl) - 1
    out = {}
    pts_now, vel = {}, {}
    for s, xy in (("H", home), ("A", away)):
        now, before = xy[c], xy[max(c - 10, 0)]
        ok = np.isfinite(now).all(axis=1)
        v = np.where(np.isfinite(before).all(axis=1)[:, None], (now - before) / (10.0 / FPS), 0.0)
        pts_now[s], vel[s] = now[ok], v[ok]
    if len(pts_now["H"]) and len(pts_now["A"]):
        base = grid_home_share(pts_now["H"], pts_now["A"])
        for t in (1, 2, 3, 4):
            out[f"pc{t}"] = grid_home_share(pts_now["H"] + vel["H"] * t, pts_now["A"] + vel["A"] * t) - base
    else:
        for t in (1, 2, 3, 4):
            out[f"pc{t}"] = np.nan
    now = ctrl[c] if np.isfinite(ctrl[c]) else np.nan
    for s in (1, 5, 15, 30):
        w = ctrl[max(0, c + 1 - s * FPS):c + 1]; w = w[np.isfinite(w)]
        out[f"cm{s}"] = (float(w.mean()) - now) if len(w) and np.isfinite(now) else np.nan
    a = ctrl[:c + 1]; a = a[np.isfinite(a)]
    out["call"] = (float(a.mean()) - now) if len(a) and np.isfinite(now) else np.nan
    for s in (1, 2, 5):
        j = max(0, c - s * FPS)
        out[f"cd{s}"] = (now - ctrl[j]) if np.isfinite(ctrl[j]) and np.isfinite(now) else np.nan
    return out
