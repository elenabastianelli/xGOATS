"""Task 2 extra clues (18 Dec): projected control 1-4 s ahead (constant-velocity players, velocity over the last
0.4 s), control history and control trends. Used by control_model.py only; Task 1 does not import this file."""
import numpy as np
from pathlib import Path
from tt2_features import grid_home_share

FPS = 25
EXTRA_NAMES = ["pc1", "pc2", "pc3", "pc4", "pc05", "pc25", "pf05", "pf1", "pf2", "mv1", "mv2", "mv3", "mv4", "mv5", "mv6", "mv7", "mv8", "mv9", "mv10", "mv15", "mv20", "mv30", "cm1", "cm5", "cm15", "cm30", "call", "cd1", "cd2", "cd5"]


MV_H = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30)
with np.load(Path(__file__).parent / "motion2_coef.npz", allow_pickle=False) as _z:
    MOTION = {t: _z[f"h{t}"] for t in MV_H}      # 19 Dec: learned player movement, 9 clues (trained on the 6 matches)


def _feats(xy,opp,c,ball,bv):
    p=xy[c]; v2=(xy[c]-xy[max(c-5,0)])/0.2; v10=(xy[c]-xy[max(c-25,0)])/1.0; v15=(xy[max(c-10,0)]-xy[max(c-15,0)])/0.2
    mv=np.nanmean(v2,axis=0) if np.isfinite(v2).any() else np.zeros(2); ov=(opp[c]-opp[max(c-5,0)])/0.2; ov=np.nanmean(ov,axis=0) if np.isfinite(ov).any() else np.zeros(2)
    cen=np.nanmean(p,axis=0); ocen=np.nanmean(opp[c],axis=0)
    hist=xy[max(c-750,0):c+1:25]; cen30=np.nanmean(hist,axis=0)
    anchor=cen30-np.nanmean(cen30,axis=0)+cen-p
    B_=lambda v: np.broadcast_to(v,p.shape)
    return p,np.stack([v2,v10,ball-p,B_(bv),B_(mv),anchor,B_(ov),B_(ocen-cen),v2-v15],axis=1)


def movement_clues(tracking):
    home = np.asarray(tracking["home"], float); away = np.asarray(tracking["away"], float); ball = np.asarray(tracking["ball"], float)
    c = len(ball) - 1
    b = ball[c]; bv = (ball[c] - ball[max(c - 5, 0)]) / 0.2
    if not (np.isfinite(b).all() and np.isfinite(bv).all()):
        b = np.nan_to_num(b); bv = np.zeros(2)
    pH, FH = _feats(home, away, c, b, bv); pA, FA = _feats(away, home, c, b, bv)
    FH = np.nan_to_num(FH); FA = np.nan_to_num(FA)
    base = grid_home_share(pH, pA); out = {}
    for t in MV_H:
        co = MOTION[t]
        out[f"mv{t}"] = grid_home_share(pH + np.stack([FH[:, :, 0] @ co, FH[:, :, 1] @ co], 1), pA + np.stack([FA[:, :, 0] @ co, FA[:, :, 1] @ co], 1)) - base
    return out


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
    pf_now, velf = {}, {}
    for s, xy in (("H", home), ("A", away)):
        now, before = xy[c], xy[max(c - 5, 0)]
        ok = np.isfinite(now).all(axis=1)
        v = np.where(np.isfinite(before).all(axis=1)[:, None], (now - before) / (5.0 / FPS), 0.0)
        pf_now[s], velf[s] = now[ok], v[ok]
    if len(pts_now["H"]) and len(pts_now["A"]):
        base = grid_home_share(pts_now["H"], pts_now["A"])
        for t in (1, 2, 3, 4):
            out[f"pc{t}"] = grid_home_share(pts_now["H"] + vel["H"] * t, pts_now["A"] + vel["A"] * t) - base
        for nm, t in (("pc05", 0.5), ("pc25", 2.5)):
            out[nm] = grid_home_share(pts_now["H"] + vel["H"] * t, pts_now["A"] + vel["A"] * t) - base
        for nm, t in (("pf05", 0.5), ("pf1", 1.0), ("pf2", 2.0)):
            out[nm] = grid_home_share(pf_now["H"] + velf["H"] * t, pf_now["A"] + velf["A"] * t) - base
    else:
        for nm in ("pc1", "pc2", "pc3", "pc4", "pc05", "pc25", "pf05", "pf1", "pf2"):
            out[nm] = np.nan
    now = ctrl[c] if np.isfinite(ctrl[c]) else np.nan
    for s in (1, 5, 15, 30):
        w = ctrl[max(0, c + 1 - s * FPS):c + 1]; w = w[np.isfinite(w)]
        out[f"cm{s}"] = (float(w.mean()) - now) if len(w) and np.isfinite(now) else np.nan
    a = ctrl[:c + 1]; a = a[np.isfinite(a)]
    out["call"] = (float(a.mean()) - now) if len(a) and np.isfinite(now) else np.nan
    for s in (1, 2, 5):
        j = max(0, c - s * FPS)
        out[f"cd{s}"] = (now - ctrl[j]) if np.isfinite(ctrl[j]) and np.isfinite(now) else np.nan
    out.update(movement_clues(tracking))
    return out
