"""Task 1 speed clues (19 Dec): Savitzky-Golay filtered velocities of all players at the cutoff.
Filter as the load (tt2_features.effort_at_cutoff): a position reached by a step faster than 12.5 m/s is dropped, then
the SG first derivative (window 15 frames = 0.6 s, order 2) of x and y. The last full window ends at the cutoff, so the
velocity is the one at its centre, 7 frames (0.28 s) before the cutoff: past frames only.
Directions are in the attacking direction of the team on the ball (P); D = the other team.
  vx_P, vx_D        mean velocity along the pitch length (m/s; + = towards the goal P attacks, so vx_D > 0 = D retreating)
  speed_P, speed_D  mean speed of the players of each team (m/s)
  speed_carrier     speed of the P player nearest the ball
  speed_opp3        mean speed of the 3 D players nearest the carrier"""
import numpy as np
from tt2_features import BALL_LOOKBACK, PLAYER_MAX_STEP, SG_WINDOW, attack_sign, clean_ball, sg_slope

SPEED_NAMES = ["vx_P", "vx_D", "speed_P", "speed_D", "speed_carrier", "speed_opp3"]
NEAREST = 3


def filtered_velocity(xy, c):
    """(players, 2) SG velocity at frame c - SG_WINDOW // 2 from frames c - SG_WINDOW + 1 ... c; NaN if missing."""
    seg = np.array(xy[max(c - SG_WINDOW, 0):c + 1], dtype=float)          # one frame more for the step check
    if len(seg) < SG_WINDOW + 1:
        return np.full((seg.shape[1], 2), np.nan)
    step = np.hypot(np.diff(seg[..., 0], axis=0), np.diff(seg[..., 1], axis=0))
    jump = np.vstack([np.zeros((1, seg.shape[1]), bool), np.nan_to_num(step) > PLAYER_MAX_STEP])
    seg[jump] = np.nan
    return sg_slope(seg[1:])[-1]


def speed_features(tracking, p0):
    out = {n: np.nan for n in SPEED_NAMES}
    c = len(tracking["possession"]) - 1
    xy = {"Home": np.asarray(tracking["home"], float), "Away": np.asarray(tracking["away"], float)}
    P = "Home" if int(p0) == 1 else "Away"
    D = "Away" if P == "Home" else "Home"
    sign = attack_sign(xy[P], xy[D])
    vP, vD = filtered_velocity(xy[P], c), filtered_velocity(xy[D], c)
    okP, okD = np.isfinite(vP).all(axis=1), np.isfinite(vD).all(axis=1)
    if okP.any():
        out["vx_P"] = float(sign * vP[okP, 0].mean())
        out["speed_P"] = float(np.hypot(vP[okP, 0], vP[okP, 1]).mean())
    if okD.any():
        out["vx_D"] = float(sign * vD[okD, 0].mean())
        out["speed_D"] = float(np.hypot(vD[okD, 0], vD[okD, 1]).mean())
    lo = max(c + 1 - BALL_LOOKBACK, 0)
    ball = clean_ball(np.asarray(tracking["ball"], float)[lo:], np.asarray(tracking["active"], bool)[lo:])[-1]
    posP, posD = xy[P][c], xy[D][c]
    inP = np.flatnonzero(np.isfinite(posP).all(axis=1))
    if np.isfinite(ball).all() and len(inP):
        j = inP[np.argmin(np.hypot(*(posP[inP] - ball).T))]
        if okP[j]:
            out["speed_carrier"] = float(np.hypot(*vP[j]))
        inD = np.flatnonzero(np.isfinite(posD).all(axis=1) & okD)
        if len(inD):
            near = inD[np.argsort(np.hypot(*(posD[inD] - posP[j]).T))[:NEAREST]]
            out["speed_opp3"] = float(np.hypot(vD[near, 0], vD[near, 1]).mean())
    return out
