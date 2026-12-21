"""Task 1 pass direction (19 Dec): when the ball is in flight (same test as t1_extra_features block B: faster than
5 m/s, no player within 1.5 m; velocity over the last 0.2 s), the direction of the ball in the attacking direction of
the team on the ball. 0 when the ball is not in flight. Past frames only.
  pass_forward  cosine of the angle between the ball's path and the attacking direction (+1 forward, -1 backward)
  pass_across   |sine| of that angle (0 straight, 1 sideways)"""
import numpy as np
from t1_extra_features import DT, FREE_DIST, FREE_SPEED, VEL_FRAMES, team_now
from tt2_features import BALL_LOOKBACK, attack_sign, clean_ball

PASS_NAMES = ["pass_forward", "pass_across"]


def pass_direction(tracking, p0):
    out = {"pass_forward": 0.0, "pass_across": 0.0}
    c = len(tracking["possession"]) - 1
    P, D = ("home", "away") if int(p0) == 1 else ("away", "home")
    own, _ = team_now(tracking, P, c)
    opp, _ = team_now(tracking, D, c)
    xy_all = {k: np.asarray(tracking[k], float) for k in ("home", "away")}
    sign = attack_sign(xy_all[P], xy_all[D])
    lo = max(c + 1 - BALL_LOOKBACK, 0)
    bh = clean_ball(np.asarray(tracking["ball"], float)[lo:], np.asarray(tracking["active"], bool)[lo:])
    ball, ball_old = bh[-1], bh[max(len(bh) - 1 - VEL_FRAMES, 0)]
    if not np.isfinite(ball).all() or len(own) < 3 or len(opp) < 3:
        return out
    bvel = (ball - ball_old) / (VEL_FRAMES * DT)
    bvel = bvel if np.isfinite(bvel).all() else np.zeros(2)
    speed = float(np.hypot(*bvel))
    nearest = float(np.hypot(*(np.vstack([own, opp]) - ball).T).min())
    if speed > FREE_SPEED and nearest > FREE_DIST:
        out["pass_forward"] = float(sign * bvel[0] / speed)
        out["pass_across"] = float(abs(bvel[1]) / speed)
    return out
