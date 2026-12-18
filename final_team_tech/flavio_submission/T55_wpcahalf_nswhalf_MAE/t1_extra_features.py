"""
[TASK 1 FEATURES, 11 Dec, branch elena-task1-features: experimental, not in the submitted model yet]
New cutoff variables for Task 1, NumPy only, from the Codabench `tracking` history (everything up to the cutoff).

Blocks (all from the view of the team on the ball at the cutoff, P; the other team is D):
  A  reach      who reaches the ball first (Spearman 2018; TT1 time-to-arrival model, 5 m/s and 7 m/s²)
  B  pass       ball in flight: first team able to reach the ball along its simulated path (constant deceleration,
                measured on our tracking), opponents in the lane to P's first possible receiver
                (Anzer & Bauer 2022 receiver idea; Merckx et al. 2021 lane)
  C  counter    counter-pressing: how recently P won the ball, D players near the ball and closing in (Bauer & Anzer 2021)
  D  options    P teammates free to receive: lane not blocked and no opponent within 3 m. Lane width from Merckx
                et al. 2021 (App. A, note 3); the 40 m radius, the 3 m "free" distance and "blocked = at least
                one opponent in the lane" are our choices (the paper counts the defenders in the lane, and treats
                every teammate as an option)
  E  shape      length, width and height of both teams, D's defensive line, players behind / ahead of the ball
  E2 pca        per team, PCA of the outfield positions: spread along the main and second axis (m), alignment of
                the main axis with the pitch length
  F  events     DFL events up to the cutoff: duels, ball claims, clearances, last pass, passes in the last 10 s.
                NOT used: pass "Evaluation" and "Recipient" (they describe the end of the pass, which can come after
                the cutoff) and shots (their attributes arrive late).
"""
import json

import numpy as np

from tt2_features import BALL_LOOKBACK, DT, FPS, HALF_L, HALF_W, attack_sign, clean_ball

V_MAX, ACC = 5.0, 7.0            # TT1 / Spearman player motion model
BALL_DECEL = 5.5                 # m/s²: median slowing of a free ball (speed 6-30 m/s) on our 6 matches, 11 Dec
SIM_SECONDS = 3.0
VEL_FRAMES = 5                   # velocities over the last 0.2 s
MARGIN_CLIP = 3.0
FREE_SPEED, FREE_DIST = 5.0, 1.5  # ball "in flight": faster than 5 m/s and no player within 1.5 m
OPTIONS_RADIUS, MARK_DIST = 40.0, 3.0
EVENT_WINDOW = 15.0
FRESH_S = 2.0                    # events: weight exp(-age / 2 s)

BLOCKS = {
    "A": ["reach_margin_ball"],
    "B": ["ball_in_flight", "reach_margin_path", "flight_margin", "flight_lane_opp", "flight_receiver_dist"],
    "C": ["d_near_5m", "d_near_10m", "d_closing_speed", "cp_fresh_near", "cp_fresh_closing"],
    "D": ["open_mates", "open_mates_forward", "nearest_open_dist"],
    "E": ["length_P", "width_P", "length_D", "width_D", "height_P", "height_D", "d_line_height",
          "d_behind_ball", "p_ahead_ball"],
    "E2": ["pca_sd1_P", "pca_sd2_P", "pca_cos_P", "pca_sd1_D", "pca_sd2_D", "pca_cos_D"],
    "F": ["duel_fresh", "duel_won_P", "duels_10s", "duel_changes_10s", "claim_P", "clearance_fresh",
          "last_pass_age", "last_pass_P", "long_high_fresh", "passes_P_10s", "passes_D_10s"],
}
NAMES = [n for b in BLOCKS.values() for n in b]


# ---------------------------------------------------------------- motion model (tt2/features.py arrival_times)

def arrival_times(xy, vel, pts):
    r = pts[None, :, :] - xy[:, None, :]
    d = np.hypot(r[..., 0], r[..., 1])
    v_toward = (vel[:, 0, None] * r[..., 0] + vel[:, 1, None] * r[..., 1]) / np.maximum(d, 1e-9)
    v_max = np.maximum(v_toward, V_MAX)
    d_max = (v_max ** 2 - v_toward ** 2) / (2 * ACC)
    t_acc = (np.sqrt(np.maximum(v_toward ** 2 + 2 * ACC * d, 0)) - v_toward) / ACC
    t_run = (v_max - v_toward) / ACC + (d - d_max) / v_max
    t = np.where(d < d_max, t_acc, t_run)
    return np.where(d < 1.0, 0.0, t)


def ball_path(ball, vel):
    t = np.arange(1, int(SIM_SECONDS * FPS) + 1) * DT
    s = float(np.hypot(*vel)) if np.isfinite(vel).all() else 0.0
    if s < 1e-6:
        return np.repeat(ball[None, :], len(t), axis=0), t
    tt = np.minimum(t, s / BALL_DECEL)
    dist = s * tt - 0.5 * BALL_DECEL * tt ** 2
    pts = ball[None, :] + dist[:, None] * (vel / s)[None, :]
    pts[:, 0] = np.clip(pts[:, 0], -HALF_L, HALF_L)
    pts[:, 1] = np.clip(pts[:, 1], -HALF_W, HALF_W)
    return pts, t


def first_reach(xy, vel, pts, t):
    # earliest time at which a player can be where the ball is; and which player
    if len(xy) == 0:
        return np.inf, -1
    T = arrival_times(xy, vel, pts)
    can = T <= t[None, :] + 1e-9
    cols = np.flatnonzero(can.any(axis=0))
    if len(cols) == 0:
        return np.inf, -1
    k = cols[0]
    return float(t[k]), int(np.argmin(np.where(can[:, k], T[:, k], np.inf)))


def lane_count(p, r, opponents):
    v = r - p
    length = float(np.hypot(*v))
    if length < 1e-6 or len(opponents) == 0:
        return 0.0
    half = (length / 4 if length < 10 else 5.0) / 2      # Merckx: width d/4 under 10 m, 5 m above (total width)
    u = v / length
    rel = opponents - p
    along = rel @ u
    across = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
    return float(((along > 0) & (along < length) & (across <= half)).sum())


def team_now(tracking, key, c):
    xy = np.asarray(tracking[key], float)
    now, old = xy[c], xy[max(c - VEL_FRAMES, 0)]
    vel = np.where(np.isfinite(now - old), (now - old) / (VEL_FRAMES * DT), 0.0)
    ok = np.isfinite(now).all(axis=1)
    return now[ok], vel[ok]


def clip_margin(t_d, t_p):
    if not (np.isfinite(t_d) or np.isfinite(t_p)):
        return np.nan
    return float(np.clip(t_d - t_p, -MARGIN_CLIP, MARGIN_CLIP))


def pca_shape(pts):
    if len(pts) < 3:
        return np.nan, np.nan, np.nan
    X = pts - pts.mean(axis=0)
    vals, vecs = np.linalg.eigh(X.T @ X / len(X))           # ascending
    return float(np.sqrt(max(vals[1], 0))), float(np.sqrt(max(vals[0], 0))), float(abs(vecs[0, 1]))


# ---------------------------------------------------------------- events

def club_sides(tracking):
    home, away = set(np.asarray(tracking["home_ids"]).tolist()), set(np.asarray(tracking["away_ids"]).tolist())
    sides = {}
    for a in np.asarray(tracking["event_attributes"]):
        if '"Player"' not in a or '"Team"' not in a:
            continue
        d = json.loads(a)
        if d["Player"] in home:
            sides[d["Team"]] = 1
        elif d["Player"] in away:
            sides[d["Team"]] = 2
        if len(set(sides.values())) == 2:
            break
    return sides


def event_features(tracking, p0):
    out = {n: 0.0 for n in BLOCKS["F"]}
    out["last_pass_age"] = 10.0
    t_now = float(np.asarray(tracking["time"])[-1])
    et = np.asarray(tracking["event_time"], float)
    recent = np.flatnonzero(et >= t_now - EVENT_WINDOW)
    if len(recent) == 0:
        return out
    sides = club_sides(tracking)
    sgn = lambda club: (1.0 if sides.get(club) == p0 else -1.0) if club in sides else 0.0
    types, attrs = np.asarray(tracking["event_type"]), np.asarray(tracking["event_attributes"])
    last = {}
    for i in recent:                                       # chronological: later events overwrite
        typ, age = str(types[i]), t_now - et[i]
        if typ not in ("TacklingGame", "BallClaiming", "OtherBallAction", "Play"):
            continue
        a = json.loads(attrs[i])
        if typ == "TacklingGame":
            last["duel"] = (age, sgn(a.get("WinnerTeam")))
            if age <= 10:
                out["duels_10s"] += 1
                out["duel_changes_10s"] += a.get("PossessionChange") == "true"
        elif typ == "BallClaiming":
            last["claim"] = (age, sgn(a.get("Team")))
        elif typ == "OtherBallAction" and "DefensiveClearance" in a:
            last["clear"] = (age, 0.0)
        elif typ == "Play":
            last["pass"] = (age, sgn(a.get("Team")), a.get("Distance") == "long" and a.get("Height") == "high")
            if age <= 10:
                out["passes_P_10s" if sgn(a.get("Team")) > 0 else "passes_D_10s"] += 1
    fresh = lambda age: float(np.exp(-age / FRESH_S))
    if "duel" in last:
        out["duel_fresh"] = fresh(last["duel"][0]); out["duel_won_P"] = out["duel_fresh"] * last["duel"][1]
    if "claim" in last:
        out["claim_P"] = fresh(last["claim"][0]) * last["claim"][1]
    if "clear" in last:
        out["clearance_fresh"] = fresh(last["clear"][0])
    if "pass" in last:
        age, s, long_high = last["pass"]
        out["last_pass_age"] = float(min(age, 10.0)); out["last_pass_P"] = s
        out["long_high_fresh"] = fresh(age) * float(long_high)
    return out


# ---------------------------------------------------------------- all blocks

def extra_features(tracking, p0, time_since_switch):
    f = {n: np.nan for n in NAMES}
    poss = np.asarray(tracking["possession"])
    c = len(poss) - 1
    P, D = ("home", "away") if p0 == 1 else ("away", "home")
    own, own_v = team_now(tracking, P, c)
    opp, opp_v = team_now(tracking, D, c)
    xy_all = {k: np.asarray(tracking[k], float) for k in ("home", "away")}
    sign = attack_sign(xy_all[P], xy_all[D])
    lo = max(c + 1 - BALL_LOOKBACK, 0)
    bh = clean_ball(np.asarray(tracking["ball"], float)[lo:], np.asarray(tracking["active"], bool)[lo:])
    ball, ball_old = bh[-1], bh[max(len(bh) - 1 - VEL_FRAMES, 0)]
    f.update(event_features(tracking, p0))
    if not np.isfinite(ball).all() or len(own) < 3 or len(opp) < 3:
        return f
    bvel = (ball - ball_old) / (VEL_FRAMES * DT)
    bvel = bvel if np.isfinite(bvel).all() else np.zeros(2)

    # A: who reaches the ball where it is now
    here = ball[None, :]
    f["reach_margin_ball"] = clip_margin(arrival_times(opp, opp_v, here).min(), arrival_times(own, own_v, here).min())

    # B: ball in flight along its path
    nearest = float(np.hypot(*(np.vstack([own, opp]) - ball).T).min())
    flight = float(np.hypot(*bvel) > FREE_SPEED and nearest > FREE_DIST)
    pts, t = ball_path(ball, bvel)
    t_p, j = first_reach(own, own_v, pts, t)
    t_d, _ = first_reach(opp, opp_v, pts, t)
    f["ball_in_flight"] = flight
    f["reach_margin_path"] = clip_margin(t_d, t_p)
    f["flight_margin"] = flight * (f["reach_margin_path"] if np.isfinite(f["reach_margin_path"]) else 0.0)
    if j >= 0:
        f["flight_lane_opp"] = flight * lane_count(ball, own[j], opp)
        f["flight_receiver_dist"] = flight * float(np.hypot(*(own[j] - ball)))
    else:
        f["flight_lane_opp"] = f["flight_receiver_dist"] = 0.0

    # C: counter-pressing by D right after P won the ball
    d_ball = np.hypot(*(opp - ball).T)
    f["d_near_5m"], f["d_near_10m"] = float((d_ball <= 5).sum()), float((d_ball <= 10).sum())
    near = np.argsort(d_ball)[:3]
    u = (ball - opp[near]) / np.maximum(d_ball[near], 1e-6)[:, None]
    f["d_closing_speed"] = float(np.mean(np.sum(opp_v[near] * u, axis=1)))
    fresh = float(np.exp(-time_since_switch / 3.0)) if np.isfinite(time_since_switch) else 0.0
    f["cp_fresh_near"], f["cp_fresh_closing"] = fresh * f["d_near_10m"], fresh * f["d_closing_speed"]

    # D: teammates free to receive
    k = int(np.argmin(np.hypot(*(own - ball).T)))
    carrier = own[k]
    open_all, open_fw, dists = 0, 0, []
    for i, m in enumerate(own):
        d = float(np.hypot(*(m - carrier)))
        if i == k or d > OPTIONS_RADIUS:
            continue
        if lane_count(carrier, m, opp) == 0 and np.hypot(*(opp - m).T).min() > MARK_DIST:
            open_all += 1; dists.append(d)
            open_fw += sign * (m[0] - carrier[0]) > 2.0
    f["open_mates"], f["open_mates_forward"] = float(open_all), float(open_fw)
    f["nearest_open_dist"] = float(min(dists)) if dists else OPTIONS_RADIUS

    # E / E2: shape, in each team's attacking frame (x towards the goal it attacks); goalkeeper = deepest player
    xP, xD = sign * own[:, 0], -sign * opp[:, 0]
    oP, oD = np.argsort(xP)[1:], np.argsort(xD)[1:]          # outfield
    for name, x, y, o in (("P", xP, own[:, 1], oP), ("D", xD, opp[:, 1], oD)):
        f[f"length_{name}"] = float(x[o].max() - x[o].min())
        f[f"width_{name}"] = float(y[o].max() - y[o].min())
        f[f"height_{name}"] = float(x[o].mean())
        f[f"pca_sd1_{name}"], f[f"pca_sd2_{name}"], f[f"pca_cos_{name}"] = pca_shape(np.column_stack([x[o], y[o]]))
    f["d_line_height"] = float(np.sort(xD[oD])[:4].mean() + HALF_L)    # D's back four: metres from D's goal
    f["d_behind_ball"] = float((xD[oD] < -sign * ball[0]).sum())       # D outfield goal-side of the ball
    f["p_ahead_ball"] = float((xP[oP] > sign * ball[0]).sum())
    return f
