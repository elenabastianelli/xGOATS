"""
Team Tech 2: features of a pass (level A) and of a forecast cutoff (level B).

Geometry is computed in the attacking frame of the team on the ball: coordinates and velocities are multiplied by
the team's attacking sign (+1 or −1), so that this team attacks towards +x and the goal it attacks is at (52.5, 0).

Only information available at the moment of the pass (or at the cutoff) is used. The one exception, as in
Anzer & Bauer (2022), is the intended receiver, which uses the first 0.4 s of ball flight after the kick.
The DFL `Recipient` is never a feature: for unsuccessful passes it is the opponent who got the ball (leakage).
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import config as cfg
from . import data
from .data import OTHER

GOAL = np.array([cfg.HALF_L, 0.0])                                  # goal attacked, in the attacking frame
K_DRAG = 0.5 * cfg.AIR_DENSITY * cfg.DRAG_COEF * cfg.BALL_AREA / cfg.BALL_MASS

# 2 m grid of Team Tech 1 (1,802 cells), in tracking coordinates
_xe = np.linspace(-cfg.HALF_L, cfg.HALF_L, int(np.ceil(2 * cfg.HALF_L / cfg.GRID_CELL)) + 1)
_ye = np.linspace(-cfg.HALF_W, cfg.HALF_W, int(np.ceil(2 * cfg.HALF_W / cfg.GRID_CELL)) + 1)
GRID = np.column_stack([g.ravel() for g in np.meshgrid((_xe[:-1] + _xe[1:]) / 2, (_ye[:-1] + _ye[1:]) / 2)])

# ============================================================== feature groups

PASS_GROUPS = {
    "event": ["high", "dist_short", "dist_long", "cross"] + [f"restart_{r}" for r in cfg.RESTARTS[1:]],
    "location": ["x", "y_abs", "dist_goal", "angle_goal", "dist_sideline", "dist_goal_line", "goal_opening"],
    "pressing": ["def_dist", "def_speed", "def_closing_speed", "passer_speed", "speed_diff", "def_within_3m",
                 "def_within_5m", "def_within_10m", "pressure", "front_line_speed", "front_line_acc"],
    "pass_geometry": ["pass_length", "pass_angle", "angle_receiver_goal", "lane_defenders", "corridor_defenders",
                      "lane_defenders_flat", "rec_x", "rec_y_abs", "rec_dist_goal", "rec_dist_sideline",
                      "rec_def_dist", "rec_def_within_10m", "rec_speed", "reach_margin", "ball_z_max"],
    "pitch_control": ["pc_passer", "pc_receiver"],
    "history": ["passer_rate", "team_possession_share", "opp_regain_time", "possession_time", "minute", "goal_diff"],
    "load": ["effort_team", "effort_opp", "effort_diff", "effort_passer", "effort_def", "high_speed_team",
             "high_speed_opp"],
}
_TRACKING = ["event", "location", "pressing", "pass_geometry", "pitch_control"]
PASS_LADDER = [
    ("constant", []),
    ("events + location", ["event", "location"]),
    ("+ tracking", _TRACKING),
    ("+ history", _TRACKING + ["history"]),
    ("+ load", _TRACKING + ["history", "load"]),
]

FORECAST_GROUPS = {
    "state": ["poss_home", "active", "time_since_switch", "switches_40s", "switches_120s", "home_share_60s",
              "home_share_300s", "dead_time"],
    "ball_pressure": ["ball_x", "ball_y_abs", "ball_dist_goal", "ball_angle_goal", "ball_speed", "def_nearest",
                      "def_within_5m", "def_within_10m", "att_nearest", "pressure_ball"],
    "control_context": ["voronoi_poss", "minute", "goal_diff_poss"],
    "load": ["effort_poss", "effort_def", "effort_diff", "high_speed_poss", "high_speed_def"],
}
FORECAST_LADDER = [
    ("state", ["state"]),
    ("+ ball & pressure", ["state", "ball_pressure"]),
    ("+ control & context", ["state", "ball_pressure", "control_context"]),
    ("+ load", ["state", "ball_pressure", "control_context", "load"]),
]


def ladder_features(groups, names):
    return [f for name in names for f in groups[name]]


ALL_PASS_FEATURES = ladder_features(PASS_GROUPS, list(PASS_GROUPS))
ALL_FORECAST_FEATURES = ladder_features(FORECAST_GROUPS, list(FORECAST_GROUPS))
assert not any("recipient" in f for f in ALL_PASS_FEATURES + ALL_FORECAST_FEATURES)   # no leakage by name

# Feature tables are cached in cache/ together with these parameters: they are recomputed when a parameter that
# affects them changes. Increase FEATURE_VERSION after changing the feature code.
FEATURE_VERSION = 1
_MODEL_ONLY = {"MATCHES", "MATCHES_RUN", "QUICK", "QUICK_MATCH", "OUT_OF_DISTRIBUTION", "SEED", "C_GRID", "L1_RATIO",
               "PASS_MODELS", "FORECAST_MODELS", "SWITCH_THRESHOLD", "EARLY_BLOCKS"}


def cache_params():
    return {"version": FEATURE_VERSION,
            **{k: v for k, v in vars(cfg).items()
               if k.isupper() and k not in _MODEL_ONLY and isinstance(v, (bool, int, float, str, list, tuple))}}


def passes_for(match, m=None):
    # Level A table of one match, from the cache or built (pass an already built match to avoid building it twice)
    return data.cached_table(match, "tt2_pass_features", cache_params(),
                             lambda: pass_table(m if m is not None else data.build_match(match)))


def windows_for(match, m=None):
    # Level B windows of one match (features, labels), from the cache or built
    return data.cached_windows(match, "tt2_windows", cache_params(),
                               lambda: forecast_windows(m if m is not None else data.build_match(match)))


# ============================================================== geometry helpers

def nanmean(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else np.nan


def players(h, side, k):
    # Positions, velocities (missing -> 0, as in TT1 step 5) and columns of the players of `side` tracked at frame k
    xy = h.xy[side][k]
    cols = np.flatnonzero(np.isfinite(xy).all(axis=1))
    return xy[cols], np.nan_to_num(h.vel[side][k, cols]), cols


def zone(p, prefix=""):
    # Location features of a point in the attacking frame (Anzer & Bauer Table 2; Merckx et al. App. A)
    x, y = float(p[0]), float(p[1])
    dx = cfg.HALF_L - x
    opening = abs(np.arctan2(cfg.GOAL_HALF_WIDTH - y, dx) - np.arctan2(-cfg.GOAL_HALF_WIDTH - y, dx))
    return {f"{prefix}x": x, f"{prefix}y_abs": abs(y), f"{prefix}dist_goal": float(np.hypot(dx, y)),
            f"{prefix}angle_goal": float(np.degrees(abs(np.arctan2(y, dx)))),
            f"{prefix}dist_sideline": cfg.HALF_W - abs(y), f"{prefix}dist_goal_line": dx,
            f"{prefix}goal_opening": float(np.degrees(opening))}


def angle_between(u, v):
    nu, nv = np.hypot(*u), np.hypot(*v)
    if nu < 1e-9 or nv < 1e-9:
        return np.nan
    return float(np.degrees(np.arccos(np.clip((u @ v) / (nu * nv), -1.0, 1.0))))


def andrienko_pressure(target, threat_dirs, pressers):
    """
    Total pressure on `target` (Andrienko et al. 2017, Sect. 3.1, formulas 1–2), in % (can exceed 100).
    L = D_back + (D_front − D_back)(z³ + 0.3 z)/1.3 with z = (1 + cos Θ)/2 (see config), Θ = angle between the
    threat direction and the direction from the target to the presser; pressure = (1 − d/L)^q · 100 inside the zone.
    Maximum over the threat directions, sum over the pressers. Simplification: only the threat directions passed
    here are used (the paper also uses directions towards attacking players).
    """
    if len(pressers) == 0:
        return 0.0
    v = pressers - target
    d = np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-9)
    td = threat_dirs / np.maximum(np.linalg.norm(threat_dirs, axis=1, keepdims=True), 1e-9)
    z = (1 + (v / d[:, None]) @ td.T) / 2
    length = cfg.PRESSURE_D_BACK + (cfg.PRESSURE_D_FRONT - cfg.PRESSURE_D_BACK) * (z ** 3 + 0.3 * z) / 1.3
    ratio = np.minimum(d[:, None] / length, 1.0)
    pressure = np.where(d[:, None] < length, (1 - ratio) ** cfg.PRESSURE_Q, 0.0) * 100
    return float(pressure.max(axis=1).sum())


def arrival_times(xy, vel, pts, v_tilde=cfg.TTA_MAX_SPEED, a=cfg.TTA_ACC):
    # Time (s) for each player (rows) to reach each point (columns): TT1 `arrival_times` (Spearman's motion
    # model, Pfaff et al. Eq. 5), with the target points as an argument instead of the grid
    r = pts[None, :, :] - xy[:, None, :]
    d = np.hypot(r[..., 0], r[..., 1])
    v_toward = (vel[:, 0, None] * r[..., 0] + vel[:, 1, None] * r[..., 1]) / np.maximum(d, 1e-9)
    v_max = np.maximum(v_toward, v_tilde)
    d_max = (v_max ** 2 - v_toward ** 2) / (2 * a)
    t_acc = (np.sqrt(v_toward ** 2 + 2 * a * d) - v_toward) / a
    t_run = (v_max - v_toward) / a + (d - d_max) / v_max
    t = np.where(d < d_max, t_acc, t_run)
    return np.where(d < 1.0, 0.0, t), d


def local_control(point, own_xy, own_vel, opp_xy, opp_vel):
    # Share of the 2 m cells within PC_RADIUS of `point` that the own team reaches first (TT1 time-to-arrival
    # model, hard owner per cell). Tracking coordinates.
    cells = GRID[np.hypot(GRID[:, 0] - point[0], GRID[:, 1] - point[1]) <= cfg.PC_RADIUS]
    if len(cells) == 0 or len(own_xy) == 0 or len(opp_xy) == 0:
        return np.nan
    t, d = arrival_times(np.vstack([own_xy, opp_xy]), np.vstack([own_vel, opp_vel]), cells)
    owner = np.argmin(t + 1e-9 * d, axis=0)
    return float((owner < len(own_xy)).mean())


def lane_count(p, r, opponents, width):
    # Opponents inside the rectangle that has the segment p -> r as its axis (Merckx: "rectangle"; A&B: "corridor")
    v = r - p
    length = np.hypot(*v)
    if length < 1e-6 or len(opponents) == 0:
        return 0.0
    u = v / length
    rel = opponents - p
    along = rel @ u
    across = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
    half = width / 2 if cfg.WIDTH_IS_TOTAL else width
    return float(((along >= 0) & (along <= length) & (across <= half)).sum())


def voronoi_home(h, k):
    # Home share of the 2 m grid cells nearest to a home player (as the Codabench `control`, approximately)
    hx, ax = players(h, "Home", k)[0], players(h, "Away", k)[0]
    if len(hx) == 0 or len(ax) == 0:
        return np.nan
    owner = cKDTree(np.vstack([hx, ax])).query(GRID)[1]
    return float((owner < len(hx)).mean())


# ============================================================== intended receiver (simplified Anzer & Bauer 2022)

def initial_ball_state(ball, k):
    # Ball position and velocity at the kick from the first RECEIVER_FRAMES frames: straight-line fit in x, y;
    # parabola with known gravity in z. None if the ball is not tracked well enough.
    seg = ball[k:k + cfg.RECEIVER_FRAMES + 1]
    t = np.arange(len(seg)) * cfg.DT
    ok = np.isfinite(seg[:, :2]).all(axis=1)
    if ok.sum() < 4:
        return None
    vx, x0 = np.polyfit(t[ok], seg[ok, 0], 1)
    vy, y0 = np.polyfit(t[ok], seg[ok, 1], 1)
    okz = ok & np.isfinite(seg[:, 2])
    if okz.sum() >= 4:
        vz, z0 = np.polyfit(t[okz], seg[okz, 2] + 0.5 * cfg.GRAVITY * t[okz] ** 2, 1)
    else:
        vz, z0 = 0.0, 0.0
    return np.array([x0, y0, max(z0, 0.0)]), np.array([vx, vy, vz])


def simulate_ball(p0, v0):
    # Ball path every 0.04 s for BALL_SIM_SECONDS: gravity and air drag in flight (A&B: r'' = −g z − k|r'|r'),
    # grounded as soon as it lands (A&B simplification), then rolling with constant deceleration ROLL_DECEL
    n = int(round(cfg.BALL_SIM_SECONDS * cfg.FPS))
    pts = np.empty((n, 3))
    p, v = p0.astype(float).copy(), v0.astype(float).copy()
    airborne = p[2] > 0.05 or v[2] > 0.5
    for i in range(n):
        if airborne:
            acc = -K_DRAG * np.linalg.norm(v) * v
            acc[2] -= cfg.GRAVITY
            v = v + acc * cfg.DT
            p = p + v * cfg.DT
            if p[2] <= 0:
                p[2], v[2], airborne = 0.0, 0.0, False
        else:
            s = np.hypot(v[0], v[1])
            if s > 0:
                v[:2] *= max(s - cfg.ROLL_DECEL * cfg.DT, 0.0) / s
            p[:2] = p[:2] + v[:2] * cfg.DT
        pts[i] = p
    return pts


def intended_receiver(h, side, k, passer_col):
    """
    The teammate who could be the first to reach the simulated ball where it is playable (below
    BALL_REACH_HEIGHT and still on the pitch), with the TT1 time-to-arrival model. Same procedure for every pass,
    successful or not. Also returns reach_margin = (first time an opponent can reach the ball) − (receiver's time),
    in s, clipped to ±BALL_SIM_SECONDS: positive when the receiver gets there first.
    """
    state = initial_ball_state(h.ball, k)
    if state is None:
        return None
    traj = simulate_ball(*state)
    times = np.arange(1, len(traj) + 1) * cfg.DT
    inside = np.cumprod((np.abs(traj[:, 0]) <= cfg.HALF_L) & (np.abs(traj[:, 1]) <= cfg.HALF_W)).astype(bool)
    reach = inside & (traj[:, 2] < cfg.BALL_REACH_HEIGHT)
    if not reach.any():
        return None
    first, margin = {}, {}
    for s in (side, OTHER[side]):
        xy = h.xy[s][k]
        ok = np.isfinite(xy).all(axis=1)
        if s == side:
            ok[passer_col] = False
        cols = np.flatnonzero(ok)
        if len(cols) == 0:
            return None
        t, _ = arrival_times(xy[cols], np.nan_to_num(h.vel[s][k, cols]), traj[:, :2])
        can = (t <= times[None, :]) & reach[None, :]
        first[s] = (cols, np.where(can.any(axis=1), can.argmax(axis=1), np.inf).astype(float))
        margin[s] = np.where(reach[None, :], t - times[None, :], np.inf).min(axis=1)
    cols, first_idx = first[side]
    i = int(np.argmin(first_idx)) if np.isfinite(first_idx).any() else int(np.argmin(margin[side]))
    seconds = lambda idx: (idx + 1) * cfg.DT if np.isfinite(idx) else np.inf
    t_rec, t_opp = seconds(first_idx[i]), seconds(first[OTHER[side]][1].min())
    if np.isfinite(t_rec) or np.isfinite(t_opp):
        reach_margin = float(np.clip(t_opp - t_rec, -cfg.BALL_SIM_SECONDS, cfg.BALL_SIM_SECONDS))
    else:
        reach_margin = np.nan
    return {"col": int(cols[i]), "reach_margin": reach_margin, "t_receiver": t_rec if np.isfinite(t_rec) else np.nan}


# ============================================================== level A: one row per pass

def front_line(h, opp, k, sign):
    # Team hypothesis "front-line acceleration": the FRONT_LINE_PLAYERS most advanced outfield players of the
    # pressing team (closest to the passer's goal), their mean speed towards that goal and its change over the
    # last FRONT_LINE_LAG frames (m/s²). In the passer's attacking frame the pressing team attacks towards −x.
    out = {"front_line_speed": np.nan, "front_line_acc": np.nan}
    xy = h.xy[opp][k] * sign
    ok = np.isfinite(xy).all(axis=1)
    ok[h.gk_cols[opp]] = False
    cols = np.flatnonzero(ok)
    if len(cols) == 0:
        return out
    front = cols[np.argsort(xy[cols, 0])[:cfg.FRONT_LINE_PLAYERS]]
    v_now = nanmean(-h.vel[opp][k, front, 0] * sign)
    out["front_line_speed"] = v_now
    if k >= cfg.FRONT_LINE_LAG:
        v_lag = nanmean(-h.vel[opp][k - cfg.FRONT_LINE_LAG, front, 0] * sign)
        out["front_line_acc"] = (v_now - v_lag) / (cfg.FRONT_LINE_LAG * cfg.DT)
    return out


def pass_features(m, r):
    h = m.halves[r.half]
    k, side = int(r.fi), r.side
    opp = OTHER[side]
    sign = h.attack[side]
    pcol = h.col[side].get(r.player, -1)
    if pcol < 0 or not np.isfinite(h.xy[side][k, pcol]).all():
        return None
    own_xy, own_vel, own_cols = players(h, side, k)
    opp_xy, opp_vel, opp_cols = players(h, opp, k)
    if len(opp_xy) == 0:
        return None
    P = h.xy[side][k, pcol] * sign
    Pv = np.nan_to_num(h.vel[side][k, pcol]) * sign
    O, Ov = opp_xy * sign, opp_vel * sign
    B = h.ball[k, :2] * sign if np.isfinite(h.ball[k, :2]).all() else P

    # identifiers and diagnostics (not features)
    f = {"match": m.name, "EventId": r.EventId, "half": r.half, "fi": k, "g": int(r.g), "side": side,
         "player": r.player, "failed": int(r.failed), "evaluation": r.evaluation, "restart": r.restart,
         "kick_refined": bool(r.kick_refined), "dfl_recipient_side": r.recipient_side, "receiver_id": None,
         "receiver_matches_dfl": np.nan}

    # event attributes: annotated by DFL operators, known as soon as the ball is played
    f["high"] = float(r.height == "high")
    f["dist_short"] = float(r.distance_class == "short")
    f["dist_long"] = float(r.distance_class == "long")
    f["cross"] = float(r.kind == "Cross")
    for rs in cfg.RESTARTS[1:]:
        f[f"restart_{rs}"] = float(r.restart == rs)

    # location of the passer
    f.update(zone(P))

    # pressing on the passer (Merckx et al. App. A) and pressure (Andrienko et al.)
    d = np.hypot(*(O - P).T)
    j = int(np.argmin(d))
    f["def_dist"] = float(d[j])
    f["def_speed"] = float(np.hypot(*Ov[j]))
    f["def_closing_speed"] = float(Ov[j] @ (P - O[j]) / max(d[j], 1e-9))   # > 0: the defender moves towards him
    f["passer_speed"] = float(np.hypot(*Pv))
    f["speed_diff"] = f["passer_speed"] - f["def_speed"]
    db = np.hypot(*(O - B).T)
    for rad in (3, 5, 10):
        f[f"def_within_{rad}m"] = float((db < rad).sum())
    f["pressure"] = andrienko_pressure(P, (GOAL - P)[None, :], O)
    f.update(front_line(h, opp, k, sign))

    # intended receiver and pass geometry
    rec = intended_receiver(h, side, k, pcol)
    if rec is not None:
        R_raw = h.xy[side][k, rec["col"]]
        R = R_raw * sign
        f["receiver_id"] = h.ids[side][rec["col"]]
        if r.failed == 0 and isinstance(r.recipient, str):
            f["receiver_matches_dfl"] = float(f["receiver_id"] == r.recipient)
        length = float(np.hypot(*(R - P)))
        f["pass_length"] = length
        f["pass_angle"] = float(np.degrees(abs(np.arctan2(R[1] - P[1], R[0] - P[0]))))   # 0 = straight forward
        f["angle_receiver_goal"] = angle_between(R - P, GOAL - P)
        width = cfg.LANE_WIDTH_SHORT * length if length < cfg.LANE_SHORT_PASS else cfg.LANE_WIDTH_LONG
        f["lane_defenders"] = lane_count(P, R, O, width)
        f["corridor_defenders"] = lane_count(P, R, O, cfg.CORRIDOR_WIDTH)
        f["lane_defenders_flat"] = f["lane_defenders"] * (1.0 - f["high"])   # a lofted ball can go over them
        f.update(zone(R, "rec_"))
        dr = np.hypot(*(O - R).T)
        f["rec_def_dist"] = float(dr.min())
        f["rec_def_within_10m"] = float((dr < 10).sum())
        f["rec_speed"] = float(np.hypot(*np.nan_to_num(h.vel[side][k, rec["col"]])))
        f["reach_margin"] = rec["reach_margin"]
        f["t_receiver"] = rec["t_receiver"]
        f["pc_receiver"] = local_control(R_raw, own_xy, own_vel, opp_xy, opp_vel)
    z = h.ball_raw[k:k + cfg.RECEIVER_FRAMES + 1, 2]
    f["ball_z_max"] = float(np.nanmax(z)) if np.isfinite(z).any() else np.nan
    f["pc_passer"] = local_control(h.xy[side][k, pcol], own_xy, own_vel, opp_xy, opp_vel)

    # physical load (course effort40 and seconds above HIGH_SPEED, last 40 s)
    f["effort_team"] = nanmean(h.effort40[side][k, own_cols])
    f["effort_opp"] = nanmean(h.effort40[opp][k, opp_cols])
    f["effort_diff"] = f["effort_opp"] - f["effort_team"]
    f["effort_passer"] = float(h.effort40[side][k, pcol])
    f["effort_def"] = float(h.effort40[opp][k, opp_cols[j]])
    f["high_speed_team"] = nanmean(h.high_speed40[side][k, own_cols])
    f["high_speed_opp"] = nanmean(h.high_speed40[opp][k, opp_cols])

    for name in ALL_PASS_FEATURES:                     # history is added later; anything missing is NaN
        f.setdefault(name, np.nan)
    return f


def add_history(df, m):
    # Features from what happened earlier in the same match (only passes and frames before this pass)
    df = df.sort_values("g").reset_index(drop=True)
    succ = 1 - df["failed"]
    tmp = df.assign(succ=succ)
    n_p = tmp.groupby("player").cumcount()
    s_p = tmp.groupby("player")["succ"].cumsum() - succ
    n_t = tmp.groupby("side").cumcount()
    s_t = tmp.groupby("side")["succ"].cumsum() - succ
    team_rate = (s_t + cfg.SHRINK_K * cfg.PRIOR_SUCCESS) / (n_t + cfg.SHRINK_K)
    df["passer_rate"] = (s_p + cfg.SHRINK_K * team_rate) / (n_p + cfg.SHRINK_K)   # shrunk towards the team rate

    poss, active = m.timeline("possession"), m.timeline("active")
    change = np.zeros(len(poss), dtype=bool)
    change[[m.offset[h] for h in cfg.HALVES]] = True
    change[1:] |= poss[1:] != poss[:-1]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:] - 1, len(poss) - 1]
    spell_team = poss[starts]
    spell_live = np.add.reduceat(active.astype(int), starts) * cfg.DT          # seconds of play in each spell
    cum_live = np.r_[0, np.cumsum(active)]
    cum_own = {t: np.r_[0, np.cumsum(active & (poss == t))] for t in (1, 2)}
    code = {"Home": 1, "Away": 2}
    share, regain, spell_time, goal_diff = [], [], [], []
    for g, s in zip(df["g"].to_numpy(), df["side"].to_numpy()):
        t = code[s]
        share.append(cum_own[t][g] / cum_live[g] if cum_live[g] > 0 else np.nan)
        done = (spell_team == t) & (ends < g)
        regain.append(float(spell_live[done].mean()) if done.any() else np.nan)   # how long opponents needed
        i = np.searchsorted(starts, g, side="right") - 1
        spell_time.append((g - starts[i]) * cfg.DT if spell_team[i] == t else 0.0)
        before = m.goals["g"] < g
        goal_diff.append(float((before & (m.goals["side"] == s)).sum() - (before & (m.goals["side"] != s)).sum()))
    df["team_possession_share"] = share
    df["opp_regain_time"] = regain
    df["possession_time"] = spell_time
    df["goal_diff"] = goal_diff
    df["minute"] = df["fi"] / cfg.FPS / 60 + np.where(df["half"] == cfg.HALVES[1], 45, 0)
    return df


def pass_table(m):
    rows = [f for f in (pass_features(m, r) for r in m.passes.itertuples(index=False)) if f is not None]
    return add_history(pd.DataFrame(rows), m)


# ============================================================== level B: one row per forecast cutoff

def cutoff_features(m, h, c, pre):
    p0 = int(h.possession[c])
    ps = "Home" if p0 == 1 else "Away"
    ds = OTHER[ps]
    sign = h.attack[ps]
    g = m.offset[h.name] + c
    f = {"match": m.name, "half": h.name, "fi": c, "g": g, "poss0": p0}

    # possession state and history
    f["poss_home"] = float(p0 == 1)
    f["active"] = float(h.active[c])
    f["time_since_switch"] = min((c - pre["last_change"][c]) * cfg.DT, 120.0)
    for sec in (40, 120):
        f[f"switches_{sec}s"] = float(pre["cum_change"][c] - pre["cum_change"][max(c - sec * cfg.FPS, 0)])
    for sec in (60, 300):
        a = max(c + 1 - sec * cfg.FPS, 0)
        f[f"home_share_{sec}s"] = (pre["cum_home"][c + 1] - pre["cum_home"][a]) / (c + 1 - a)
    f["dead_time"] = 0.0 if h.active[c] else (c - pre["last_dead"][c]) * cfg.DT

    # ball and pressure, in the attacking frame of the team on the ball
    own_xy, _, own_cols = players(h, ps, c)
    def_xy, _, def_cols = players(h, ds, c)
    ball = h.ball[c, :2]
    if np.isfinite(ball).all() and len(own_xy) and len(def_xy):
        B, D = ball * sign, def_xy * sign
        f.update(zone(B, "ball_"))
        dd = np.hypot(*(D - B).T)
        f["def_nearest"] = float(dd.min())
        f["def_within_5m"] = float((dd < 5).sum())
        f["def_within_10m"] = float((dd < 10).sum())
        f["att_nearest"] = float(np.hypot(*(own_xy * sign - B).T).min())
        f["pressure_ball"] = andrienko_pressure(B, (GOAL - B)[None, :], D)
    f["ball_speed"] = nanmean(h.ball_speed[max(c - cfg.FPS + 1, 0):c + 1])

    # control and context
    vh = voronoi_home(h, c)
    f["voronoi_poss"] = vh if ps == "Home" else 1 - vh
    f["minute"] = c / cfg.FPS / 60 + (45 if h.name == cfg.HALVES[1] else 0)
    before = m.goals["g"] <= g
    f["goal_diff_poss"] = float((before & (m.goals["side"] == ps)).sum() - (before & (m.goals["side"] == ds)).sum())

    # physical load
    f["effort_poss"] = nanmean(h.effort40[ps][c, own_cols])
    f["effort_def"] = nanmean(h.effort40[ds][c, def_cols])
    f["effort_diff"] = f["effort_def"] - f["effort_poss"]
    f["high_speed_poss"] = nanmean(h.high_speed40[ps][c, own_cols])
    f["high_speed_def"] = nanmean(h.high_speed40[ds][c, def_cols])

    for name in ALL_FORECAST_FEATURES:
        f.setdefault(name, np.nan)
    return f


def forecast_windows(m):
    """
    One row per cutoff (every CUTOFF_STEP frames, ball in play if CUTOFF_ACTIVE_ONLY), with the features at the
    cutoff, and the (n, HORIZON) array of the true possession labels (1 = Home, 2 = Away) after the cutoff.
    Windows that cross the end of a half or contain an unavailable label (0) are skipped.
    """
    rows, labels = [], []
    for hname in cfg.HALVES:
        h = m.halves[hname]
        n_frames = len(h.n)
        idx = np.arange(n_frames)
        change = np.r_[False, h.possession[1:] != h.possession[:-1]]
        went_dead = np.r_[False, h.active[:-1] & ~h.active[1:]]
        pre = {"cum_change": np.cumsum(change), "last_change": np.maximum.accumulate(np.where(change, idx, 0)),
               "cum_home": np.r_[0, np.cumsum(h.possession == 1)],
               "last_dead": np.maximum.accumulate(np.where(went_dead, idx, 0))}
        for c in range(cfg.CUTOFF_MIN_HISTORY, n_frames - cfg.HORIZON, cfg.CUTOFF_STEP):
            if cfg.CUTOFF_ACTIVE_ONLY and not h.active[c]:
                continue
            y = h.possession[c + 1:c + 1 + cfg.HORIZON]
            if h.possession[c] not in (1, 2) or len(y) < cfg.HORIZON or not np.isin(y, (1, 2)).all():
                continue
            rows.append(cutoff_features(m, h, c, pre))
            labels.append(y.astype(np.int8))
    y = np.array(labels, dtype=np.int8) if labels else np.zeros((0, cfg.HORIZON), dtype=np.int8)
    return pd.DataFrame(rows), y
