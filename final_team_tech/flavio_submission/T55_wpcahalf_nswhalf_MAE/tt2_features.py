"""
team_tech2.py features, rewritten in NumPy only for Codabench (no pandas / scipy / sklearn on the server).

Input: the Codabench `tracking` dictionary (everything up to the cutoff = the last row).
Output: the same feature dictionary as `cutoff_features()` in team_tech2.py (lines 433-496).

Only the changes Codabench forces (marked [CODABENCH]):
  1. scipy cKDTree / Voronoi replaced by NumPy (grid nearest-player; exact Voronoi cell by half-plane clipping).
  2. The ball is cleaned with past frames only (the server never gives future frames).
  3. Attacking direction from the players' positions at kickoff (the team used the goalkeeper's mean x over the
     whole half; the server gives no roster and no future).
  4. effort40 is computed from positions (the kit's own effort40 arrays skip dead-ball frames). 14 Dec: from
     Savitzky-Golay smoothed derivatives (course, Week 2 "Tracking data"), see effort_at_cutoff(). Until 13 Dec it
     was the second difference of the raw 25 Hz positions, as in team_tech2.py: mean |a| about 5 m/s2 against
     0.3-0.7 m/s2 after smoothing, so it measured mostly tracking noise (correlation with the smoothed load -0.17 to -0.02;
     team medians 207 against 28).
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

FPS = 25
DT = 1 / FPS
HALF_L, HALF_W = 52.5, 34.0
EFFORT_FRAMES = 1000
PLAYER_MAX_STEP = 12.5 * DT
MIN_COVERAGE = 0.5
SG_WINDOW = 15                # Savitzky-Golay window (frames, 0.6 s) and polynomial order, as in Elena's Ind. Tech 2
SG_ORDER = 2
BALL_MAX_STEP = 50.0 * DT
BALL_DEAD_NEAR = 3
BALL_SPIKE_MAX = 25
BALL_INTERP_MAX = 25
VORONOI_EVERY = 5
VORONOI_CELL = 1.0
PRESS_D_FRONT, PRESS_D_BACK, PRESS_Q = 9.0, 3.0, 1.75
NEAREST_K = 3
LINE_SCALE = 5.0
OUT_SCALE = 2.0
PROJECTION_SECONDS = (2.0, 5.0)
SUPPORT_K = 2
BALL_LOOKBACK = 2000          # [CODABENCH] ball cleaning only needs the recent past (spikes/gaps are <= 1 s)
KICKOFF_FRAMES = 25           # [CODABENCH] first second of the half, used for the attacking direction

GRID = np.stack(np.meshgrid(np.arange(-HALF_L + VORONOI_CELL / 2, HALF_L, VORONOI_CELL),
                            np.arange(-HALF_W + VORONOI_CELL / 2, HALF_W, VORONOI_CELL)), axis=-1).reshape(-1, 2)


# ---------------------------------------------------------------- ball cleaning (team_tech2.py lines 235-270)

def interpolate_gaps(arr, max_len):
    out = arr.copy()
    for c in range(out.shape[1]):
        v = out[:, c]
        idx = np.flatnonzero(np.isnan(v))
        if len(idx) == 0 or len(idx) == len(v):
            continue
        starts = idx[np.r_[True, np.diff(idx) > 1]]
        ends = idx[np.r_[np.diff(idx) > 1, True]]
        for a, b in zip(starts, ends):
            if b - a + 1 <= max_len and a > 0 and b < len(v) - 1:
                v[a:b + 1] = np.interp(np.arange(a, b + 1), [a - 1, b + 1], [v[a - 1], v[b + 1]])
    return out


def clean_ball(xy, active):
    step = np.r_[0.0, np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))]
    jump = np.nan_to_num(step) > BALL_MAX_STEP
    k = BALL_DEAD_NEAR
    dead_near = np.convolve((~active).astype(int), np.ones(2 * k + 1, dtype=int), mode="same") > 0
    live = np.flatnonzero(jump & ~dead_near)
    bad = np.zeros(len(xy), dtype=bool)
    for a, b in zip(live[:-1], live[1:]):
        if b - a <= BALL_SPIKE_MAX:
            bad[a:b] = True
    out = xy.copy()
    out[bad] = np.nan
    return interpolate_gaps(out, BALL_INTERP_MAX)


# ---------------------------------------------------------------- geometry (NumPy versions of the scipy parts)

def grid_home_share(home, away):
    # [CODABENCH] NumPy replacement of cKDTree(...).query(GRID): each 1 m cell goes to the nearest player
    home = home[np.isfinite(home).all(axis=1)]
    away = away[np.isfinite(away).all(axis=1)]
    if not len(home) or not len(away):
        return np.nan
    pts = np.vstack([home, away])
    d2 = ((GRID[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
    return float(np.mean(np.argmin(d2, axis=1) < len(home)))


def clip_halfplane(poly, a, b):
    # Keep the part of polygon `poly` where x . a <= b (Sutherland-Hodgman, one edge)
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        fp, fq = p @ a - b, q @ a - b
        if fp <= 0:
            out.append(p)
        if fp * fq < 0:
            out.append(p + (q - p) * (fp / (fp - fq)))
    return np.array(out) if out else np.empty((0, 2))


def polygon_area(v):
    if len(v) < 3:
        return 0.0
    return 0.5 * abs(np.dot(v[:, 0], np.roll(v[:, 1], -1)) - np.dot(v[:, 1], np.roll(v[:, 0], -1)))


def voronoi_cell_area(points, i):
    # [CODABENCH] Exact Voronoi cell of point i clipped to the pitch (= scipy Voronoi with mirrored points)
    p = np.column_stack([np.clip(points[:, 0], -HALF_L + 0.01, HALF_L - 0.01),
                         np.clip(points[:, 1], -HALF_W + 0.01, HALF_W - 0.01)]) + np.arange(len(points))[:, None] * 1e-6
    poly = np.array([[-HALF_L, -HALF_W], [HALF_L, -HALF_W], [HALF_L, HALF_W], [-HALF_L, HALF_W]])
    for j in range(len(p)):
        if j == i:
            continue
        a = p[j] - p[i]                                 # bisector: points closer to i than to j
        b = (p[j] @ p[j] - p[i] @ p[i]) / 2
        poly = clip_halfplane(poly, a, b)
        if not len(poly):
            break
    return polygon_area(poly)


# ---------------------------------------------------------------- features (team_tech2.py lines 366-496)

def andrienko_pressure(carrier, goal, defenders):
    v = defenders - carrier
    d = np.hypot(v[:, 0], v[:, 1])
    g = goal - carrier
    cos = (v @ g) / np.maximum(d * np.hypot(*g), 1e-9)
    z = (1 + cos) / 2
    reach = PRESS_D_BACK + (PRESS_D_FRONT - PRESS_D_BACK) * (z ** 3 + 0.3 * z) / 1.3
    return float(100 * np.sum(np.clip(1 - d / reach, 0, None) ** PRESS_Q))


def support_area(own, opp, carrier):
    pts = np.vstack([own, opp])
    dist = np.hypot(*(own - own[carrier]).T)
    dist[carrier] = np.inf
    near = np.argsort(dist)[:SUPPORT_K]
    return float(np.log(sum(voronoi_cell_area(pts, int(j)) for j in near)))


def sg_slope(z, w=SG_WINDOW):
    # Savitzky-Golay first derivative: least-squares polynomial of order SG_ORDER on each full window of w frames,
    # slope at the centre (= scipy.signal.savgol_filter(..., deriv=1) without the edge padding). NaN in a window -> NaN
    if len(z) < w:
        return np.empty((0,) + z.shape[1:])
    t = (np.arange(w) - w // 2) * DT
    weights = np.linalg.pinv(np.vander(t, SG_ORDER + 1, increasing=True))[1]
    return sliding_window_view(z, w, axis=0) @ weights


def effort_at_cutoff(xy, c):
    # 14 Dec: effort over the last 40 s from smoothed derivatives (course, Week 2), past frames only:
    #   1. clean: a position reached by a step faster than 12.5 m/s is dropped (0.004 % of the steps);
    #   2. velocity = SG slope of x and y; speed = |velocity|; acceleration = SG slope of the speed (smoothing twice,
    #      as the lecture recommends for accelerations);
    #   3. sum of |acceleration| dt over the last 1000 smoothed frames (they end SG_WINDOW - 1 frames before c,
    #      because a centred window needs w // 2 frames after its centre, twice).
    # Returns the sum per player and the share of the 1000 frames where it exists (coverage).
    lo = max(c - EFFORT_FRAMES - 2 * (SG_WINDOW - 1), 0)
    seg = np.array(xy[lo:c + 1], dtype=float)
    step = np.hypot(np.diff(seg[..., 0], axis=0), np.diff(seg[..., 1], axis=0))
    jump = np.vstack([np.zeros((1, seg.shape[1]), bool), np.nan_to_num(step) > PLAYER_MAX_STEP])
    seg[jump] = np.nan
    v = sg_slope(seg)
    acc = sg_slope(np.hypot(v[..., 0], v[..., 1]))
    window = np.abs(acc[-EFFORT_FRAMES:]) * DT
    valid = np.isfinite(window)
    return np.where(valid, window, 0.0).sum(axis=0), valid.sum(axis=0) / EFFORT_FRAMES


def team_effort(xy, c):
    e, cov = effort_at_cutoff(xy, c)
    on = np.isfinite(xy[c]).all(axis=1)
    ok = on & (cov >= MIN_COVERAGE)
    return float(np.mean(e[ok] / cov[ok])) if ok.any() else np.nan


def attack_sign(xy_team, xy_opp):
    # [CODABENCH] +1 if the team attacks towards +x (defends the left goal), -1 otherwise. team_tech2.py used the
    # goalkeeper's mean x over the whole half; the server gives no roster and no future. At kickoff each team stands
    # in its own half, so the team further left in the first second of the half defends the left goal
    # (agrees with team_tech2.py in all 24 team-halves of the six matches).
    first = slice(0, KICKOFF_FRAMES)
    return 1 if np.nanmean(xy_team[first, :, 0]) < np.nanmean(xy_opp[first, :, 0]) else -1


def projected_home_share(xy, c, secs):
    pts = []
    for s in ("Home", "Away"):
        now, before = xy[s][c], xy[s][max(c - 5, 0)]
        ok = np.isfinite(now).all(axis=1)
        v = np.where(np.isfinite(before).all(axis=1)[:, None], (now - before) / (5 * DT), 0.0)
        pts.append((now + v * secs)[ok])
    if not len(pts[0]) or not len(pts[1]):
        return np.nan
    return grid_home_share(pts[0], pts[1])


def cutoff_features(tracking):
    poss = np.asarray(tracking["possession"]).astype(int)
    active = np.asarray(tracking["active"]).astype(bool)
    c = len(poss) - 1
    xy = {"Home": np.asarray(tracking["home"], float), "Away": np.asarray(tracking["away"], float)}

    p0 = int(poss[c])
    if p0 not in (1, 2):                                 # [CODABENCH] possession 0 = unavailable: last known team
        known = poss[poss > 0]
        p0 = int(known[-1]) if len(known) else 1
    P = "Home" if p0 == 1 else "Away"
    D = "Away" if P == "Home" else "Home"
    sign = attack_sign(xy[P], xy[D])
    f = {"p0": p0, "on_ball": P}

    # state: possession history up to the cutoff
    change = np.r_[False, poss[1:] != poss[:-1]]
    idx = np.flatnonzero(change)
    last_change = idx[-1] if len(idx) else 0
    f["time_since_switch"] = min((c - last_change) * DT, 120.0)
    cum_change = np.cumsum(change)
    for sec in (40, 120):
        f[f"switches_{sec}s"] = float(cum_change[c] - cum_change[max(c - sec * FPS, 0)])
    for sec in (60, 300):
        a = max(c + 1 - sec * FPS, 0)
        f[f"poss_share_{sec}s"] = float(np.mean(poss[a:c + 1] == p0))

    # zone
    lo = max(c + 1 - BALL_LOOKBACK, 0)
    ball_hist = clean_ball(np.asarray(tracking["ball"], float)[lo:], active[lo:])
    ball = ball_hist[-1]
    ball_prev = ball_hist[max(len(ball_hist) - 6, 0)]
    f["ball_x"] = sign * ball[0]
    f["ball_y_abs"] = abs(ball[1])

    # control: grid Voronoi home share at 5 Hz, mean of the last 5 samples (frames 0, 5, 10, ...)
    k = c // VORONOI_EVERY
    share = lambda fr: grid_home_share(xy["Home"][fr], xy["Away"][fr])
    now_samples = [share(VORONOI_EVERY * j) for j in range(max(k - 4, 0), k + 1)]
    f["control_home_now"] = float(np.nanmean(now_samples))
    f["control_P"] = f["control_home_now"] if P == "Home" else 1 - f["control_home_now"]

    # proximity and pressing
    own, opp = xy[P][c], xy[D][c]
    own, opp = own[np.isfinite(own).all(axis=1)], opp[np.isfinite(opp).all(axis=1)]
    f["proximity_ratio"] = f["pressure_carrier"] = f["support_area"] = np.nan
    if np.isfinite(ball).all() and len(own) > NEAREST_K and len(opp) >= NEAREST_K:
        d_own = np.hypot(*(own - ball).T)
        j = int(np.argmin(d_own))
        d_mates = np.sort(np.delete(d_own, j))[:NEAREST_K]
        d_opp = np.sort(np.hypot(*(opp - ball).T))[:NEAREST_K]
        f["proximity_ratio"] = float(np.log(max(d_opp.mean(), 0.5) / max(d_mates.mean(), 0.5)))
        f["pressure_carrier"] = andrienko_pressure(own[j], np.array([sign * HALF_L, 0.0]), opp)
        f["support_area"] = support_area(own, opp, j)

    # ball movement and lines
    vel = (ball - ball_prev) / (5 * DT)
    f["ball_speed"] = float(np.hypot(*vel)) if np.isfinite(vel).all() else np.nan
    f["ball_free"] = f["near_touchline"] = f["near_goalline"] = f["out_soon"] = np.nan
    if np.isfinite(ball).all():
        everyone = np.vstack([own, opp])
        if len(everyone):
            f["ball_free"] = float(min(np.hypot(*(everyone - ball).T).min(), 20.0))
        d_touch, d_goal = max(HALF_W - abs(ball[1]), 0.0), max(HALF_L - abs(ball[0]), 0.0)
        f["near_touchline"] = float(np.exp(-d_touch / LINE_SCALE))
        f["near_goalline"] = float(np.exp(-d_goal / LINE_SCALE))
        t_out = np.inf
        if np.isfinite(vel).all():
            if vel[1] * np.sign(ball[1]) > 0:
                t_out = min(t_out, d_touch / abs(vel[1]))
            if vel[0] * np.sign(ball[0]) > 0:
                t_out = min(t_out, d_goal / abs(vel[0]))
        f["out_soon"] = float(np.exp(-t_out / OUT_SCALE))

    # control dynamics (task 2)
    k5 = k - 5 * FPS // VORONOI_EVERY
    f["control_trend"] = (f["control_home_now"] - float(np.nanmean([share(VORONOI_EVERY * j)
                                                                     for j in range(k5 - 4, k5 + 1)]))
                          if k5 >= 4 else np.nan)
    share_k = now_samples[-1]
    for secs in PROJECTION_SECONDS:
        f[f"proj_change_{int(secs)}s"] = projected_home_share(xy, c, secs) - share_k

    # physical load: effort40 (team definition)
    f["effort_P"], f["effort_D"] = team_effort(xy[P], c), team_effort(xy[D], c)
    f["effort_home"] = f["effort_P"] if P == "Home" else f["effort_D"]
    f["effort_away"] = f["effort_D"] if P == "Home" else f["effort_P"]
    return f


# ---------------------------------------------------------------- design vectors and prediction

def task2_row(f, centre, base=None):
    # team_tech2.py lines 625-633: everything from the home view; s = +1 if home has the ball
    # base (13 Dec): the control the forecast starts from; final model = the kit's exact control at the cutoff
    s = 1.0 if f["on_ball"] == "Home" else -1.0
    row = {"control_now": (f["control_home_now"] if base is None else base) - 0.5, "home_on_ball": s}
    for name, mu in centre.items():
        row[f"home_on_ball_x_{name}"] = s * (f[name] - mu)
    for name in ("control_trend", "proj_change_2s", "proj_change_5s"):
        row[name] = f[name]
    row["effort_home"], row["effort_away"] = f["effort_home"], f["effort_away"]
    return row


def ridge_predict(w, task, values):
    # team_tech2.py lines 1334-1335: NaN -> training median -> (x - mean) / scale -> x @ coef.T + intercept
    x = np.array([values[n] for n in w[f"{task}_features"]], dtype=float)
    x = np.where(np.isfinite(x), x, w[f"{task}_median"])
    z = (x - w[f"{task}_mean"]) / w[f"{task}_scale"]
    return z @ w[f"{task}_coef"].T + w[f"{task}_intercept"]


# ---------------------------------------------------------------- [FINAL] Task 1 idea D: lagged variables

LAG_FRAMES = 75                       # 3 s
FRAME_KEYS = ('home', 'away', 'ball', 'possession', 'active', 'time', 'frame', 'control', 'home_speed', 'away_speed',
              'home_acceleration', 'away_acceleration', 'home_effort40', 'away_effort40', 'home_effort_coverage40',
              'away_effort_coverage40')
EVENT_KEYS = ('event_time', 'event_available_time', 'event_type', 'event_attributes', 'event_id')


def cut_history(tracking, frames=LAG_FRAMES):
    # The same history, ending `frames` frames earlier (as the kit's prefix() would give at that earlier cutoff)
    n = len(tracking['possession']) - frames
    out = {k: np.asarray(tracking[k])[:n] for k in FRAME_KEYS}
    for k in ('home_ids', 'away_ids', 'pitch_bounds', 'framerate'):
        if k in tracking:
            out[k] = tracking[k]
    t = float(out['time'][-1])
    keep = (np.asarray(tracking['event_time']) <= t) & (np.asarray(tracking['event_available_time']) <= t)
    for k in EVENT_KEYS:
        out[k] = np.asarray(tracking[k])[keep]
    out['cutoff_time'] = t
    return out


def lagged_features(f_now, tracking):
    # Idea D (Mila's plan): how the situation is changing over the last 3 s, seen from the team on the ball now.
    # Pressure on the carrier, ball x towards the attacked goal and pitch control: value now minus value 3 s ago.
    f_old = cutoff_features(cut_history(tracking))
    same_team = f_old['p0'] == f_now['p0']
    ball_x_old = f_old['ball_x'] if same_team else -f_old['ball_x']           # same attacking direction as now
    control_old = f_old['control_P'] if same_team else 1 - f_old['control_P']  # share of the team on the ball now
    return {"pressure_change_3s": f_now['pressure_carrier'] - f_old['pressure_carrier'],
            "ball_progress_3s": f_now['ball_x'] - ball_x_old,
            "control_change_3s": f_now['control_P'] - control_old}


# ---------------------------------------------------------------- [FINAL] Task 1: feature-engineering block
# (Mila's FeatureEngineering_Ideas.docx, "first experiment", High priority): pressure change (above, 3 s),
# opponent closing speed, local numerical superiority.

def closing_and_superiority(tracking, f_now):
    p0 = int(f_now['p0'])
    own_key, opp_key = ('home', 'away') if p0 == 1 else ('away', 'home')
    own_now, opp_now = np.asarray(tracking[own_key])[-1], np.asarray(tracking[opp_key])[-1]
    opp_old = np.asarray(tracking[opp_key])[-26]                          # 1 s (25 frames) earlier
    lo = max(len(tracking['possession']) - BALL_LOOKBACK, 0)
    ball = clean_ball(np.asarray(tracking['ball'], float)[lo:], np.asarray(tracking['active'], bool)[lo:])[-1]
    out = {"opponent_closing_speed": np.nan, "numerical_superiority_10m": np.nan}
    own_ok, opp_ok = np.isfinite(own_now).all(axis=1), np.isfinite(opp_now).all(axis=1)
    if not np.isfinite(ball).all() or not own_ok.any() or not opp_ok.any():
        return out
    # numerical superiority: teammates (carrier included) minus opponents within 10 m of the ball
    out["numerical_superiority_10m"] = float((np.hypot(*(own_now[own_ok] - ball).T) <= 10).sum()
                                             - (np.hypot(*(opp_now[opp_ok] - ball).T) <= 10).sum())
    # closing speed: the 3 opponents nearest the carrier now; how fast their mean distance to the carrier shrank
    # over the last second (m/s; positive = approaching). Carrier = player of the team on the ball nearest the ball.
    idx_own = np.flatnonzero(own_ok)
    carrier_idx = idx_own[np.argmin(np.hypot(*(own_now[idx_own] - ball).T))]
    carrier = own_now[carrier_idx]
    # [review fix 10 Dec] distance 1 s ago is measured to where the SAME carrier was 1 s ago (not where he is now);
    # if his old position is unknown, closing speed is left blank
    carrier_old = np.asarray(tracking[own_key])[-26, carrier_idx]
    idx_opp = np.flatnonzero(opp_ok & np.isfinite(opp_old).all(axis=1))
    if len(idx_opp) >= 1 and np.isfinite(carrier_old).all():
        near = idx_opp[np.argsort(np.hypot(*(opp_now[idx_opp] - carrier).T))[:NEAREST_K]]
        d_now = np.hypot(*(opp_now[near] - carrier).T).mean()
        d_old = np.hypot(*(opp_old[near] - carrier_old).T).mean()
        out["opponent_closing_speed"] = float(d_old - d_now)               # per 1 s
    return out


# ---------------------------------------------------------------- [FINAL] prediction with the final models

def logistic_predict(w, task, values):
    # Final Task 1 model: one logistic regression per second (40). NaN -> training median -> (x - mean) / scale ->
    # probability that the team on the ball at the cutoff keeps the majority of each second.
    x = np.array([values[n] for n in w[f"{task}_features"]], dtype=float)
    x = np.where(np.isfinite(x), x, w[f"{task}_median"])
    z = (x - w[f"{task}_mean"]) / w[f"{task}_scale"]
    logit = np.clip(z @ w[f"{task}_coef"].T + w[f"{task}_intercept"], -30, 30)   # stable sigmoid (code review)
    return 1 / (1 + np.exp(-logit))


def interpolate_blocks(blocks, start):
    # Final Task 2 output: the 40 per-second forecasts (1-s averages) placed at the middle of each second
    # (frame 13 of 25) and joined by straight lines from the current control (frame 0); flat after the last one.
    frames = np.arange(1, 1001)
    centres = np.arange(40) * 25 + 13
    return np.interp(frames, np.r_[0, centres], np.r_[start, blocks])
