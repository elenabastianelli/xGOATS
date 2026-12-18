"""
[TESTS, 12 Dec, branch elena-final-tests-2026-12-12: experimental, not in the submitted models]
New cutoff variables asked by Elena on 12 Dec. NumPy only, from the Codabench `tracking` history (everything up to
the cutoff), so they could run inside predict().

  Load of the last 10 s   effort over the last 250 frames (same definition as effort40: sum of |acceleration| x time
                          step over the frames where it exists, divided by the share of those frames; players with a
                          share >= 0.5 and on the pitch at the cutoff). Team means: P, D, home, away
  Load of the players     the defenders who put pressure on the ball carrier (Andrienko et al. 2017 zone, the same
  in the pressing duel    as pressure_carrier): mean effort over 40 s and over 10 s. And the ball carrier's own effort
                          over 40 s and 10 s. NaN when nobody presses (the model then uses the training median)
  Carrier space           log area (m²) of the ball carrier's own Voronoi cell (exact cell, clipped to the pitch)
  Control with offside    the same 1-m grid Voronoi as control_P / control_home_now (mean of the last 5 samples at
                          5 Hz), but the players in an offside position are left out: in the opponents' half, nearer
                          to the opponents' goal line than both the ball and the second-last opponent. Each team is
                          judged in its own attacking direction
"""
import numpy as np

from tt2_features import (DT, FPS, HALF_L, MIN_COVERAGE, NEAREST_K, PLAYER_MAX_STEP, PRESS_D_BACK, PRESS_D_FRONT,
                          VORONOI_EVERY, attack_sign, clean_ball, BALL_LOOKBACK, grid_home_share, voronoi_cell_area)

NAMES = ["effort10_P", "effort10_D", "effort10_home", "effort10_away",
         "press_effort40_D", "press_effort10_D", "carrier_effort40", "carrier_effort10",
         "carrier_area", "control_P_offside", "control_home_offside"]


def player_effort(xy, c, frames):
    """Per player: effort over the last `frames` frames, divided by the share of frames where it exists (NaN if the
    share is below 0.5 or the player is not on the pitch at the cutoff)."""
    lo = max(c - frames - 1, 0)
    seg = xy[lo:c + 1]
    step = np.hypot(np.diff(seg[..., 0], axis=0), np.diff(seg[..., 1], axis=0))
    step[np.nan_to_num(step, nan=np.inf) > PLAYER_MAX_STEP] = np.nan
    speed = np.vstack([np.full((1, seg.shape[1]), np.nan), step / DT])
    acc = np.vstack([np.full((1, seg.shape[1]), np.nan), np.diff(speed, axis=0) / DT])
    contrib = np.abs(acc) * DT
    if lo == 0:
        contrib[:2] = np.nan
    window = contrib[-min(frames, c + 1):]
    valid = np.isfinite(window)
    e, cov = np.where(valid, window, 0.0).sum(axis=0), valid.sum(axis=0) / frames
    on = np.isfinite(xy[c]).all(axis=1)
    return np.where(on & (cov >= MIN_COVERAGE), e / np.maximum(cov, 1e-9), np.nan)


def mean_or_nan(v):
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else np.nan


def offside_mask(team, opp, ball_x, sign):
    """True for the players of `team` in an offside position when `team` attacks towards x = sign * 52.5."""
    xt, xo = sign * team[:, 0], np.sort(sign * opp[np.isfinite(opp).all(axis=1), 0])
    if len(xo) < 2 or not np.isfinite(ball_x):
        return np.zeros(len(team), bool)
    second_last = xo[-2]
    return np.isfinite(xt) & (xt > 0) & (xt > sign * ball_x) & (xt > second_last)


def phase8_features(tracking, p0):
    active = np.asarray(tracking["active"]).astype(bool)
    xy = {"Home": np.asarray(tracking["home"], float), "Away": np.asarray(tracking["away"], float)}
    c = len(active) - 1
    P = "Home" if p0 == 1 else "Away"
    D = "Away" if P == "Home" else "Home"
    sign = attack_sign(xy[P], xy[D])
    f = {n: np.nan for n in NAMES}

    e10 = {t: player_effort(xy[t], c, 10 * FPS) for t in ("Home", "Away")}
    e40 = {t: player_effort(xy[t], c, 40 * FPS) for t in ("Home", "Away")}
    f["effort10_P"], f["effort10_D"] = mean_or_nan(e10[P]), mean_or_nan(e10[D])
    f["effort10_home"], f["effort10_away"] = mean_or_nan(e10["Home"]), mean_or_nan(e10["Away"])

    lo = max(c + 1 - BALL_LOOKBACK, 0)
    ball_hist = clean_ball(np.asarray(tracking["ball"], float)[lo:], active[lo:])
    ball = ball_hist[-1]
    own_ok, opp_ok = np.isfinite(xy[P][c]).all(axis=1), np.isfinite(xy[D][c]).all(axis=1)
    own_i, opp_i = np.flatnonzero(own_ok), np.flatnonzero(opp_ok)
    own, opp = xy[P][c][own_i], xy[D][c][opp_i]
    if np.isfinite(ball).all() and len(own) > NEAREST_K and len(opp) >= NEAREST_K:
        j = int(np.argmin(np.hypot(*(own - ball).T)))
        carrier = own[j]
        f["carrier_effort40"], f["carrier_effort10"] = float(e40[P][own_i[j]]), float(e10[P][own_i[j]])
        # defenders inside the Andrienko pressure zone of the carrier (same geometry as andrienko_pressure)
        v = opp - carrier
        d = np.hypot(v[:, 0], v[:, 1])
        g = np.array([sign * HALF_L, 0.0]) - carrier
        z = (1 + (v @ g) / np.maximum(d * np.hypot(*g), 1e-9)) / 2
        reach = PRESS_D_BACK + (PRESS_D_FRONT - PRESS_D_BACK) * (z ** 3 + 0.3 * z) / 1.3
        pressing = opp_i[d < reach]
        f["press_effort40_D"] = mean_or_nan(e40[D][pressing])
        f["press_effort10_D"] = mean_or_nan(e10[D][pressing])
        area = voronoi_cell_area(np.vstack([own, opp]), j)
        f["carrier_area"] = float(np.log(max(area, 1.0)))

    # control with offside: last 5 samples at 5 Hz, as control_home_now
    k = c // VORONOI_EVERY
    sign_home = sign if P == "Home" else -sign
    shares = []
    for fr in [VORONOI_EVERY * jj for jj in range(max(k - 4, 0), k + 1)]:
        bx = ball_hist[fr - lo][0] if fr >= lo else np.nan     # cleaned ball, history up to the cutoff only
        h, a = xy["Home"][fr], xy["Away"][fr]
        h_ok = h[~offside_mask(h, a, bx, sign_home)]
        a_ok = a[~offside_mask(a, h, bx, -sign_home)]
        shares.append(grid_home_share(h_ok, a_ok))
    f["control_home_offside"] = float(np.nanmean(shares)) if np.isfinite(shares).any() else np.nan
    f["control_P_offside"] = f["control_home_offside"] if P == "Home" else 1 - f["control_home_offside"]
    return f


# ---------------------------------------------------------------- second set (asked by Elena, 12 Dec evening)
"""
  Contact with the ball   distance from the ball carrier to the nearest opponent; opponents within 2 m of the carrier;
                          1 if the player nearest to the ball (within 2 m) is an opponent (the opponent already has
                          the ball physically while the flag still says P: in 89 % of changes this happens just before
                          the flag, median 0.2 s); distance from the carrier to the ball
  Load of the nearest     the 3 opponents nearest to the ball carrier (any role): mean effort over the last 10 s and
  opponents               over 40 s
  Offside of teammates    teammates of the carrier in an offside position: all of them; those within 30 m of the ball;
                          those among the free passing options (lane free and no opponent within 3 m, as block D)
"""
from t1_extra_features import MARK_DIST, OPTIONS_RADIUS, lane_count  # noqa: E402

NAMES2 = ["d_opp_carrier", "opp_within_2m", "opponent_on_ball", "carrier_ball_dist",
          "opp3_effort10", "opp3_effort40",
          "offside_mates", "offside_mates_30m", "offside_open_options"]


def phase8_features2(tracking, p0):
    active = np.asarray(tracking["active"]).astype(bool)
    xy = {"Home": np.asarray(tracking["home"], float), "Away": np.asarray(tracking["away"], float)}
    c = len(active) - 1
    P = "Home" if p0 == 1 else "Away"
    D = "Away" if P == "Home" else "Home"
    sign = attack_sign(xy[P], xy[D])
    f = {n: np.nan for n in NAMES2}
    lo = max(c + 1 - BALL_LOOKBACK, 0)
    ball = clean_ball(np.asarray(tracking["ball"], float)[lo:], active[lo:])[-1]
    own_i = np.flatnonzero(np.isfinite(xy[P][c]).all(axis=1))
    opp_i = np.flatnonzero(np.isfinite(xy[D][c]).all(axis=1))
    own, opp = xy[P][c][own_i], xy[D][c][opp_i]
    if not (np.isfinite(ball).all() and len(own) > NEAREST_K and len(opp) >= NEAREST_K):
        return f
    d_own_ball, d_opp_ball = np.hypot(*(own - ball).T), np.hypot(*(opp - ball).T)
    j = int(np.argmin(d_own_ball)); carrier = own[j]
    d_opp_car = np.hypot(*(opp - carrier).T)
    f["d_opp_carrier"] = float(min(d_opp_car.min(), 20.0))
    f["opp_within_2m"] = float((d_opp_car <= 2.0).sum())
    f["opponent_on_ball"] = float(d_opp_ball.min() < d_own_ball.min() and d_opp_ball.min() < 2.0)
    f["carrier_ball_dist"] = float(min(d_own_ball[j], 20.0))
    near3 = opp_i[np.argsort(d_opp_car)[:3]]
    f["opp3_effort10"] = mean_or_nan(player_effort(xy[D], c, 10 * FPS)[near3])
    f["opp3_effort40"] = mean_or_nan(player_effort(xy[D], c, 40 * FPS)[near3])
    off = offside_mask(own, opp, ball[0], sign)
    off[j] = False
    f["offside_mates"] = float(off.sum())
    f["offside_mates_30m"] = float((off & (d_own_ball <= 30.0)).sum())
    n_open_off = 0
    for i, m in enumerate(own):
        if i == j or not off[i] or np.hypot(*(m - carrier)) > OPTIONS_RADIUS:
            continue
        if lane_count(carrier, m, opp) == 0 and np.hypot(*(opp - m).T).min() > MARK_DIST:
            n_open_off += 1
    f["offside_open_options"] = float(n_open_off)
    return f
