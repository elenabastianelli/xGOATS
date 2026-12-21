"""
Task 1, two-step model (12 Dec). Shared by training (pipeline/train_two_step.py) and Codabench (forecast_model.py),
so the same code computes the variables and the forecast in both places. NumPy only.

  Part A, "where":   40 logistic regressions, one per second. q_b = probability that the team on the ball at the
                     cutoff (p0) has the ball for most of second b.
  Part B, "how many": N = round(k * tempo). tempo = possession changes per minute of play over the last 10 minutes of
                     history; k is fitted on the training windows (median regression through the origin).
  Part C, decoding:  of all 40-second keep/lose sequences with exactly N changes, the one with the most seconds right
                     on average according to q (exact search, dynamic programming). Each second -> 25 frames.
                     Final model: decode_hybrid(), the first change where q first drops below a time-varying
                     threshold (0.5 until 18 Dec), the other N - 1 by the same exact search after it.
  v4 (14 Dec):       part A also gets the "momentum" of the match (MOMENTUM, momentum()): where the ball has been over
                     the last 10 minutes, seen by the team on the ball now. Task 2 (control_model.py) uses tempo() over
                     the last 5 minutes (TEMPO5_FRAMES), an idea from an exploratory team branch.

Variables of part A, in this order: physical load first (LOAD), then the 24 other variables (REST) or their first
principal components (PCA variants), then (the "_plus" variants, 13 Dec) the 4 football variables PLUS as they are, then
the ball carrier's role (ROLE), then (v4) the 2 momentum variables MOMENTUM as they are. A variant can leave out LOAD,
PLUS, ROLE or MOMENTUM; weight files without "use_plus" have no PLUS block (the variants of 12 Dec), and weight files
without "use_momentum" have no MOMENTUM block (the variants before v4).
"""
import warnings

import numpy as np

from tt2_features import attack_sign

FPS = 25
LOAD = ["effort_P", "effort_D"]
STATE = ["time_since_switch", "switches_40s", "switches_120s", "poss_share_60s", "poss_share_300s"]
REST = (STATE + ["ball_x", "ball_y_abs", "control_P", "proximity_ratio", "pressure_carrier", "support_area",
                 "ball_speed", "ball_free", "near_touchline", "near_goalline", "out_soon",
                 "pressure_change_3s", "ball_progress_3s", "control_change_3s",
                 "ball_in_flight", "reach_margin_path", "flight_margin", "flight_lane_opp", "flight_receiver_dist"])
ROLE = ["carrier_depth", "carrier_is_gk", "carrier_width"]
PLUS = ["long_pass_share_P", "short_pass_share_P", "d_behind_ball", "p_ahead_ball"]   # 13 Dec
MOMENTUM = ["momentum_10", "third_10"]                                                 # v4, 14 Dec
TEMPO_FRAMES = 10 * 60 * FPS          # last 10 minutes of the half (clock time)
TEMPO5_FRAMES = 5 * 60 * FPS          # Task 2 (v4): last 5 minutes
MOMENTUM_FRAMES = 10 * 60 * FPS       # momentum: last 10 minutes
THIRD_X = 17.5                        # 105 m / 6: the attacking third starts 17.5 m past the centre line
ROLE_FRAMES = 5 * 60 * FPS            # positions of the last 5 minutes define each player's role
HALF_WIDTH = 34.0


# ---------------------------------------------------------------- part B: tempo of the match

def tempo(tracking, frames=TEMPO_FRAMES):
    """Possession changes per minute of play over the last 10 minutes before the cutoff (NaN if < 0.5 min of play).
    A frame counts when the ball is in play and possession is known (1 or 2); a change is counted only between two
    consecutive such frames, so 'unavailable' (0) never creates a change. frames = TEMPO5_FRAMES gives the last
    5 minutes (Task 2, v4)."""
    poss = np.asarray(tracking["possession"])[-frames:]
    ok = np.asarray(tracking["active"], bool)[-frames:] & (poss > 0)
    minutes = ok.sum() / FPS / 60
    if minutes < 0.5:
        return np.nan
    both = ok[1:] & ok[:-1]
    return float(np.sum((poss[1:] != poss[:-1]) & both) / minutes)


def n_changes(tempo_value, w):
    t = tempo_value if np.isfinite(tempo_value) else float(w["tempo_median"])
    return int(np.clip(np.rint(float(w["tempo_k"]) * t), 0, 39))


# ---------------------------------------------------------------- part A: role of the ball carrier

def carrier_role(tracking, p0):
    """Carrier = player of team p0 nearest to the ball at the cutoff. Each player's role comes from his mean position
    over the last 5 minutes of play: goalkeeper = the player farthest from his team's median x; depth = rank of the
    carrier among his outfield team-mates towards the goal they attack (0 = deepest, 1 = most advanced);
    width = |mean y| / 34 m. Returns NaN values when they cannot be computed."""
    out = {k: np.nan for k in ROLE}
    team = "home" if int(p0) == 1 else "away"
    xy = np.asarray(tracking[team], float)
    act = np.asarray(tracking["active"], bool)
    ball = np.asarray(tracking["ball"], float)
    c = len(act) - 1
    a = max(0, c - ROLE_FRAMES)
    sel = np.where(act[a:c + 1])[0] + a
    if len(sel) == 0 or not np.isfinite(ball[c]).all():
        return out
    with warnings.catch_warnings():                       # a player absent for 5 minutes -> NaN, no warning
        warnings.simplefilter("ignore", RuntimeWarning)
        mx = np.nanmean(xy[sel, :, 0], axis=0)
        my = np.nanmean(xy[sel, :, 1], axis=0)
    ok = np.isfinite(mx) & np.isfinite(xy[c, :, 0]) & np.isfinite(xy[c, :, 1])
    if ok.sum() < 3:
        return out
    dist = np.where(ok, np.hypot(xy[c, :, 0] - ball[c, 0], xy[c, :, 1] - ball[c, 1]), np.inf)
    car = int(np.argmin(dist))
    med = np.median(mx[ok])
    gk = int(np.argmax(np.where(ok, np.abs(mx - med), -1.0)))
    depth = -np.sign(mx[gk] - med) * mx                 # larger = nearer the goal the team attacks
    outfield = [i for i in np.where(ok)[0] if i != gk]
    if car == gk:
        out["carrier_depth"], out["carrier_is_gk"] = 0.0, 1.0
    else:
        n = len(outfield)
        out["carrier_depth"] = float(np.mean(depth[outfield] < depth[car])) * n / max(n - 1, 1)
        out["carrier_is_gk"] = 0.0
    out["carrier_width"] = float(abs(my[car]) / HALF_WIDTH)
    return out


# ---------------------------------------------------------------- part A: momentum of the match (v4)

def momentum(tracking, p0):
    """Where the ball has been over the last 10 minutes (clock time; frames with the ball in play only), seen by the
    team on the ball at the cutoff (p0), x towards the goal it attacks:
      momentum_10  mean ball x (+52.5 m = the goal p0 attacks, -52.5 m = its own goal)
      third_10     share of those frames with the ball in p0's attacking third minus share in its defensive third
    NaN if there is no such frame. Each match left out once (experiments/v4_evaluation.py), as 2 more columns of part A:
    mean single-match F1 (hybrid decoding) 0.661 -> 0.669, better in 5 of 6 matches. The coefficients are negative
    from about 10 s on: after a long spell in the opponents' half the team on the ball is a little less likely to
    keep it 20-40 s later (attacks end with a shot, a cross or a lost ball)."""
    team, opp = ("home", "away") if int(p0) == 1 else ("away", "home")
    act = np.asarray(tracking["active"], bool)
    c = len(act) - 1
    sign = attack_sign(np.asarray(tracking[team], float), np.asarray(tracking[opp], float))
    bx = sign * np.asarray(tracking["ball"], float)[:, 0]
    a = max(0, c + 1 - MOMENTUM_FRAMES)
    third = np.where(np.isfinite(bx), (bx > THIRD_X).astype(float) - (bx < -THIRD_X), np.nan)

    def mean_in_play(x):
        v = x[a:c + 1][act[a:c + 1]]
        v = v[np.isfinite(v)]
        return float(v.mean()) if len(v) else np.nan
    return {"momentum_10": mean_in_play(bx), "third_10": mean_in_play(third)}


# ---------------------------------------------------------------- part A: design and probabilities

def names_of(w):
    names = {"load": [str(s) for s in w["names_load"]], "rest": [str(s) for s in w["names_rest"]],
             "role": [str(s) for s in w["names_role"]]}
    if int(w.get("use_plus", 0)):
        names["plus"] = [str(s) for s in w["names_plus"]]
    if int(w.get("use_momentum", 0)):
        names["momentum"] = [str(s) for s in w["names_momentum"]]
    return names


def _prep(X, w, block):
    X = np.where(np.isfinite(X), X, np.nan)
    return (np.where(np.isnan(X), w[f"{block}_median"], X) - w[f"{block}_mean"]) / w[f"{block}_scale"]


def design(raw, w):
    """raw: dict block -> 2-D array (rows x variables, in the order of names_of(w)). Returns the matrix of part A:
    [load | rest or principal components | plus | role | momentum]."""
    cols = []
    if int(w["use_load"]):
        cols.append(_prep(raw["load"], w, "load"))
    z = _prep(raw["rest"], w, "rest")
    if int(w["use_pca"]):
        z = (z - w["pca_mean"]) @ w["pca_V"] / w["pca_sd"]
    cols.append(z)
    if int(w.get("use_plus", 0)):
        cols.append(_prep(raw["plus"], w, "plus"))
    if int(w["use_role"]):
        cols.append(_prep(raw["role"], w, "role"))
    if int(w.get("use_momentum", 0)):
        cols.append(_prep(raw["momentum"], w, "momentum"))
    return np.column_stack(cols)


def probabilities(Z, w):
    logit = np.clip(Z @ w["coef"].T + w["intercept"], -30, 30)
    return 1 / (1 + np.exp(-logit))


# ---------------------------------------------------------------- part C: decoding

def decode(Q, n):
    """Q: (windows, 40) probabilities of keeping; n: (windows,) number of changes. Returns (windows, 40) booleans
    (True = the team on the ball at the cutoff keeps the second): the sequence with exactly n changes that maximises
    the expected number of seconds right (sum of q for 'keep', 1 - q for 'lose')."""
    Q = np.atleast_2d(np.asarray(Q, float))
    n = np.atleast_1d(np.asarray(n, int))
    N, T = Q.shape
    K = int(n.max()) if len(n) else 0
    reward = np.stack([1 - Q, Q], axis=2)
    neg = -1e18
    dp = np.full((N, K + 1, 2), neg)
    dp[:, 0, :] = reward[:, 0, :]
    back = np.zeros((N, T, K + 1, 2), dtype=np.int8)
    for b in range(1, T):
        new = np.full_like(dp, neg)
        for lab in (0, 1):
            stay = dp[:, :, lab]
            change = np.concatenate([np.full((N, 1), neg), dp[:, :-1, 1 - lab]], axis=1)
            pick = change > stay
            new[:, :, lab] = np.where(pick, change, stay) + reward[:, b, lab][:, None]
            back[:, b, :, lab] = pick
        dp = new
    rows = np.arange(N)
    lab = np.argmax(dp[rows, n, :], axis=1)
    k = n.copy()
    keep = np.zeros((N, T), bool)
    for b in range(T - 1, -1, -1):
        keep[:, b] = lab == 1
        ch = back[rows, b, k, lab].astype(bool) if b > 0 else np.zeros(N, bool)
        k = np.where(ch, k - 1, k)
        lab = np.where(ch, 1 - lab, lab)
    return keep


def decode_hybrid(q, n):
    """Hybrid decoding (final model). q: (40,) probabilities of keeping; n: number of changes. Returns (40,) booleans.
    The first change goes at the first second where q drops below a time-varying threshold (0.58 for seconds 1-10,
    0.56 for 11-25, 0.55 for 26-40; 0.5 in the 14 Dec version); the other n - 1 changes are placed after it by decode(),
    with that second fixed to 'lose'. With n = 0, or no second below the threshold, it is decode(). Why: decode() puts the changes where q is
    lowest, which is usually late in the window, so it announced the first change too late. Each match left out once
    (experiments/load_savitzky_golay.py): mean single-match F1 0.662 -> 0.666 with the 13 Dec weights, better in 5 of 6."""
    q = np.asarray(q, float).ravel()
    n = int(n)
    keep = decode(q[None], [n])[0]
    below = np.flatnonzero(q < np.where(np.arange(len(q)) < 10, 0.58, np.where(np.arange(len(q)) < 25, 0.56, 0.55)))   # 19 Dec: threshold by second
    if n == 0 or len(below) == 0:
        return keep
    first = int(below[0])
    out = np.ones(len(q), bool)
    out[first:] = False
    rest = min(n - 1, len(q) - 1 - first)
    if rest > 0:
        tail = 1 - q[first:]            # after the first change the team on the ball is the other one
        tail[0] = 1e6                   # the first second after the change stays 'lose'
        out[first:] = ~decode(tail[None], [rest])[0]
    return out


def frame_labels(keep, p0):
    """(windows, 40) keep booleans -> (windows, 1000) labels 1 = Home, 2 = Away."""
    p0 = np.atleast_1d(np.asarray(p0, int))
    return np.repeat(np.where(keep, p0[:, None], 3 - p0[:, None]), FPS, axis=1).astype(np.int64)
