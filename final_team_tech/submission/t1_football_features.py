"""
[TASK 1, 13 Dec, Elena's list] More football information for part A of the
two-step model ("where"). NumPy only; everything comes from the Codabench `tracking` history up to the cutoff (the
kit's prefix() already keeps only events whose event time AND availability time are <= the cutoff, and only the
current half). View of the team on the ball at the cutoff, P; the other team is D.

"Age" = seconds between the event and the cutoff, capped at AGE_CAP (= the value when there is none in the last
AGE_CAP seconds). "Team" = +1 if P did it, -1 if D did it, 0 if there is none in the last AGE_CAP seconds.
"Since the start of the half" = every event of the history (the history holds the current half only).

Duels (TacklingGame)
  duel_age                 age of the last duel
  duel_win_share_P         share of the duels of the half won by P (0.5 if none; D's share = 1 - this)
  duels_10s/_20s/_30s      duels in the last 10 / 20 / 30 s
  duel_poss_changes_30s    duels of the last 30 s marked PossessionChange = true
Clearance (OtherBallAction with DefensiveClearance)
  clearance_age
Ball claiming (BallClaiming: interception, ball claimed, ball held)
  claim_age, claim_team
Passes (Play) of the half, per team: share of high passes (Height = high), of long passes (Distance = long) and of
short passes (Distance = short; medium = the rest). 0.5 / 1/3 if a team has no pass yet.
  high_pass_share_P/_D, long_pass_share_P/_D, short_pass_share_P/_D
Shots (ShotAtGoal) of the half: shots_P, shots_D
Possession of the half: poss_share_half_P (frames with the ball in play and a known team; D = 1 - this)
Cross: a Play with a Rotation attribute or FlatCross = true. Codabench's events do not say "cross"; on the raw DFL
  files of the 6 matches this rule finds all 123 crosses plus 34 other passes (78 % are crosses).
  cross_age, cross_team
Goalkeeper distribution (Play with GoalKeeperAction = throwOut or punt): gk_dist_age, gk_dist_team
Dribbling (TacklingGame with DribbleEvaluation; the dribbler is the player with ball control):
  dribble_age, dribble_team, dribble_success (+1 successful, -1 unsuccessful, 0 none)
Set pieces of the half: corners_P, corners_D; free kicks taken beyond the attacking three-quarter line (the last
  quarter of the pitch towards the goal the taking team attacks, |x| >= 26.25 m on that side; ball position at the
  free kick, nearest tracked frame within 2 s): fk_att_P, fk_att_D
pass_shares() (used by the "_plus" variants of the submission, forecast_model.py): long_pass_share_P and
  short_pass_share_P only, computed exactly as in football_features(); the rest of this file is for the tests.
Shape: hull_area_P, hull_area_D = area (m^2) of the convex hull of the outfield players at the cutoff (goalkeeper =
  the deepest player). Length, width and the orientation of the main axis are already in t1_extra_features.py
  (blocks E and E2: length_P/_D, width_P/_D, pca_cos_P/_D).
"""
import json

import numpy as np

from tt2_features import HALF_L, attack_sign

AGE_CAP = 30.0
FK_LINE = HALF_L / 2                 # 26.25 m from the centre line = the last quarter of the pitch
NAMES = ["duel_age", "duel_win_share_P", "duels_10s", "duels_20s", "duels_30s", "duel_poss_changes_30s",
         "clearance_age", "claim_age", "claim_team",
         "high_pass_share_P", "high_pass_share_D", "long_pass_share_P", "long_pass_share_D",
         "short_pass_share_P", "short_pass_share_D", "shots_P", "shots_D", "poss_share_half_P",
         "cross_age", "cross_team", "gk_dist_age", "gk_dist_team", "dribble_age", "dribble_team", "dribble_success",
         "corners_P", "corners_D", "fk_att_P", "fk_att_D", "hull_area_P", "hull_area_D"]
SHAPE_FROM_EXTRA = ["length_P", "length_D", "width_P", "width_D", "pca_cos_P", "pca_cos_D"]

# second list (13 Dec, Elena): clearances of the last 5 minutes and the score
#   clearances_5min   OtherBallAction with DefensiveClearance in the last 300 s, both teams
#   goals_P, goals_D  goals of the current half so far, from the tracking: after a goal the ball restarts from the
#                     centre spot (first in-play frame after >= 15 s of dead ball, ball within 2 m of the centre, not
#                     the kick-off of the half); the team with the ball at the restart is the one that conceded.
#                     On the 6 matches this finds 14 of the 16 goals, side included; the 2 it misses have no restart
#                     after them in that half, so no window comes after them. The history holds the current half only:
#                     in the second half the goals of the first half are NOT known.
#   goal_diff_P       goals_P - goals_D
NAMES2 = ["clearances_5min", "goals_P", "goals_D", "goal_diff_P"]
RESTART_DEAD_S = 15.0
RESTART_CENTRE_M = 2.0


def club_sides(attrs, home_ids, away_ids):
    """DFL club id -> 1 (home) / 2 (away), from the players named in the events."""
    sides = {}
    for a in attrs:
        if "Player" in a and "Team" in a:
            if a["Player"] in home_ids:
                sides[a["Team"]] = 1
            elif a["Player"] in away_ids:
                sides[a["Team"]] = 2
    return sides


def hull_area(pts):
    """Area of the convex hull (monotone chain + shoelace)."""
    pts = np.unique(pts[np.isfinite(pts).all(axis=1)], axis=0)
    if len(pts) < 3:
        return np.nan
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    h = np.array(lower[:-1] + upper[:-1])
    return float(0.5 * abs(np.dot(h[:, 0], np.roll(h[:, 1], -1)) - np.dot(h[:, 1], np.roll(h[:, 0], -1))))


def pass_shares(tracking, p0):
    """long_pass_share_P, short_pass_share_P: shares of the passes (Play) of the half so far of the team on the ball
    (p0) with Distance = long / short (1/3 each if it has no pass yet). Same values as football_features()."""
    attrs = [json.loads(str(a)) if str(a) else {} for a, typ in
             zip(np.asarray(tracking["event_attributes"]), np.asarray(tracking["event_type"])) if str(typ) == "Play"]
    sides = club_sides([json.loads(str(a)) if str(a) else {} for a in np.asarray(tracking["event_attributes"])],
                       set(np.asarray(tracking["home_ids"]).tolist()), set(np.asarray(tracking["away_ids"]).tolist()))
    own = [a for a in attrs if a.get("Team") in sides and sides[a["Team"]] == p0]
    n = len(own)
    return {"long_pass_share_P": sum(a.get("Distance") == "long" for a in own) / n if n else 1 / 3,
            "short_pass_share_P": sum(a.get("Distance") == "short" for a in own) / n if n else 1 / 3}


def football_features(tracking, p0):
    f = {n: np.nan for n in NAMES}
    t_now = float(np.asarray(tracking["time"])[-1])
    types = [str(x) for x in np.asarray(tracking["event_type"])]
    et = np.asarray(tracking["event_time"], float)
    attrs = [json.loads(str(a)) if str(a) else {} for a in np.asarray(tracking["event_attributes"])]
    sides = club_sides(attrs, set(np.asarray(tracking["home_ids"]).tolist()),
                       set(np.asarray(tracking["away_ids"]).tolist()))
    team = lambda club: (1.0 if sides[club] == p0 else -1.0) if club in sides else 0.0
    age = lambda i: float(min(t_now - et[i], AGE_CAP))

    last = {}                                           # kind -> (index, team)
    duels_won = {1.0: 0, -1.0: 0}
    passes = {1.0: np.zeros(4), -1.0: np.zeros(4)}      # n, high, long, short
    shots = {1.0: 0, -1.0: 0}
    corners = {1.0: 0, -1.0: 0}
    fk_att = {1.0: 0, -1.0: 0}
    for k in ("duels_10s", "duels_20s", "duels_30s", "duel_poss_changes_30s"):
        f[k] = 0.0
    xy = {k: np.asarray(tracking[k], float) for k in ("home", "away")}
    P, D = ("home", "away") if p0 == 1 else ("away", "home")
    sign_P = attack_sign(xy[P], xy[D])                  # +1 if P attacks towards +x
    times = np.asarray(tracking["time"], float)
    ball = np.asarray(tracking["ball"], float)

    for i, (typ, a) in enumerate(zip(types, attrs)):
        ago = t_now - et[i]
        if typ == "TacklingGame":
            last["duel"] = (i, 0.0)
            w = team(a.get("WinnerTeam"))
            if w:
                duels_won[w] += 1
            for s in (10, 20, 30):
                if ago <= s:
                    f[f"duels_{s}s"] += 1
            if ago <= 30 and a.get("PossessionChange") == "true":
                f["duel_poss_changes_30s"] += 1
            if "DribbleEvaluation" in a:
                drib = a.get("WinnerTeam") if a.get("WinnerRole") == "withBallControl" else a.get("LoserTeam")
                last["dribble"] = (i, team(drib), 1.0 if a["DribbleEvaluation"] == "successful" else -1.0)
        elif typ == "OtherBallAction" and a.get("DefensiveClearance") == "true":
            last["clearance"] = (i, 0.0)
        elif typ == "BallClaiming":
            last["claim"] = (i, team(a.get("Team")))
        elif typ == "Play":
            s = team(a.get("Team"))
            if s:
                passes[s] += [1, a.get("Height") == "high", a.get("Distance") == "long", a.get("Distance") == "short"]
            if "Rotation" in a or a.get("FlatCross") == "true":
                last["cross"] = (i, s)
            if a.get("GoalKeeperAction") in ("throwOut", "punt"):
                last["gk_dist"] = (i, s)
        elif typ == "ShotAtGoal":
            s = team(a.get("Team"))
            if s:
                shots[s] += 1
        elif typ == "CornerKick":
            s = team(a.get("Team"))
            if s:
                corners[s] += 1
        elif typ == "FreeKick":
            s = team(a.get("Team"))
            if s:
                j = int(np.argmin(np.abs(times - et[i])))
                near = np.flatnonzero(np.isfinite(ball[:, 0]) & (np.abs(times - times[j]) <= 2.0))
                if len(near):
                    bx = ball[near[np.argmin(np.abs(near - j))], 0]
                    if s * sign_P * bx >= FK_LINE:         # beyond the attacking three-quarter line of the taking team
                        fk_att[s] += 1

    n_duels = duels_won[1.0] + duels_won[-1.0]
    f["duel_win_share_P"] = duels_won[1.0] / n_duels if n_duels else 0.5
    for kind in ("duel", "clearance", "claim", "cross", "gk_dist", "dribble"):
        if kind in last and t_now - et[last[kind][0]] <= AGE_CAP:
            f[f"{kind}_age"] = age(last[kind][0])
            if kind in ("claim", "cross", "gk_dist", "dribble"):
                f[f"{kind}_team"] = last[kind][1]
            if kind == "dribble":
                f["dribble_success"] = last[kind][2]
        else:
            f[f"{kind}_age"] = AGE_CAP
            if kind in ("claim", "cross", "gk_dist", "dribble"):
                f[f"{kind}_team"] = 0.0
            if kind == "dribble":
                f["dribble_success"] = 0.0
    for s, name in ((1.0, "P"), (-1.0, "D")):
        n, hi, lo, sh = passes[s]
        f[f"high_pass_share_{name}"] = hi / n if n else 0.5
        f[f"long_pass_share_{name}"] = lo / n if n else 1 / 3
        f[f"short_pass_share_{name}"] = sh / n if n else 1 / 3
        f[f"shots_{name}"] = float(shots[s])
        f[f"corners_{name}"] = float(corners[s])
        f[f"fk_att_{name}"] = float(fk_att[s])

    poss = np.asarray(tracking["possession"])
    ok = np.asarray(tracking["active"], bool) & np.isin(poss, (1, 2))
    f["poss_share_half_P"] = float((poss[ok] == p0).mean()) if ok.any() else 0.5

    # shape at the cutoff: outfield players (goalkeeper = deepest player in the team's attacking frame)
    for name, key, sgn in (("P", P, sign_P), ("D", D, -sign_P)):
        pts = xy[key][-1]
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts) >= 4:
            pts = pts[np.argsort(sgn * pts[:, 0])[1:]]
            f[f"hull_area_{name}"] = hull_area(pts)
    return f


def goals_conceded(tracking):
    """Sides (1 home, 2 away) that conceded, one per goal of the history (see NAMES2)."""
    act = np.asarray(tracking["active"], bool)
    ball = np.asarray(tracking["ball"], float)
    pos = np.asarray(tracking["possession"])
    t = np.asarray(tracking["time"], float)
    out = []
    for j in np.flatnonzero(act[1:] & ~act[:-1]) + 1:
        prev = np.flatnonzero(act[:j])
        if not len(prev) or t[j] - t[prev[-1]] < RESTART_DEAD_S:
            continue
        if np.isfinite(ball[j]).all() and np.abs(ball[j]).max() < RESTART_CENTRE_M:
            k = np.flatnonzero(np.isin(pos[j:j + 50], (1, 2)))
            if len(k):
                out.append(int(pos[j + k[0]]))
    return out


def more_features(tracking, p0):
    t_now = float(np.asarray(tracking["time"])[-1])
    types = [str(x) for x in np.asarray(tracking["event_type"])]
    et = np.asarray(tracking["event_time"], float)
    attrs = [json.loads(str(a)) if str(a) else {} for a in np.asarray(tracking["event_attributes"])]
    f = {"clearances_5min": float(sum(1 for i, (typ, a) in enumerate(zip(types, attrs))
                                      if typ == "OtherBallAction" and a.get("DefensiveClearance") == "true"
                                      and t_now - et[i] <= 300))}
    conceded = goals_conceded(tracking)
    f["goals_P"] = float(sum(c != p0 for c in conceded))
    f["goals_D"] = float(sum(c == p0 for c in conceded))
    f["goal_diff_P"] = f["goals_P"] - f["goals_D"]
    return f
