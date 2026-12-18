"""New Task 1 variables (16 Dec). NumPy + json only, so the same code can run on Codabench.
All values are seen from the team on the ball at the cutoff (p0) and use only the history up to the cutoff."""
import json
import numpy as np

FPS = 25
SET_PIECES = {"ThrowIn", "FreeKick", "GoalKick", "CornerKick", "KickOff", "Penalty"}
NAMES = ["share_half", "share_10min", "tempo_half", "elapsed_min",
         "ev_tackles_10s", "ev_tackles_30s", "ev_tackle_won_P_30s", "ev_tackle_won_D_30s",
         "ev_plays_P_30s", "ev_plays_D_30s", "ev_unsucc_P_5min", "ev_unsucc_D_5min",
         "ev_last_play", "ev_last_tackle", "ev_last_claim", "ev_last_setpiece", "ev_last_other",
         "ev_last_long", "ev_last_high", "ev_last_by_P", "ev_since_last",
         "press_ball", "def_5m", "def_10m", "att_10m", "def_speed_to_ball"]


def _share(poss, act, p0):
    ok = act & (poss > 0)
    return float(np.mean(poss[ok] == p0)) if ok.sum() > FPS * 30 else np.nan


def _club_sides(tr):
    home = set(np.asarray(tr["home_ids"]).astype(str).tolist())
    away = set(np.asarray(tr["away_ids"]).astype(str).tolist())
    club = {}
    for a in tr["event_attributes"]:
        try:
            d = json.loads(str(a))
        except Exception:
            continue
        p, t = d.get("Player"), d.get("Team")
        if p and t and t not in club:
            if p in home:
                club[t] = 1
            elif p in away:
                club[t] = 2
    return club


def _velocity(xy, k=5):
    if len(xy) <= k:
        return np.zeros(xy.shape[1:])
    v = (xy[-1] - xy[-1 - k]) * FPS / k
    return np.nan_to_num(v)


def features(tr, p0):
    p0 = int(p0)
    out = dict.fromkeys(NAMES, np.nan)
    poss = np.asarray(tr["possession"])
    act = np.asarray(tr["active"], bool)
    n = len(poss)
    out["share_half"] = _share(poss, act, p0)
    out["share_10min"] = _share(poss[-10 * 60 * FPS:], act[-10 * 60 * FPS:], p0)
    ok = act & (poss > 0)
    both = ok[1:] & ok[:-1]
    mins = ok.sum() / FPS / 60
    out["tempo_half"] = float(np.sum((poss[1:] != poss[:-1]) & both) / mins) if mins > 0.5 else np.nan
    out["elapsed_min"] = n / FPS / 60

    # events
    t_now = float(tr["cutoff_time"]) if "cutoff_time" in tr else float(np.asarray(tr["time"])[-1])
    et = np.asarray(tr["event_time"], float)
    order = np.argsort(et, kind="stable")
    et = et[order]
    ty = np.asarray(tr["event_type"]).astype(str)[order]
    at = np.asarray(tr["event_attributes"]).astype(str)[order]
    club = _club_sides(tr)
    side_of = lambda c: club.get(c, 0)
    tack10 = tack30 = wonP = wonD = playsP = playsD = 0
    unsP = [0, 0]; unsD = [0, 0]
    for i in range(len(et)):
        age = t_now - et[i]
        if age > 300 or age < 0:
            continue
        try:
            d = json.loads(at[i])
        except Exception:
            d = {}
        if ty[i] == "TacklingGame":
            if age <= 10: tack10 += 1
            if age <= 30:
                tack30 += 1
                ws = side_of(d.get("WinnerTeam"))
                if ws == p0: wonP += 1
                elif ws: wonD += 1
        elif ty[i] == "Play":
            s = side_of(d.get("Team"))
            if age <= 30:
                if s == p0: playsP += 1
                elif s: playsD += 1
            ev = d.get("Evaluation", "")
            if ev:
                bad = int(ev == "unsuccessful")
                if s == p0: unsP[0] += bad; unsP[1] += 1
                elif s: unsD[0] += bad; unsD[1] += 1
    out.update(ev_tackles_10s=tack10, ev_tackles_30s=tack30, ev_tackle_won_P_30s=wonP, ev_tackle_won_D_30s=wonD,
               ev_plays_P_30s=playsP, ev_plays_D_30s=playsD,
               ev_unsucc_P_5min=unsP[0] / unsP[1] if unsP[1] else np.nan,
               ev_unsucc_D_5min=unsD[0] / unsD[1] if unsD[1] else np.nan)
    for k in ("ev_last_play", "ev_last_tackle", "ev_last_claim", "ev_last_setpiece", "ev_last_other",
              "ev_last_long", "ev_last_high", "ev_last_by_P"):
        out[k] = 0.0
    if len(et):
        j = len(et) - 1
        last = ty[j]
        try:
            d = json.loads(at[j])
        except Exception:
            d = {}
        key = ("ev_last_play" if last == "Play" else "ev_last_tackle" if last == "TacklingGame" else
               "ev_last_claim" if last == "BallClaiming" else "ev_last_setpiece" if last in SET_PIECES else
               "ev_last_other")
        out[key] = 1.0
        out["ev_last_long"] = float(d.get("Distance") == "long")
        out["ev_last_high"] = float(d.get("Height") == "high")
        s = side_of(d.get("Team") or d.get("WinnerTeam"))
        out["ev_last_by_P"] = float(s == p0) if s else 0.5
        out["ev_since_last"] = min(t_now - et[j], 60.0)
    else:
        out["ev_since_last"] = 60.0

    # pressure from tracking (time to intercept, Bekkers 2025 style, simplified)
    att = np.asarray(tr["home" if p0 == 1 else "away"], float)
    dfn = np.asarray(tr["away" if p0 == 1 else "home"], float)
    ball = np.asarray(tr["ball"], float)
    b = ball[-1]
    D = dfn[-1]; A = att[-1]
    vD = _velocity(dfn[-6:]) if len(dfn) > 6 else np.zeros_like(D)
    okD = np.isfinite(D).all(1)
    dist = np.linalg.norm(D - b, axis=1)
    distA = np.linalg.norm(A - b, axis=1)
    out["def_5m"] = float(np.sum((dist < 5) & okD))
    out["def_10m"] = float(np.sum((dist < 10) & okD))
    out["att_10m"] = float(np.sum((distA < 10) & np.isfinite(A).all(1)))
    tau_r, vmax, T, sigma = 0.7, 7.0, 1.5, 0.45
    p_list = []; toward = []
    for i in np.where(okD)[0]:
        pos = D[i] + vD[i] * tau_r
        tij = tau_r + np.linalg.norm(b - pos) / vmax
        p_list.append(1 / (1 + np.exp(-(np.pi / (np.sqrt(3) * sigma)) * (T - tij))))
        dvec = b - D[i]; nd = np.linalg.norm(dvec)
        if nd < 15 and nd > 0:
            toward.append(float(vD[i] @ dvec / nd))
    out["press_ball"] = float(1 - np.prod(1 - np.array(p_list))) if p_list else 0.0
    out["def_speed_to_ball"] = float(np.mean(toward)) if toward else 0.0
    return out
