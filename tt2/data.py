"""
Team Tech 2: reading the matches and building one set of arrays per half.

The XML readers and the cache layout are copied unchanged from the Team Tech 1 script (team_tech1_mila1.py,
cells 1–11), so the cache written by that script is reused here and vice versa. That script cannot be imported:
importing it would run the whole Team Tech 1 analysis.

What a built match contains (see `build_match`):
- per half: ball (cleaned), possession (1 = Home, 2 = Away), ball in play, player positions and velocities,
  effort40 and high-speed seconds, attacking direction of each team;
- the table of all passes (every DFL `Play`, also those inside throw-ins, free kicks, corners, goal kicks and
  kick-offs), synchronised with the tracking and with a refined kick frame;
- the goals (for the score).
"""
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from . import config as cfg

SIDES = ("Home", "Away")
OTHER = {"Home": "Away", "Away": "Home"}


# ============================================================== readers copied from Team Tech 1 (cells 1–11)

def xml_path(match, kind):
    # Path of the XML file of `match` whose name contains `kind` (TT1: xml)
    for path in sorted(cfg.DATA_DIR.iterdir()):
        if f"DFL-MAT-{match}" in path.name and kind in path.name and path.name.endswith(".xml"):
            return path
    raise FileNotFoundError(f"No {kind} file for {match} in {cfg.DATA_DIR}")


def read_match_info(path):
    # General data of the match + one row per player of both rosters (TT1 cell 5, unchanged)
    root = ET.parse(path).getroot()
    mi = root.find("MatchInformation")
    g, env = mi.find("General").attrib, mi.find("Environment").attrib
    info = {"match": g["MatchId"].replace("DFL-MAT-", ""), "competition": g["CompetitionName"],
            "matchday": int(g["MatchDay"]), "home": g["HomeTeamName"], "away": g["GuestTeamName"],
            "home_id": g["HomeTeamId"], "away_id": g["GuestTeamId"], "result": g["Result"],
            "kickoff_utc": g["KickoffTime"], "pitch_x": float(env["PitchX"]), "pitch_y": float(env["PitchY"])}
    rows = []
    for team in mi.find("Teams").findall("Team"):
        side = "Home" if team.get("Role") == "home" else "Away"
        for p in team.find("Players").findall("Player"):
            rows.append({"PersonId": p.get("PersonId"), "player": p.get("Shortname"), "shirt": int(p.get("ShirtNumber")),
                         "position": p.get("PlayingPosition"), "starting": p.get("Starting") == "true",
                         "TeamId": team.get("TeamId"), "team": team.get("TeamName"), "side": side,
                         "lineup": team.get("LineUp")})
    return info, pd.DataFrame(rows)


def load_raw_positions(path):
    # One row per <Frame> of both halves; the FrameSet tag gives half, team and person (TT1 cell 7, unchanged)
    cols = {k: [] for k in ("GameSection", "TeamId", "PersonId", "N", "T", "X", "Y", "Z", "D", "S", "A", "M",
                            "BallPossession", "BallStatus")}
    current = None
    for event, el in ET.iterparse(path, events=("start", "end")):
        if event == "start" and el.tag == "FrameSet":
            current = (el.get("GameSection"), el.get("TeamId"), el.get("PersonId"))
        elif event == "end" and el.tag == "Frame":
            a = el.attrib
            for k, v in zip(("GameSection", "TeamId", "PersonId"), current):
                cols[k].append(v)
            cols["N"].append(int(a["N"])); cols["T"].append(a["T"])
            cols["X"].append(float(a["X"])); cols["Y"].append(float(a["Y"]))
            cols["Z"].append(float(a["Z"]) if "Z" in a else np.nan)
            cols["D"].append(float(a["D"])); cols["S"].append(float(a["S"])); cols["A"].append(float(a["A"]))
            cols["M"].append(int(a["M"]))
            cols["BallPossession"].append(a.get("BallPossession")); cols["BallStatus"].append(a.get("BallStatus"))
            el.clear()
        elif event == "end" and el.tag == "FrameSet":
            el.clear()
    df = pd.DataFrame(cols)
    for k in ("GameSection", "TeamId", "PersonId", "BallPossession", "BallStatus"):
        df[k] = df[k].astype("category")
    df["N"] = df["N"].astype("int32")
    df["M"] = df["M"].astype("int16")
    for k in ("Z", "D", "S", "A"):
        df[k] = df[k].astype("float32")
    df["T"] = pd.to_datetime(df["T"], utc=True, format="ISO8601")
    return df


def load_raw_events(path):
    # One row per <Event>, in file order; type = first child tag, subtype = its first child tag (TT1 cell 9, unchanged)
    rows = []
    root = ET.parse(path).getroot()
    for i, ev in enumerate(root.iter("Event")):
        child = ev[0] if len(ev) else None
        sub = child[0] if child is not None and len(child) else None
        attrs = dict(child.attrib) if child is not None else {}
        shot = next(ev.iter("ShotAtGoal"), None)   # also inside a Penalty event
        shot_result = shot[0].tag if shot is not None and len(shot) else None
        rows.append({
            "file_order": i, "EventId": ev.get("EventId"), "EventTime_raw": ev.get("EventTime"),
            "x_event": float(ev.get("X-Position")) if ev.get("X-Position") else np.nan,
            "y_event": float(ev.get("Y-Position")) if ev.get("Y-Position") else np.nan,
            "type": child.tag if child is not None else None,
            "subtype": sub.tag if sub is not None else None,
            "GameSection": attrs.get("GameSection"),
            "Team": attrs.get("Team") or (sub.get("Team") if sub is not None else None),
            "Player": attrs.get("Player") or (sub.get("Player") if sub is not None else None),
            "attributes": json.dumps(attrs, ensure_ascii=False),
            "shot_result": shot_result,
            "shot_team": shot.get("Team") if shot is not None else None,
            "shot_player": shot.get("Player") if shot is not None else None,
        })
    return pd.DataFrame(rows)


def cache_path(match, what):
    return cfg.CACHE_DIR / f"{match}_{what}.parquet"


def load_match(match):
    # Positions, events, roster and match information of one match (TT1 cell 11: from the cache if available)
    cfg.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    files = {w: cache_path(match, w) for w in ("positions", "events", "roster")}
    info_file = cfg.CACHE_DIR / f"{match}_info.json"
    if all(f.exists() for f in files.values()) and info_file.exists():
        info = json.loads(info_file.read_text(encoding="utf-8"))
        events = pd.read_parquet(files["events"])
        if "shot_result" not in events.columns:   # older cache: re-read the (small) events file only
            events = load_raw_events(xml_path(match, "events_raw"))
            events.to_parquet(files["events"])
        return pd.read_parquet(files["positions"]), events, pd.read_parquet(files["roster"]), info
    print(f"{match}: reading the XML files (a few minutes, only the first time)")
    info, roster = read_match_info(xml_path(match, "matchinformation"))
    events = load_raw_events(xml_path(match, "events_raw"))
    positions = load_raw_positions(xml_path(match, "positions_raw"))
    positions.to_parquet(files["positions"]); events.to_parquet(files["events"]); roster.to_parquet(files["roster"])
    info_file.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return positions, events, roster, info


# ============================================================== cache of derived tables

def _same_params(meta, params):
    return meta.exists() and json.loads(meta.read_text()) == json.loads(json.dumps(params))


def cached_table(match, name, params, build):
    # A derived table, recomputed only when its parameters change (same idea as TT1 `cached`)
    f = cache_path(match, name)
    meta = f.with_name(f.stem + "_params.json")
    if f.exists() and _same_params(meta, params):
        return pd.read_parquet(f)
    df = build()
    df.to_parquet(f)
    meta.write_text(json.dumps(params))
    return df


def cached_windows(match, name, params, build):
    # Forecast windows: a table of features plus an (n, 1000) array of future possession labels
    f = cache_path(match, name)
    labels = f.with_suffix(".npy")
    meta = f.with_name(f.stem + "_params.json")
    if f.exists() and labels.exists() and _same_params(meta, params):
        return pd.read_parquet(f), np.load(labels)
    df, y = build()
    df.to_parquet(f)
    np.save(labels, y)
    meta.write_text(json.dumps(params))
    return df, y


def save_table(df, name, index=False):
    cfg.OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = cfg.OUT_DIR / f"{name}.csv"
    df.to_csv(path, index=index)
    print(f"saved {path}")
    return df


# ============================================================== tracking helpers

def interpolate_gaps(arr, max_len):
    # Linear interpolation of NaN runs of at most `max_len` frames with valid values on both sides (each column)
    out = arr.copy()
    for c in range(out.shape[1]):
        v = out[:, c]                                   # a view: changes go into `out`
        idx = np.flatnonzero(np.isnan(v))
        if len(idx) == 0 or len(idx) == len(v):
            continue
        starts = idx[np.r_[True, np.diff(idx) > 1]]
        ends = idx[np.r_[np.diff(idx) > 1, True]]
        for a, b in zip(starts, ends):
            if b - a + 1 <= max_len and a > 0 and b < len(v) - 1:
                v[a:b + 1] = np.interp(np.arange(a, b + 1), [a - 1, b + 1], [v[a - 1], v[b + 1]])
    return out


def clean_ball(xyz, active):
    """
    Ball positions without live-play tracking errors (PROPOSAL, to be reviewed by the team).

    A jump is a one-frame step longer than BALL_MAX_SPEED * DT (2 m), as in TT1 check 12. A jump with the ball dead
    within ±BALL_DEAD_NEAR frames is a restart and is kept. Two live-play jumps less than BALL_SPIKE_MAX frames apart
    delimit a spike: the frames in between are removed. Gaps up to BALL_INTERP_MAX frames are then interpolated.
    An isolated live-play jump is only counted, not changed.
    """
    with np.errstate(invalid="ignore"):
        step = np.r_[0.0, np.hypot(np.diff(xyz[:, 0]), np.diff(xyz[:, 1]))]
        jump = step > cfg.BALL_MAX_SPEED * cfg.DT
    k = cfg.BALL_DEAD_NEAR
    dead_near = np.convolve((~active).astype(int), np.ones(2 * k + 1, dtype=int), mode="same") > 0
    live = np.flatnonzero(jump & ~dead_near)
    bad = np.zeros(len(xyz), dtype=bool)
    for a, b in zip(live[:-1], live[1:]):
        if b - a <= cfg.BALL_SPIKE_MAX:
            bad[a:b] = True
    out = xyz.copy()
    out[bad] = np.nan
    out = interpolate_gaps(out, cfg.BALL_INTERP_MAX)
    log = {"ball jumps at restarts": int((jump & dead_near).sum()), "ball jumps in live play": int(len(live)),
           "ball frames removed (spikes)": int(bad.sum()),
           "ball frames without x, y after cleaning": int(np.isnan(out[:, 0]).sum())}
    return out, log


def sg_velocity(xy):
    # Savitzky–Golay velocity (TT1 method, 13 frames, degree 2) on each continuous piece of track.
    # A piece ends at a missing frame or at a jump (step faster than PLAYER_MAX_SPEED). Pieces shorter than the
    # window get no velocity. Unlike TT1 step 2, frozen positions (type B) are not removed here.
    n_frames, n_players, _ = xy.shape
    vel = np.full_like(xy, np.nan)
    thr = cfg.PLAYER_MAX_SPEED * cfg.DT
    for j in range(n_players):
        x, y = xy[:, j, 0], xy[:, j, 1]
        ok = np.isfinite(x) & np.isfinite(y)
        brk = np.ones(n_frames, dtype=bool)
        with np.errstate(invalid="ignore"):
            brk[1:] = ~(ok[1:] & ok[:-1]) | (np.hypot(np.diff(x), np.diff(y)) > thr)
        starts = np.flatnonzero(ok & brk)
        for a, b in zip(starts, np.r_[starts[1:], n_frames]):
            missing = np.flatnonzero(~ok[a:b])
            if len(missing):
                b = a + missing[0]
            if b - a >= cfg.SG_WINDOW:
                for c, s in ((0, x), (1, y)):
                    vel[a:b, j, c] = savgol_filter(s[a:b], cfg.SG_WINDOW, cfg.SG_ORDER, deriv=1, delta=cfg.DT,
                                                   mode="nearest")
    return vel


def rolling_sum(a, frames):
    # Sum over the last `frames` frames (current frame included), along axis 0
    cs = np.cumsum(a, axis=0)
    out = cs.copy()
    out[frames:] -= cs[:-frames]
    return out


def effort40(xy):
    """
    effort40 as defined by the course (Week 7 guide, adapted from Mortensen & Bornn 2020):
    s_k = |x_k − x_{k−1}| / dt,  a_k = (s_k − s_{k−1}) / dt,  effort = Σ |a_k| dt over the last 1,000 frames.
    Steps faster than PLAYER_MAX_SPEED (tracking jumps) are not valid samples. Returns (effort, coverage).
    """
    n_players = xy.shape[1]
    with np.errstate(invalid="ignore"):
        step = np.hypot(np.diff(xy[..., 0], axis=0), np.diff(xy[..., 1], axis=0))
        step[step > cfg.PLAYER_MAX_SPEED * cfg.DT] = np.nan
    speed = np.vstack([np.full((1, n_players), np.nan), step / cfg.DT])
    acc = np.vstack([np.full((1, n_players), np.nan), np.diff(speed, axis=0) / cfg.DT])
    contrib = np.abs(acc) * cfg.DT
    valid = np.isfinite(contrib)
    effort = rolling_sum(np.where(valid, contrib, 0.0), cfg.EFFORT_FRAMES)
    coverage = rolling_sum(valid.astype(float), cfg.EFFORT_FRAMES) / cfg.EFFORT_FRAMES
    return effort, coverage


def high_speed_seconds(vel):
    # Seconds above HIGH_SPEED in the last 40 s (Savitzky–Golay speed)
    with np.errstate(invalid="ignore"):
        fast = np.hypot(vel[..., 0], vel[..., 1]) > cfg.HIGH_SPEED
    return rolling_sum(fast.astype(float), cfg.EFFORT_FRAMES) * cfg.DT


# ============================================================== per-half arrays

@dataclass
class Half:
    name: str
    n: np.ndarray                 # frame numbers N (one per ball frame)
    t: np.ndarray                 # UTC time of each frame (datetime64[ns], without time zone)
    ball: np.ndarray              # (F, 3) ball x, y, z after cleaning (NaN where unknown)
    ball_raw: np.ndarray          # (F, 3) ball as tracked
    ball_speed: np.ndarray        # (F,) ball speed from the cleaned positions (m/s)
    possession: np.ndarray        # (F,) 1 = Home, 2 = Away, 0 = unavailable
    active: np.ndarray            # (F,) ball in play
    ids: dict                     # side -> list of PersonId, the columns of the player arrays
    col: dict                     # side -> {PersonId: column}
    xy: dict                      # side -> (F, P, 2) positions, NaN when the player is not tracked
    vel: dict                     # side -> (F, P, 2) velocity
    effort40: dict                # side -> (F, P)
    coverage40: dict              # side -> (F, P) share of valid samples in effort40
    high_speed40: dict            # side -> (F, P) seconds above HIGH_SPEED in the last 40 s
    attack: dict                  # side -> +1 if the team attacks towards +x in this half, else −1
    gk_cols: dict                 # side -> columns of goalkeepers
    ball_log: dict = field(default_factory=dict)


def build_half(pos, side_of, gk_ids, half):
    p = pos[pos["GameSection"].astype(str) == half]
    team = p["TeamId"].astype(str)
    b = p[team == "BALL"].sort_values("N").drop_duplicates("N")
    n = b["N"].to_numpy()
    t = b["T"].dt.tz_convert(None).to_numpy()
    ball_raw = b[["X", "Y", "Z"]].to_numpy(dtype=float)
    possession = pd.to_numeric(b["BallPossession"].astype(str), errors="coerce").fillna(0).astype(int).to_numpy()
    active = b["BallStatus"].astype(str).eq("1").to_numpy()
    ball, log = clean_ball(ball_raw, active)
    with np.errstate(invalid="ignore"):
        ball_speed = np.r_[np.nan, np.hypot(np.diff(ball[:, 0]), np.diff(ball[:, 1]))] / cfg.DT

    pl = p[~team.isin(["BALL", "referee"])]
    pid = pl["PersonId"].astype(str)
    side = pid.map(side_of)
    ids, col, xy, vel, eff, cov, hs, attack, gk_cols = {}, {}, {}, {}, {}, {}, {}, {}, {}
    for s in SIDES:
        q = pl[(side == s).to_numpy()]
        qid = q["PersonId"].astype(str).to_numpy()
        ids[s] = sorted(set(qid))
        col[s] = {i: j for j, i in enumerate(ids[s])}
        cols = pd.Index(ids[s]).get_indexer(qid)
        qn = q["N"].to_numpy()
        fi = np.searchsorted(n, qn)
        ok = (fi < len(n)) & (n[np.minimum(fi, len(n) - 1)] == qn)
        arr = np.full((len(n), len(ids[s]), 2), np.nan)
        arr[fi[ok], cols[ok], 0] = q["X"].to_numpy(dtype=float)[ok]
        arr[fi[ok], cols[ok], 1] = q["Y"].to_numpy(dtype=float)[ok]
        xy[s] = arr
        vel[s] = sg_velocity(arr)
        eff[s], cov[s] = effort40(arr)
        hs[s] = high_speed_seconds(vel[s])
        gk_cols[s] = [col[s][i] for i in ids[s] if i in gk_ids]
        # attacking direction: the goalkeeper's mean x shows which goal the team defends (TT1 check 16)
        with np.errstate(invalid="ignore"):
            x_def = np.nanmean(arr[:, gk_cols[s], 0]) if gk_cols[s] else np.nanmean(arr[..., 0])
        attack[s] = 1 if x_def < 0 else -1
    return Half(name=half, n=n, t=t, ball=ball, ball_raw=ball_raw, ball_speed=ball_speed, possession=possession,
                active=active, ids=ids, col=col, xy=xy, vel=vel, effort40=eff, coverage40=cov, high_speed40=hs,
                attack=attack, gk_cols=gk_cols, ball_log=log)


def sync_to_frames(times_utc, halves):
    # Half and frame index of UTC event times, from the ball's timestamps (TT1 `event_frames`; None outside the halves)
    tv = times_utc.dt.tz_convert(None).to_numpy()
    half = np.full(len(tv), None, dtype=object)
    fi = np.full(len(tv), -1, dtype=int)
    for h in halves.values():
        inside = (tv >= h.t[0]) & (tv <= h.t[-1])
        idx = np.clip(np.searchsorted(h.t, tv[inside]), 0, len(h.t) - 1)
        half[inside] = h.name
        fi[inside] = idx
    return half, fi


# ============================================================== passes

def load_passes(match, info, roster):
    """
    Every DFL `Play` (Pass or Cross), also when it is inside a set piece (ThrowIn, FreeKick, CornerKick, GoalKick,
    KickOff). The Team Tech 1 event table keeps only the attributes of the first child of each event, so the
    attributes of a Play inside a set piece are read here directly from the XML.
    """
    root = ET.parse(xml_path(match, "events_raw")).getroot()
    rows = []
    for ev in root.iter("Event"):
        if not len(ev):
            continue
        top = ev[0]
        for play in ev.iter("Play"):
            a = play.attrib
            rows.append({
                "EventId": ev.get("EventId"), "EventTime_raw": ev.get("EventTime"),
                "x_event": float(ev.get("X-Position")) - cfg.HALF_L if ev.get("X-Position") else np.nan,
                "y_event": float(ev.get("Y-Position")) - cfg.HALF_W if ev.get("Y-Position") else np.nan,
                "restart": "OpenPlay" if top.tag == "Play" else top.tag,
                "kind": play[0].tag if len(play) else None,
                "team_id": a.get("Team"), "player": a.get("Player"), "recipient": a.get("Recipient"),
                "evaluation": a.get("Evaluation"), "height": a.get("Height"), "distance_class": a.get("Distance"),
                "play_angle": float(a["PlayAngle"]) if a.get("PlayAngle") else np.nan,
                "from_open_play": a.get("FromOpenPlay") == "true",
            })
    df = pd.DataFrame(rows)
    side_of_team = {info["home_id"]: "Home", info["away_id"]: "Away"}
    side_of_player = roster.set_index("PersonId")["side"]
    df["side"] = df["team_id"].map(side_of_team)
    # Recipient: for unsuccessful passes it is the opponent who got the ball -> diagnostics only, never a feature
    df["recipient_side"] = df["recipient"].map(side_of_player)
    df["failed"] = (df["evaluation"] == "unsuccessful").astype(int)
    df["time_utc"] = pd.to_datetime(df["EventTime_raw"], utc=True, format="ISO8601")
    df = df[df["evaluation"].notna() & df["side"].notna() & df["player"].notna()]
    return df.sort_values("time_utc").reset_index(drop=True)


def refine_kick(h, side, col, fi):
    # Kick frame: within ±KICK_SEARCH frames of the event, the frame where the ball speeds up most over the next
    # 3 frames while the passer is within KICK_BALL_DIST of the ball. Falls back to the event frame.
    lo, hi = max(fi - cfg.KICK_SEARCH, 1), min(fi + cfg.KICK_SEARCH, len(h.n) - 4)
    if col < 0 or hi <= lo:
        return fi, False
    ks = np.arange(lo, hi)
    gain = h.ball_speed[ks + 3] - h.ball_speed[ks]
    pxy = h.xy[side][ks, col]
    with np.errstate(invalid="ignore"):
        near = np.hypot(pxy[:, 0] - h.ball[ks, 0], pxy[:, 1] - h.ball[ks, 1]) < cfg.KICK_BALL_DIST
    gain = np.where(near & np.isfinite(gain), gain, -np.inf)
    if not np.isfinite(gain.max()):
        return fi, False
    return int(ks[np.argmax(gain)]), True


# ============================================================== the whole match

@dataclass
class Match:
    name: str
    info: dict
    roster: pd.DataFrame
    halves: dict                  # half name -> Half
    offset: dict                  # half name -> index of its first frame in the match timeline
    passes: pd.DataFrame
    goals: pd.DataFrame           # side, half, fi, g (frame index in the match timeline)

    def timeline(self, attr):
        # One array over the whole match (first half, then second half)
        return np.concatenate([getattr(self.halves[h], attr) for h in cfg.HALVES])


def build_match(match):
    pos, events, roster, info = load_match(match)
    side_of = roster.set_index("PersonId")["side"].to_dict()
    gk_ids = set(roster.loc[roster["position"] == "TW", "PersonId"])
    halves = {h: build_half(pos, side_of, gk_ids, h) for h in cfg.HALVES}
    del pos
    offset = {cfg.HALVES[0]: 0, cfg.HALVES[1]: len(halves[cfg.HALVES[0]].n)}

    passes = load_passes(match, info, roster)
    passes["half"], passes["fi_event"] = sync_to_frames(passes["time_utc"], halves)
    passes = passes[passes["half"].notna()].reset_index(drop=True)
    kick, refined = [], []
    for r in passes.itertuples(index=False):
        h = halves[r.half]
        k, ok = refine_kick(h, r.side, h.col[r.side].get(r.player, -1), int(r.fi_event))
        kick.append(k); refined.append(ok)
    passes["fi"], passes["kick_refined"] = kick, refined
    passes["g"] = passes["half"].map(offset) + passes["fi"]

    e = events[(events["type"] != "Delete") & (events["shot_result"] == "SuccessfulShot")].copy()
    e["time_utc"] = pd.to_datetime(e["EventTime_raw"], utc=True, format="ISO8601")
    e["half"], e["fi"] = sync_to_frames(e["time_utc"], halves)
    e = e[e["half"].notna()]
    team_side = {info["home_id"]: "Home", info["away_id"]: "Away"}
    goals = pd.DataFrame({"side": e["shot_team"].map(team_side).to_numpy(), "half": e["half"].to_numpy(),
                          "fi": e["fi"].to_numpy()})
    goals["g"] = goals["half"].map(offset) + goals["fi"]
    return Match(name=match, info=info, roster=roster, halves=halves, offset=offset, passes=passes, goals=goals)
