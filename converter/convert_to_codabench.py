"""
Converter (Project plan, phase 1.1): our 6 DFL matches -> the exact Codabench / starting-kit data format.

For each match it writes, in data_codabench/<match>/ (same layout as the kit's public_data/):
  firstHalf.npz, secondHalf.npz   the tracking dictionary of each half (the arrays predict() receives)
  manifest.json                   the forecast windows (cutoffs) of each task
  reference/<task>_<half>.npz     the official-format targets of each window
  reference/manifest.json

How each array is built (every rule was checked against the official public match J03WMX):
  frame, time     DFL frame number N of the ball; seconds since the first frame of the half (from the timestamps T)
  home, away      (frames, players, 2) raw x, y; players in order of first appearance in the DFL file; NaN if absent
  ball            raw ball x, y
  possession      DFL BallPossession (1 = Home, 2 = Away, 0 = missing); active = DFL BallStatus == 1
  *_speed         distance moved since the previous frame / time step; only when the player is present and the
                  ball is in play in both frames (otherwise NaN)
  *_acceleration  change of speed / time step; only when the speed exists in both frames
  *_effort40      sum of |acceleration| x time step over the last 1,000 frames (only frames where it exists);
                  NaN when there is none; *_effort_coverage40 = share of those 1,000 frames where it exists
  control         exact Voronoi: each pitch point goes to the nearest player (real positions, also off the pitch),
                  cells cut at the 105 x 68 m pitch lines, goalkeepers included, missing players ignored;
                  NaN if two players stand on exactly the same spot. To save time it is computed only for the
                  frames of in-play spells of at least 80 s (the only frames a task 1 or task 2 window reads:
                  40 s of history and 40 s of target); it is NaN elsewhere
  events          every DFL event of the half except "Delete" records: time = CalculatedFrame for shots
                  (ShotAtGoal), EventTime for all other events, in seconds since the first frame; available time =
                  EventTime; type = first child element; attributes = its XML attributes as JSON; events before the
                  half's first frame are left out
Windows, tasks 1 and 2: every in-play spell of at least 80 s; cutoffs every 25 frames (1 s) from 999 frames after
the spell starts while the next 1,000 frames stay in play (40 s in play before and after each cutoff).
Targets: task 1 = possession of frames cutoff+1 ... cutoff+1000; task 2 = control of the same frames.
(Task 3 windows are added in Phase 5.)

Only the Python standard library and NumPy are used.
Run from the repository root:  python converter/convert_to_codabench.py [MATCH ...]     (default: all six, in parallel)
"""
import json
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paths import CODABENCH_DIR as OUT_DIR, DATA_DIR  # noqa: E402  (folders outside git: see paths.py)
MATCHES = ["J03WMX", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
HALVES = ["firstHalf", "secondHalf"]
HALF_L, HALF_W = 52.5, 34.0
PITCH = np.array([[-HALF_L, -HALF_W], [HALF_L, -HALF_W], [HALF_L, HALF_W], [-HALF_L, HALF_W]])
EFFORT_FRAMES = 1000
HORIZON = 1000
STEP = 25


def xml_file(match, kind):
    for p in sorted(DATA_DIR.iterdir()):
        if f"DFL-MAT-{match}" in p.name and kind in p.name and p.name.endswith(".xml"):
            return p
    raise FileNotFoundError(f"{kind} file for {match}")


def seconds(ts):
    return datetime.fromisoformat(ts).timestamp()


# ---------------------------------------------------------------- reading the DFL files

def read_teams(match):
    mi = ET.parse(xml_file(match, "matchinformation")).getroot().find("MatchInformation")
    side = {}
    for team in mi.find("Teams").findall("Team"):
        for p in team.find("Players").findall("Player"):
            side[p.get("PersonId")] = "home" if team.get("Role") == "home" else "away"
    return side


def read_positions(match):
    # {half: {"ball": {...}, "players": [(PersonId, N array, X array, Y array), ...] in file order}}
    out = {h: {"players": []} for h in HALVES}
    cur, buf = None, None
    for event, el in ET.iterparse(xml_file(match, "positions_raw"), events=("start", "end")):
        if event == "start" and el.tag == "FrameSet":
            cur = (el.get("GameSection"), el.get("TeamId"), el.get("PersonId"))
            buf = {"N": [], "X": [], "Y": [], "T": [], "P": [], "S": []}
        elif event == "end" and el.tag == "Frame":
            a = el.attrib
            buf["N"].append(int(a["N"])); buf["X"].append(float(a["X"])); buf["Y"].append(float(a["Y"]))
            if cur[1] == "BALL":
                buf["T"].append(a["T"]); buf["P"].append(a.get("BallPossession")); buf["S"].append(a.get("BallStatus"))
            el.clear()
        elif event == "end" and el.tag == "FrameSet":
            half, team, person = cur
            if half in out:
                n, x, y = np.array(buf["N"]), np.array(buf["X"]), np.array(buf["Y"])
                if team == "BALL":
                    out[half]["ball"] = {"N": n, "X": x, "Y": y, "T": buf["T"], "P": buf["P"], "S": buf["S"]}
                elif team != "referee":
                    out[half]["players"].append((person, n, x, y))
            el.clear()
    return out


def read_events(match):
    root = ET.parse(xml_file(match, "events_raw")).getroot()
    rows = []
    for ev in root.iter("Event"):
        child = next(iter(ev), None)
        if child is None or child.tag == "Delete":         # DFL correction records: not in the official files
            continue
        shot_frame = ev.get("CalculatedFrame") if child.tag == "ShotAtGoal" else None   # only shots use it
        rows.append({"id": ev.get("EventId"), "time": seconds(ev.get("EventTime")),
                     "frame": int(shot_frame) if shot_frame else None,
                     "type": child.tag, "attrs": json.dumps(dict(child.attrib))})
    return rows


# ---------------------------------------------------------------- derived arrays

def kinematics(xy, active, dt):
    present = np.isfinite(xy).all(axis=2)
    ok = present[1:] & present[:-1] & (active[1:] & active[:-1])[:, None]
    step = np.hypot(*np.moveaxis(np.diff(xy, axis=0), 2, 0)) / dt[:, None]
    speed = np.vstack([np.full((1, xy.shape[1]), np.nan), np.where(ok, step, np.nan)])
    acc = np.vstack([np.full((1, xy.shape[1]), np.nan), np.diff(speed, axis=0) / dt[:, None]])
    dts = np.r_[np.nan, dt]
    valid = np.isfinite(acc)
    term = np.where(valid, np.abs(acc) * dts[:, None], 0.0)
    cs = np.vstack([np.zeros((1, xy.shape[1])), np.cumsum(term, axis=0)])
    cn = np.vstack([np.zeros((1, xy.shape[1])), np.cumsum(valid, axis=0)])
    i = np.arange(len(xy))
    lo = np.maximum(i + 1 - EFFORT_FRAMES, 0)
    effort = cs[i + 1] - cs[lo]
    coverage = (cn[i + 1] - cn[lo]) / EFFORT_FRAMES
    effort[coverage == 0] = np.nan
    return speed, acc, effort, coverage


def clip(poly, a, b):
    # part of the polygon where x . a <= b (Sutherland-Hodgman, whole-array version)
    f = poly @ a - b
    if (f <= 0).all():
        return poly                                       # the cut does not touch the cell
    if (f > 0).all():
        return np.empty((0, 2))
    q, fq = np.roll(poly, -1, axis=0), np.roll(f, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        inter = poly + (q - poly) * (f / (f - fq))[:, None]
    out = np.empty((2 * len(poly), 2)); out[0::2], out[1::2] = poly, inter
    keep = np.empty(2 * len(poly), dtype=bool); keep[0::2], keep[1::2] = f <= 0, f * fq < 0
    return out[keep]


def area(v):
    return 0.0 if len(v) < 3 else 0.5 * abs(np.dot(v[:, 0], np.roll(v[:, 1], -1)) - np.dot(v[:, 1], np.roll(v[:, 0], -1)))


def home_share(home, away):
    h, a = home[np.isfinite(home).all(axis=1)], away[np.isfinite(away).all(axis=1)]
    if not len(h) or not len(a):
        return np.nan
    pts = np.vstack([h, a])
    if len(np.unique(pts, axis=0)) < len(pts):
        return np.nan
    d = np.hypot(*(pts[:, None, :] - pts[None, :, :]).transpose(2, 0, 1))
    total = 0.0
    for i in range(len(h)):
        poly = PITCH.copy()
        for j in np.argsort(d[i]):
            if j == i:
                continue
            if d[i, j] / 2 > np.hypot(*(poly - pts[i]).T).max():
                break                     # no farther player can cut this cell any more
            poly = clip(poly, pts[j] - pts[i], (pts[j] @ pts[j] - pts[i] @ pts[i]) / 2)
            if not len(poly):
                break
        total += area(poly)
    return total / (4 * HALF_L * HALF_W)


def long_spells(active):
    edges = np.flatnonzero(np.diff(np.r_[0, active.astype(int), 0]))
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 2 * HORIZON]   # frames a .. b-1


def windows(active):
    out = []
    for a, b in long_spells(active):
        out += list(range(a + HORIZON - 1, b - HORIZON, STEP))
    return np.array(out, dtype=int)


def control_chunk(args):
    home, away = args
    return np.array([home_share(home[i], away[i]) for i in range(len(home))])


# ---------------------------------------------------------------- one match

def convert(match):
    side = read_teams(match)
    pos = read_positions(match)
    events = read_events(match)
    dest = OUT_DIR / match
    (dest / "reference").mkdir(parents=True, exist_ok=True)
    manifest = {"match_id": match, "framerate": 25, "halves": HALVES, "windows": {"task1": [], "task2": []}}
    for half in HALVES:
        ball = pos[half]["ball"]
        order = np.argsort(ball["N"], kind="stable")
        frame = ball["N"][order]
        keep = np.r_[True, np.diff(frame) != 0]
        frame, order = frame[keep], order[keep]
        t_abs = np.array([seconds(ball["T"][k]) for k in order])
        time = t_abs - t_abs[0]
        n = len(frame)
        d = {"frame": frame.astype(np.int64), "time": time, "framerate": np.int64(25),
             "pitch_bounds": np.array([-HALF_L, HALF_L, -HALF_W, HALF_W]),
             "ball": np.column_stack([ball["X"][order], ball["Y"][order]]),
             "possession": np.array([int(ball["P"][k]) if ball["P"][k] else 0 for k in order], dtype=np.int8),
             "active": np.array([ball["S"][k] == "1" for k in order])}
        for s in ("home", "away"):
            people = [p for p in pos[half]["players"] if side.get(p[0]) == s]
            xy = np.full((n, len(people), 2), np.nan)
            for j, (pid, N, X, Y) in enumerate(people):
                idx = np.searchsorted(frame, N)
                ok = (idx < n) & (frame[np.minimum(idx, n - 1)] == N)
                xy[idx[ok], j, 0], xy[idx[ok], j, 1] = X[ok], Y[ok]
            d[s], d[f"{s}_ids"] = xy, np.array([p[0] for p in people])
            sp, ac, ef, cov = kinematics(xy, d["active"], np.diff(time))
            d[f"{s}_speed"], d[f"{s}_acceleration"], d[f"{s}_effort40"], d[f"{s}_effort_coverage40"] = sp, ac, ef, cov
        # control: exact, for the frames of every in-play spell of 80 s or more (the only frames a task 1 or task 2
        # window reads: 40 s of history and 40 s of target); NaN elsewhere. Spread over all processor cores.
        need = np.concatenate([np.arange(a, b) for a, b in long_spells(d["active"])] or [np.array([], int)])
        hs = np.full(n, np.nan)
        if len(need):
            parts = np.array_split(need, 32)
            with Pool(8) as pool:
                res = pool.map(control_chunk, [(d["home"][p], d["away"][p]) for p in parts])
            hs[need] = np.concatenate(res)
        d["control"] = np.column_stack([hs, 1 - hs])
        # events of this half
        t0, t_end = t_abs[0], t_abs[-1]
        rows = []
        for e in events:
            if e["frame"] is not None and frame[0] <= e["frame"] <= frame[-1]:
                et = (e["frame"] - frame[0]) / 25
            elif e["frame"] is None and t0 <= e["time"] <= t_end:
                et = e["time"] - t0
            else:
                continue
            rows.append((et, max(e["time"] - t0, et), e["type"], e["attrs"], e["id"]))
        d["event_time"] = np.array([r[0] for r in rows], dtype=float)
        d["event_available_time"] = np.array([r[1] for r in rows], dtype=float)
        d["event_type"] = np.array([r[2] for r in rows])
        d["event_attributes"] = np.array([r[3] for r in rows])
        d["event_id"] = np.array([r[4] for r in rows])
        np.savez_compressed(dest / f"{half}.npz", **d)
        # windows and targets, tasks 1 and 2
        cut = windows(d["active"])
        ids = np.array([f"{match}_{half}_{frame[c]}" for c in cut])
        for task in ("task1", "task2"):
            manifest["windows"][task] += [{"id": str(i), "half": half, "cutoff_index": int(c),
                                           "cutoff_frame": int(frame[c])} for i, c in zip(ids, cut)]
        np.savez_compressed(dest / "reference" / f"task1_{half}.npz", sample_ids=ids,
                            target=np.array([d["possession"][c + 1:c + 1 + HORIZON] for c in cut], dtype=np.int8))
        np.savez_compressed(dest / "reference" / f"task2_{half}.npz", sample_ids=ids,
                            target=np.array([d["control"][c + 1:c + 1 + HORIZON] for c in cut]))
        print(f"{match} {half}: {n} frames, {len(rows)} events, {len(cut)} windows", flush=True)
    (dest / "manifest.json").write_text(json.dumps(manifest))
    (dest / "reference" / "manifest.json").write_text(json.dumps(manifest))
    return match


if __name__ == "__main__":
    for m in sys.argv[1:] or MATCHES:                    # one match at a time; control uses all cores
        convert(m)
        print("done", m, flush=True)
