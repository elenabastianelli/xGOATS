"""
[TASK 3, 11 Dec, Mila] Phase A of the Task 3 plan: windows, labels and the clues fixed in advance.

Windows (every one respects the official Task 3 conditions: inside an in-play spell, at least 40 s of play before the
cutoff, i.e. first cutoff 999 frames after the spell starts, ball in play at the cutoff, 30 s of the half left after):
  S30  every 750 frames (30 s) = the official rule itself (identical to the official windows)
  S5   every 125 frames (5 s)
  S1   every 25 frames (1 s)
Labels: [shot, foul] = 1 if at least one ShotAtGoal / Foul event (either team) has its event time in (t, t + 30 s].
Testing always uses the official windows (manifest "task3"); S5 and S1 are only for training.

Clues (fixed in advance, plan of 11 Dec), computed from the frames up to the cutoff only:
  shots  dist_goal         distance from the ball to the nearest goal (m)
         goal_angle        opening angle of the nearest goal seen from the ball (radians)
         attackers_in_box  players of the team on the ball inside the penalty area of the goal they attack
         ball_to_goal      ball speed toward the nearest goal (m/s, last 0.2 s; negative = away from it)
  fouls  opp_dist          distance from the estimated carrier (player of the team on the ball nearest the ball) to
                           the nearest opponent (m)
         closing_speed     speed at which that opponent approaches the carrier (m/s, last 0.2 s; positive = closer)
         opp_within_5m     opponents within 5 m of the ball
         switches_10s      possession changes in the last 10 s
  load   effort_P, effort_D  mean effort40 of the team on the ball / the other team (only for the load check)
  ADDED AFTER PHASE B (reported as a second version, not a replacement): the same three geometric shot clues toward the
  goal ATTACKED by the team on the ball (dist_attack, angle_attack, ball_to_attack). Phase B showed that "nearest goal"
  mixes in the defending side (ball near a team's own goal = goalkeeper / build-up, fewer shots); the 10 Dec Task 3
  model used the attacked goal.
The goal a team attacks: the side opposite its goalkeeper, taken as the player with the most extreme mean x over the
last 2 minutes (frames up to the cutoff only).
Causality check: for 200 cutoffs the clues are recomputed on the kit's prefix() of the match and must be identical.
Run from final_team_tech/:  python harness/task3_build.py      Output: outputs/task3/<match>.npz
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import paths  # noqa: E402
sys.path.insert(0, str(paths.KIT_DIR / "ingestion_program"))
from history import prefix  # noqa: E402

MATCHES = ["J03WMX", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
HALF_L, GOAL_HW, BOX_DEPTH, BOX_HW = 52.5, 7.32 / 2, 16.5, 20.16
VEL, GK_LOOKBACK, SWITCH_WIN = 5, 3000, 250
SHOT = ["dist_goal", "goal_angle", "attackers_in_box", "ball_to_goal"]
FOUL = ["opp_dist", "closing_speed", "opp_within_5m", "switches_10s"]
LOAD = ["effort_P", "effort_D"]
SHOT_ATT = ["dist_attack", "angle_attack", "attackers_in_box", "ball_to_attack"]
NAMES = SHOT + FOUL + LOAD + ["dist_attack", "angle_attack", "ball_to_attack"]
OUT = ROOT / "outputs" / "task3"


def cutoffs(active, step):
    edges = np.flatnonzero(np.diff(np.r_[0, active.astype(int), 0]))
    out = []
    for a, b in zip(edges[::2], edges[1::2]):
        c = a + 999
        while c < b and c + 750 <= len(active):
            out.append(c); c += step
    return np.array(out, dtype=int)


def last_finite(xy, c, back=50):
    for k in range(c, max(c - back, -1), -1):
        if np.isfinite(xy[k]).all():
            return xy[k], k
    return np.full(2, np.nan), -1


def clues(tr):
    """tr = the match up to the cutoff (the cutoff is the last frame). Returns the clue values in NAMES order."""
    c = len(tr["possession"]) - 1
    ball, kb = last_finite(np.asarray(tr["ball"], float), c)
    p0 = int(tr["possession"][c])
    P, D = ("home", "away") if p0 == 1 else ("away", "home")
    xyP, xyD = np.asarray(tr[P][c], float), np.asarray(tr[D][c], float)
    oldP, oldD = np.asarray(tr[P][max(c - VEL, 0)], float), np.asarray(tr[D][max(c - VEL, 0)], float)
    out = dict.fromkeys(NAMES, np.nan)
    if np.isfinite(ball).all():
        gx = np.sign(ball[0]) * HALF_L if ball[0] != 0 else HALF_L                 # nearest goal
        out["dist_goal"] = float(np.hypot(gx - ball[0], ball[1]))
        a1 = np.arctan2(GOAL_HW - ball[1], gx - ball[0]); a2 = np.arctan2(-GOAL_HW - ball[1], gx - ball[0])
        ang = abs(a1 - a2); out["goal_angle"] = float(min(ang, 2 * np.pi - ang))
        b_old, _ = last_finite(np.asarray(tr["ball"], float), max(kb - VEL, 0))
        v = (ball - b_old) / (VEL / 25.0)
        if np.isfinite(b_old).all() and kb > 0:
            to_goal = np.array([gx - ball[0], -ball[1]]); n = np.hypot(*to_goal)
            out["ball_to_goal"] = float(v @ to_goal / n) if n > 0 else 0.0
        # goal attacked by the team on the ball: opposite its goalkeeper (most extreme mean x, last 2 minutes)
        hist = np.asarray(tr[P][max(c - GK_LOOKBACK, 0):c + 1, :, 0], float)
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            mx = np.nanmean(hist, axis=0)
        if np.isfinite(mx).any():
            attack = -np.sign(mx[np.nanargmax(np.abs(mx))]) * HALF_L
            inb = (np.abs(xyP[:, 0] - attack) <= BOX_DEPTH) & (np.abs(xyP[:, 1]) <= BOX_HW) & (np.sign(xyP[:, 0]) == np.sign(attack))
            out["attackers_in_box"] = float(np.nansum(inb))
            out["dist_attack"] = float(np.hypot(attack - ball[0], ball[1]))
            b1 = np.arctan2(GOAL_HW - ball[1], attack - ball[0]); b2 = np.arctan2(-GOAL_HW - ball[1], attack - ball[0])
            angA = abs(b1 - b2); out["angle_attack"] = float(min(angA, 2 * np.pi - angA))
            if np.isfinite(b_old).all() and kb > 0:
                toA = np.array([attack - ball[0], -ball[1]]); nA = np.hypot(*toA)
                out["ball_to_attack"] = float(v @ toA / nA) if nA > 0 else 0.0
        dP = np.hypot(*(xyP - ball).T); dD = np.hypot(*(xyD - ball).T)
        out["opp_within_5m"] = float(np.nansum(dD <= 5.0))
        if np.isfinite(dP).any() and np.isfinite(dD).any():
            i = int(np.nanargmin(dP)); carrier = xyP[i]
            r = xyD - carrier; dist = np.hypot(*r.T)
            j = int(np.nanargmin(dist)); out["opp_dist"] = float(dist[j])
            vrel = (xyD[j] - oldD[j]) / (VEL / 25.0) - (carrier - oldP[i]) / (VEL / 25.0)
            if np.isfinite(vrel).all() and dist[j] > 1e-6:
                out["closing_speed"] = float(-(r[j] @ vrel) / dist[j])
    poss = np.asarray(tr["possession"][max(c - SWITCH_WIN, 0):c + 1])
    out["switches_10s"] = float(np.sum(poss[1:] != poss[:-1]))
    for key, team in (("effort_P", P), ("effort_D", D)):
        e = np.asarray(tr[f"{team}_effort40"][c], float)
        out[key] = float(np.nanmean(e)) if np.isfinite(e).any() else np.nan
    return [out[n] for n in NAMES]


def labels(data, cut):
    t, et, ty = data["time"], data["event_time"], data["event_type"]
    return np.array([[int(((ty == "ShotAtGoal") & (et > t[c]) & (et <= t[c] + 30)).any()),
                      int(((ty == "Foul") & (et > t[c]) & (et <= t[c] + 30)).any())] for c in cut], dtype=np.int64)


def distinct_events(data, cut, kind):
    t, et, ty = data["time"], data["event_time"], data["event_type"]
    ev = et[ty == kind]
    seen = np.zeros(len(ev), bool)
    for c in cut:
        seen |= (ev > t[c]) & (ev <= t[c] + 30)
    return int(seen.sum()), int(len(ev))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    diag, n_checked, n_same = [], 0, 0
    for m in MATCHES:
        man = json.loads((paths.CODABENCH_DIR / m / "manifest.json").read_text())
        store = {}
        for h in man["halves"]:
            with np.load(paths.CODABENCH_DIR / m / f"{h}.npz") as z:
                data = {k: z[k] for k in z.files}
            official = np.array([w["cutoff_index"] for w in man["windows"]["task3"] if w["half"] == h], dtype=int)
            ref = np.load(paths.CODABENCH_DIR / m / "reference" / f"task3_{h}.npz")["target"]
            s30 = cutoffs(data["active"], 750)
            assert np.array_equal(s30, official), "S30 must reproduce the official windows"
            assert np.array_equal(labels(data, official), ref), "labels must equal the official targets"
            view = lambda c: {k: (v[:c + 1] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(data["time"]) else v)
                              for k, v in data.items()}
            for name, step in (("official", None), ("S5", 125), ("S1", 25)):
                cut = official if step is None else cutoffs(data["active"], step)
                X = np.array([clues(view(c)) for c in cut], float)
                store[f"{name}_{h}_cut"], store[f"{name}_{h}_X"], store[f"{name}_{h}_y"] = cut, X, labels(data, cut)
            for c in rng.choice(cutoffs(data["active"], 25), 17, replace=False):         # causality check
                a, b = np.array(clues(view(c))), np.array(clues(prefix(data, c)))
                n_checked += 1; n_same += int(np.array_equal(np.nan_to_num(a, nan=-999), np.nan_to_num(b, nan=-999)))
            for name, step in (("official", None), ("S5", 125), ("S1", 25)):
                cut = store[f"{name}_{h}_cut"]
                diag.append({"match": m, "half": h, "set": name, "windows": len(cut),
                             "shot_windows": int(store[f"{name}_{h}_y"][:, 0].sum()), "foul_windows": int(store[f"{name}_{h}_y"][:, 1].sum()),
                             "shots_seen": distinct_events(data, cut, "ShotAtGoal"), "fouls_seen": distinct_events(data, cut, "Foul")})
        np.savez_compressed(OUT / f"{m}.npz", names=np.array(NAMES), halves=np.array(man["halves"]), **store)
        print(m, "done", flush=True)
    (OUT / "diagnostics.json").write_text(json.dumps({"rows": diag, "causality_checked": n_checked, "causality_identical": n_same}, indent=1))
    print(f"causality check: {n_same} of {n_checked} cutoffs identical with the kit's prefix()")
    for s in ("official", "S5", "S1"):
        r = [d for d in diag if d["set"] == s]
        w = sum(d["windows"] for d in r); sh = sum(d["shot_windows"] for d in r); fo = sum(d["foul_windows"] for d in r)
        ss = sum(d["shots_seen"][0] for d in r); st = sum(d["shots_seen"][1] for d in r)
        fs = sum(d["fouls_seen"][0] for d in r); ft = sum(d["fouls_seen"][1] for d in r)
        print(f"{s:8s} windows {w:6d} | shot windows {sh:5d} ({sh / w:.1%}) | foul windows {fo:5d} ({fo / w:.1%}) |"
              f" distinct shots used {ss}/{st} | distinct fouls used {fs}/{ft}")
