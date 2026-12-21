"""
[TASK 3, 11 Dec] Phase A of the Task 3 plan: windows, labels and the clues fixed in advance.
Revised after the review of 11 Dec (corrections 1-4, marked [REVIEW]).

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
         ball_to_goal      ball speed toward the nearest goal (m/s; negative = away from it)
  fouls  opp_dist          distance from the estimated carrier (player of the team on the ball nearest the ball) to
                           the nearest opponent (m)
         closing_speed     speed at which that opponent approaches the carrier (m/s, last 0.2 s; positive = closer)
         opp_within_5m     opponents within 5 m of the ball
         switches_10s      possession changes in the last 10 s
  load   effort_P, effort_D  mean effort40 of the team on the ball / the other team (only for the load check)
  EXPLORATORY (added after looking at Phase B, not a confirmatory test): the same three geometric shot clues toward
  the goal ATTACKED by the team on the ball (dist_attack, angle_attack, ball_to_attack).

[REVIEW 1] Ball speed: the real time between the two ball positions is used (not always 0.2 s), and the speed is left
           empty when the two positions are more than 0.4 s apart (MAX_GAP).
[REVIEW 2] Team on the ball: possession at the cutoff must be 1 (home) or 2 (away); otherwise the last valid label
           before the cutoff is used; if there is none, every team-dependent clue is left empty. Value counts reported.
[REVIEW 3] Attacked goal = the side opposite the team's goalkeeper (the player with the most extreme mean x). Two
           past-only versions are validated against the whole-half direction (a team never changes direction inside
           a half; the reference uses later frames and is ONLY a check, never a clue): the last 2 minutes, and all
           frames from the start of the half. The version used is the one that agrees best with the reference.
           Only players present in >= 50 % of the frames used can be the goalkeeper (found by this check: a brief
           substitute was taken for the goalkeeper in J03WR9's 2nd half). Result: 2 min 88 % -> from start 99.7 %.
[REVIEW 4] No future: the clues recomputed on the kit's prefix() must be identical, otherwise the script stops.
Run from the repository root:  python experiments/task3_build_features.py      Output: outputs/task3/<match>.npz, diagnostics.json
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import paths  # noqa: E402
sys.path.insert(0, str(paths.KIT_DIR / "ingestion_program"))
from history import prefix  # noqa: E402

MATCHES = ["J03WMX", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
HALF_L, GOAL_HW, BOX_DEPTH, BOX_HW = 52.5, 7.32 / 2, 16.5, 20.16
VEL, MAX_GAP, SWITCH_WIN = 5, 10, 250          # velocity over 5 frames (0.2 s); ball speed only if gap <= 10 frames
LOOKBACK = {"last 2 min": 3000, "from start of half": None}
DIRECTION = "from start of half"                # confirmed in __main__ by the validation [REVIEW 3]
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


def team_on_ball(poss, c):
    """[REVIEW 2] 1 or 2 at the cutoff, else the last valid label before it, else None."""
    for k in range(c, -1, -1):
        if poss[k] in (1, 2):
            return int(poss[k])
    return None


def attacked_goal_x(team_xy, c, lookback, min_present=0.5):
    """[REVIEW 3] x of the goal a team attacks: opposite its goalkeeper = the player with the most extreme mean x among
    players present in at least half of the frames used (a substitute on the pitch briefly near one goal must not be
    taken for the goalkeeper: J03WR9, 2nd half). Frames up to c only."""
    lo = 0 if lookback is None else max(c - lookback, 0)
    x = np.asarray(team_xy[lo:c + 1, :, 0], float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mx = np.nanmean(x, axis=0)
    mx = np.where(np.isfinite(x).mean(axis=0) >= min_present, mx, np.nan)
    if not np.isfinite(mx).any():
        return np.nan
    return -np.sign(mx[np.nanargmax(np.abs(mx))]) * HALF_L


def clues(tr):
    """tr = the match up to the cutoff (the cutoff is the last frame). Returns the clue values in NAMES order."""
    c = len(tr["possession"]) - 1
    out = dict.fromkeys(NAMES, np.nan)
    poss = np.asarray(tr["possession"][max(c - SWITCH_WIN, 0):c + 1])
    out["switches_10s"] = float(np.sum(poss[1:] != poss[:-1]))
    p0 = team_on_ball(tr["possession"], c)
    ball_all = np.asarray(tr["ball"], float)
    ball, kb = last_finite(ball_all, c)
    if np.isfinite(ball).all():                                                    # team-free geometric clues
        gx = np.sign(ball[0]) * HALF_L if ball[0] != 0 else HALF_L                 # nearest goal
        out["dist_goal"] = float(np.hypot(gx - ball[0], ball[1]))
        a1 = np.arctan2(GOAL_HW - ball[1], gx - ball[0]); a2 = np.arctan2(-GOAL_HW - ball[1], gx - ball[0])
        ang = abs(a1 - a2); out["goal_angle"] = float(min(ang, 2 * np.pi - ang))
        b_old, k_old = last_finite(ball_all, max(kb - VEL, 0))
        if k_old >= 0 and kb > k_old and kb - k_old <= MAX_GAP:                    # [REVIEW 1]
            v = (ball - b_old) / ((kb - k_old) / 25.0)
        else:
            v = np.full(2, np.nan)
        if np.isfinite(v).all():
            to_goal = np.array([gx - ball[0], -ball[1]]); n = np.hypot(*to_goal)
            out["ball_to_goal"] = float(v @ to_goal / n) if n > 0 else 0.0
    if p0 is None:
        return [out[n] for n in NAMES]                                             # [REVIEW 2] team clues stay empty
    P, D = ("home", "away") if p0 == 1 else ("away", "home")
    xyP, xyD = np.asarray(tr[P][c], float), np.asarray(tr[D][c], float)
    oldP, oldD = np.asarray(tr[P][max(c - VEL, 0)], float), np.asarray(tr[D][max(c - VEL, 0)], float)
    for key, team in (("effort_P", P), ("effort_D", D)):
        e = np.asarray(tr[f"{team}_effort40"][c], float)
        out[key] = float(np.nanmean(e)) if np.isfinite(e).any() else np.nan
    if not np.isfinite(ball).all():
        return [out[n] for n in NAMES]
    attack = attacked_goal_x(tr[P], c, LOOKBACK[DIRECTION])
    if np.isfinite(attack):
        inb = (np.abs(xyP[:, 0] - attack) <= BOX_DEPTH) & (np.abs(xyP[:, 1]) <= BOX_HW) & (np.sign(xyP[:, 0]) == np.sign(attack))
        out["attackers_in_box"] = float(np.nansum(inb))
        out["dist_attack"] = float(np.hypot(attack - ball[0], ball[1]))
        b1 = np.arctan2(GOAL_HW - ball[1], attack - ball[0]); b2 = np.arctan2(-GOAL_HW - ball[1], attack - ball[0])
        angA = abs(b1 - b2); out["angle_attack"] = float(min(angA, 2 * np.pi - angA))
        if np.isfinite(v).all():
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
    return [out[n] for n in NAMES]


def labels(data, cut):
    t, et, ty = data["time"], data["event_time"], data["event_type"]
    return np.array([[int(((ty == "ShotAtGoal") & (et > t[c]) & (et <= t[c] + 30)).any()),
                      int(((ty == "Foul") & (et > t[c]) & (et <= t[c] + 30)).any())] for c in cut], dtype=np.int64)


def event_ids(data, cut, kind, half_no):
    """Ids of the events of one kind in (t, t + 30 s] of each window (up to 3, -1 = none): for distinct-event counts."""
    t, et, ty = data["time"], data["event_time"], data["event_type"]
    idx = np.flatnonzero(ty == kind)
    out = np.full((len(cut), 3), -1, dtype=np.int64)
    for r, c in enumerate(cut):
        hit = idx[(et[idx] > t[c]) & (et[idx] <= t[c] + 30)][:3]
        out[r, :len(hit)] = half_no * 100000 + hit
    return out


def distinct_events(data, cut, kind):
    t, et, ty = data["time"], data["event_time"], data["event_type"]
    ev = et[ty == kind]
    seen = np.zeros(len(ev), bool)
    for c in cut:
        seen |= (ev > t[c]) & (ev <= t[c] + 30)
    return int(seen.sum()), int(len(ev))


def load_half(m, h):
    with np.load(paths.CODABENCH_DIR / m / f"{h}.npz") as z:
        return {k: z[k] for k in z.files}


def direction_check():
    """[REVIEW 3] Share of 1-s cutoffs where each past-only version gives the whole-half direction, per match/half/team."""
    rows = []
    for m in MATCHES:
        refs = {}
        for h in ("firstHalf", "secondHalf"):
            data = load_half(m, h)
            cut = cutoffs(data["active"], 25)
            for team in ("home", "away"):
                ref = attacked_goal_x(data[team], len(data["time"]) - 1, None)       # whole half (check only)
                refs[h, team] = ref
                row = {"match": m, "half": h, "team": team, "cutoffs": int(len(cut))}
                for name, lb in LOOKBACK.items():
                    got = np.array([attacked_goal_x(data[team], c, lb) for c in cut])
                    row[name] = float(np.mean(got == ref))
                rows.append(row)
        # the reference itself must be consistent: opposite goals in a half, each team switches at half-time
        assert refs["firstHalf", "home"] == -refs["firstHalf", "away"] and refs["secondHalf", "home"] == -refs["secondHalf", "away"] \
            and refs["firstHalf", "home"] == -refs["secondHalf", "home"], f"inconsistent reference direction in {m}"
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    # ---- [REVIEW 3] attacking direction: validate both versions, use the better one
    drows = direction_check()
    agree = {name: float(np.average([r[name] for r in drows], weights=[r["cutoffs"] for r in drows])) for name in LOOKBACK}
    worst = {name: min(drows, key=lambda r: r[name]) for name in LOOKBACK}
    DIRECTION = max(LOOKBACK, key=lambda n: (agree[n], n == "last 2 min"))
    print("attacking direction agreement with the whole-half direction (1-s cutoffs, both teams):")
    for name in LOOKBACK:
        w = worst[name]
        print(f"  {name:18s} {agree[name]:.2%} (worst: {w['match']} {w['half']} {w['team']} {w[name]:.2%})")
    print(f"  -> used: {DIRECTION}")
    rng = np.random.default_rng(0)
    diag, checked, mismatches, poss_counts = [], 0, [], {"all frames": {}, "cutoffs": {}}
    for m in MATCHES:
        man = json.loads((paths.CODABENCH_DIR / m / "manifest.json").read_text())
        store = {}
        for hn, h in enumerate(man["halves"]):
            data = load_half(m, h)
            for v, n in zip(*np.unique(data["possession"], return_counts=True)):     # [REVIEW 2]
                poss_counts["all frames"][str(int(v))] = poss_counts["all frames"].get(str(int(v)), 0) + int(n)
            official = np.array([w["cutoff_index"] for w in man["windows"]["task3"] if w["half"] == h], dtype=int)
            ref = np.load(paths.CODABENCH_DIR / m / "reference" / f"task3_{h}.npz")["target"]
            assert np.array_equal(cutoffs(data["active"], 750), official), "S30 must reproduce the official windows"
            assert np.array_equal(labels(data, official), ref), "labels must equal the official targets"
            view = lambda c: {k: (v[:c + 1] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(data["time"]) else v)
                              for k, v in data.items()}
            for name, step in (("official", None), ("S5", 125), ("S1", 25)):
                cut = official if step is None else cutoffs(data["active"], step)
                for v in data["possession"][cut]:
                    poss_counts["cutoffs"][str(int(v))] = poss_counts["cutoffs"].get(str(int(v)), 0) + 1
                store[f"{name}_{h}_cut"] = cut
                store[f"{name}_{h}_X"] = np.array([clues(view(c)) for c in cut], float)
                store[f"{name}_{h}_y"] = labels(data, cut)
                store[f"{name}_{h}_shot_ids"] = event_ids(data, cut, "ShotAtGoal", hn)
                store[f"{name}_{h}_foul_ids"] = event_ids(data, cut, "Foul", hn)
                diag.append({"match": m, "half": h, "set": name, "windows": len(cut),
                             "shot_windows": int(store[f"{name}_{h}_y"][:, 0].sum()), "foul_windows": int(store[f"{name}_{h}_y"][:, 1].sum()),
                             "shots_seen": distinct_events(data, cut, "ShotAtGoal"), "fouls_seen": distinct_events(data, cut, "Foul")})
            for c in rng.choice(cutoffs(data["active"], 25), 17, replace=False):         # [REVIEW 4] no future
                a, b = np.array(clues(view(c))), np.array(clues(prefix(data, c)))
                checked += 1
                if not np.array_equal(np.nan_to_num(a, nan=-999), np.nan_to_num(b, nan=-999)):
                    mismatches.append(f"{m} {h} cutoff {int(c)}")
        np.savez_compressed(OUT / f"{m}.npz", names=np.array(NAMES), halves=np.array(man["halves"]), **store)
        print(m, "done", flush=True)
    if mismatches:
        print("PREFIX CHECK FAILED at:", mismatches)
    assert len(mismatches) == 0, "Prefix check failed"
    (OUT / "diagnostics.json").write_text(json.dumps(
        {"rows": diag, "prefix_checked": checked, "prefix_identical": checked - len(mismatches),
         "possession_values": poss_counts, "direction_check": drows, "direction_agreement": agree,
         "direction_used": DIRECTION, "max_ball_gap_frames": MAX_GAP}, indent=1))
    print(f"prefix check: {checked} of {checked} cutoffs identical with the kit's prefix()")
    print("possession values:", poss_counts)
    for s in ("official", "S5", "S1"):
        r = [d for d in diag if d["set"] == s]
        w = sum(d["windows"] for d in r); sh = sum(d["shot_windows"] for d in r); fo = sum(d["foul_windows"] for d in r)
        ss = sum(d["shots_seen"][0] for d in r); st = sum(d["shots_seen"][1] for d in r)
        fs = sum(d["fouls_seen"][0] for d in r); ft = sum(d["fouls_seen"][1] for d in r)
        print(f"{s:8s} windows {w:6d} | shot windows {sh:5d} ({sh / w:.1%}) | foul windows {fo:5d} ({fo / w:.1%}) |"
              f" distinct shots used {ss}/{st} | distinct fouls used {fs}/{ft}")
