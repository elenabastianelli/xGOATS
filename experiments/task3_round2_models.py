"""
[TASK 3 ROUND 2, 12 Dec] Test of the round-2 clues (experiments/task3_round2_build.py). Everything fixed in advance.

1. One clue at a time (descriptive): event rate in the most "dangerous" 10 / 5 / 2 % of the 1-s windows and of the
   official windows; a group counts as "> 50 %" in a match only with >= 10 windows and >= 3 distinct events.
   Danger direction fixed in advance: momentum +, unmarked +, ball in box +, time since switch - (recent = danger),
   duels +, local load +.
2. Correlation of each new clue with the round-1 clues (1-s windows; TA feedback).
3. Models, each match left out once, tested on the OFFICIAL windows, round-1 code (experiments/task3_models.py: same
   L2 logistic M2, C chosen inside the training matches, threshold 0.5, same metrics), 1-s training windows:
     shots  reference  M2, round-1 attacked-goal clues (4)
            M2 + new   the 4 + momentum_10s, unmarked_near_goal, box_last_20s
            rule       yes if momentum_10s >= 20 m AND distance to the attacked goal <= 30 m AND unmarked_near_goal >= 1
     fouls  reference  M2, round-1 foul clues (4)
            M2 + new   the 4 + time_since_switch, duels_30s, local_load
            rule       yes if time_since_switch <= 5 s AND duels_30s >= 2 AND opponent distance <= 2 m
   The rules are written in advance and never tuned (no training).
4. Decision rule (unchanged): keep only if better than the baseline overall AND in >= 4 of 6 matches.
Run from the repository root:  python experiments/task3_round2_models.py      Output: outputs/task3/round2_models.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import task3_models as t3  # noqa: E402
from task3_build_features import MATCHES, NAMES, FOUL, SHOT_ATT, OUT  # noqa: E402
from task3_single_feature_screening import load as load_old, distinct  # noqa: E402
from task3_round2_build import NEW, NEW_SHOT, NEW_FOUL  # noqa: E402

ALL = NAMES + NEW
DANGER = {"momentum_10s": 1, "unmarked_near_goal": 1, "box_last_20s": 1,
          "time_since_switch": -1, "duels_30s": 1, "local_load": 1}
MIN_WINDOWS, MIN_EVENTS = 10, 3


def rule_shot(X):
    v = lambda n: X[:, ALL.index(n)]
    with np.errstate(invalid="ignore"):
        return ((v("momentum_10s") >= 20) & (v("dist_attack") <= 30) & (v("unmarked_near_goal") >= 1)).astype(int)


def rule_foul(X):
    v = lambda n: X[:, ALL.index(n)]
    with np.errstate(invalid="ignore"):
        return ((v("time_since_switch") <= 5) & (v("duels_30s") >= 2) & (v("opp_dist") <= 2)).astype(int)


# combined arrays (round-1 clues + new clues), same row order as round 1
for m in MATCHES:
    z_old, z_new = np.load(OUT / f"{m}.npz"), np.load(OUT / f"round2_{m}.npz")
    for s in ("official", "S1"):
        X = np.vstack([np.hstack([z_old[f"{s}_{h}_X"], z_new[f"{s}_{h}_Xnew"]]) for h in z_old["halves"]])
        y = np.vstack([z_old[f"{s}_{h}_y"] for h in z_old["halves"]])
        t3.DATA[m][s] = (X, y)
    t3.DATA[m]["S30"] = t3.DATA[m]["official"]


def phase_b():
    res = {}
    for s in ("official", "S1"):
        _, _, mm, ids = load_old(s)
        X = np.vstack([t3.DATA[m][s][0] for m in MATCHES]); y = np.vstack([t3.DATA[m][s][1] for m in MATCHES])
        assert len(mm) == len(y)
        res[s] = {}
        for event, k, names in (("shot", 0, NEW_SHOT), ("foul", 1, NEW_FOUL)):
            for clue in names:
                v = DANGER[clue] * X[:, ALL.index(clue)]; ok = np.isfinite(v); row = {}
                for top in (10, 5, 2):
                    sel = ok & (v >= np.nanpercentile(v[ok], 100 - top))
                    sup = []
                    for m in MATCHES:
                        sm = sel & (mm == m)
                        if sm.sum() >= MIN_WINDOWS and distinct(ids[event][sm]) >= MIN_EVENTS:
                            sup.append(float(y[sm, k].mean()))
                    row[f"top{top}"] = {"share_selected": float(sel.sum() / ok.sum()), "windows": int(sel.sum()),
                                        "rate": float(y[sel, k].mean()), "distinct_events": distinct(ids[event][sel]),
                                        "matches_above_50pct_with_support": int(sum(r > 0.5 for r in sup)),
                                        "matches_with_support": len(sup)}
                res[s][clue] = row
                print(f"  [{s:8s}] {event} {clue:20s} " + " | ".join(
                    f"top {t:2d}%: {row[f'top{t}']['share_selected']:5.1%} sel -> {row[f'top{t}']['rate']:4.0%} of "
                    f"{row[f'top{t}']['windows']:4d} ({row[f'top{t}']['distinct_events']} ev; >50% {row[f'top{t}']['matches_above_50pct_with_support']}/"
                    f"{row[f'top{t}']['matches_with_support']})" for t in (10, 5, 2)))
    return res


def correlations():
    X = np.vstack([t3.DATA[m]["S1"][0] for m in MATCHES]); out = {}
    for n in NEW:
        a = X[:, ALL.index(n)]; best = (None, 0.0); allc = {}
        for o in NAMES + [x for x in NEW if x != n]:
            b = X[:, ALL.index(o)]; ok = np.isfinite(a) & np.isfinite(b)
            r = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 and a[ok].std() > 0 and b[ok].std() > 0 else np.nan
            allc[o] = r
            if np.isfinite(r) and abs(r) > abs(best[1]):
                best = (o, r)
        out[n] = {"most_correlated": best[0], "r": best[1], "all": allc}
        print(f"  {n:20s} most correlated with {best[0]:18s} r = {best[1]:+.2f}")
    return out


def rule_result(k, rule):
    y = {m: t3.DATA[m]["official"][1][:, k] for m in MATCHES}
    ans = {m: rule(t3.DATA[m]["official"][0]) for m in MATCHES}
    base = {m: t3.points(y[m], np.zeros_like(y[m])) for m in MATCHES}
    pm = {m: t3.points(y[m], ans[m]) for m in MATCHES}
    aa = np.concatenate([ans[m] for m in MATCHES]); yy = np.concatenate([y[m] for m in MATCHES])
    XS = np.vstack([t3.DATA[m]["S1"][0] for m in MATCHES]); yS = np.concatenate([t3.DATA[m]["S1"][1][:, k] for m in MATCHES])
    fire = rule(XS).astype(bool)
    return {"points": int(sum(pm.values())), "baseline_points": int(sum(base.values())), "points_by_match": pm,
            "better_than_B0_in": int(sum(pm[m] > base[m] for m in MATCHES)),
            "worse_than_B0_in": int(sum(pm[m] < base[m] for m in MATCHES)),
            "yes_answers": int(aa.sum()), "yes_right": int(((aa == 1) & (yy == 1)).sum()),
            "S1_windows_where_rule_fires": int(fire.sum()),
            "S1_event_rate_when_rule_fires": float(yS[fire].mean()) if fire.sum() else None}


if __name__ == "__main__":
    print("1. One clue at a time")
    pb = phase_b()
    print("2. Correlation with the other clues (1-s windows)")
    co = correlations()
    print("3. Models (official windows of the left-out match; 1-s training windows)")
    res = {"phaseB": pb, "correlations": co, "shot": {}, "foul": {}}
    for event, k, old, new, rule in (("shot", 0, SHOT_ATT, NEW_SHOT, rule_shot), ("foul", 1, FOUL, NEW_FOUL, rule_foul)):
        for tag, clue_list in (("reference M2 (round-1 clues)", old), ("M2 + new clues", old + new)):
            cols = [ALL.index(c) for c in clue_list]
            r = t3.summarize(k, *t3.run(k, cols, "S1", "M2"), "M2")
            res[event][tag] = r
            print(f"  {event} {tag:30s} pts {r['points']} (B0 {r['baseline_points']}) better/worse {r['better_than_B0_in']}/"
                  f"{r['worse_than_B0_in']} | yes {r['yes_answers']} ({r['yes_right']}) | AUC per match {r['auc_match_mean']:.3f}"
                  f" pooled {r['auc_pooled']:.3f} train {r['auc_training_mean']:.3f} | AP {r['average_precision']:.3f}"
                  f" (base {r['base_rate']:.3f}) | max p {r['max_probability']:.3f} | cal slope {r['calibration']['slope']:.2f}")
            print("     AUC by match:", {m: round(v["auc"], 2) for m, v in r["auc_by_match"].items()})
        r = rule_result(k, rule); res[event]["rule"] = r
        print(f"  {event} {'rule (fixed, no training)':30s} pts {r['points']} (B0 {r['baseline_points']}) better/worse "
              f"{r['better_than_B0_in']}/{r['worse_than_B0_in']} | yes {r['yes_answers']} ({r['yes_right']}) | on 1-s windows "
              f"it fires {r['S1_windows_where_rule_fires']} times, event rate then {r['S1_event_rate_when_rule_fires']}")
    keep = {e: [t for t, r in res[e].items() if r["points"] > r["baseline_points"] and r["better_than_B0_in"] >= 4]
            for e in ("shot", "foul")}
    res["keep"] = keep; res["convergence"] = dict(t3.FITS)
    print("4. Decision (better overall AND in >= 4 of 6 matches):", keep, "| Newton fits", t3.FITS)
    (OUT / "round2_models.json").write_text(json.dumps(res, indent=1))
