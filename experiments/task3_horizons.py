"""
[TASK 3, 12 Dec] DESCRIPTIVE, NOT FOR THE SUBMISSION: how far ahead can shots and fouls be seen?
Same moments, clues and model as Task 3; only the horizon changes: 5, 10, 15, 20, 30 s (30 s = the official task).

Moments: the 1-s windows of experiments/task3_build_features.py (official conditions: ball in play at the cutoff, >= 40 s of play
before, 30 s of the half after). The 284 official windows are too few for short horizons.
Label: 1 if at least one ShotAtGoal / Foul (either team) has its event time in (t, t + h].
Clues: shots = the 4 round-1 attacked-goal clues + the 3 round-2 shot clues; fouls = the 4 round-1 foul clues + the 3
round-2 foul clues (experiments/task3_round2_build.py).
Model: L2 logistic (round-1 M2), C chosen inside the 5 training matches by log-loss on their 1-s windows; each match
left out once and tested on ITS 1-s windows.
Reported per horizon: base rate, AUC per left-out match (mean, min, max), pooled AUC, average precision, event rate in
the riskiest 2 % / 5 % of moments (held-out predictions), largest probability, moments with p > 0.5 and how many of
them had the event.
Caveat: neighbouring 1-s windows overlap, so the AUCs are a little optimistic and not independent.
Run from the repository root after task3_build_features.py and task3_round2_build.py:  python experiments/task3_horizons.py
Output: outputs/task3/horizons.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import numpy_models as nm  # noqa: E402
from task3_build_features import MATCHES, NAMES, FOUL, SHOT_ATT, OUT, load_half  # noqa: E402
from task3_round2_build import NEW, NEW_SHOT, NEW_FOUL  # noqa: E402
from task3_models import newton, logloss, auc, average_precision, C_GRID, FITS  # noqa: E402

HORIZONS = [5, 10, 15, 20, 30]
ALL = NAMES + NEW
EVENTS = {"shot": ("ShotAtGoal", SHOT_ATT + NEW_SHOT), "foul": ("Foul", FOUL + NEW_FOUL)}


def build():
    data = {}
    for m in MATCHES:
        z_old, z_new = np.load(OUT / f"{m}.npz"), np.load(OUT / f"round2_{m}.npz")
        X, Y = [], {e: {h: [] for h in HORIZONS} for e in EVENTS}
        for half in z_old["halves"]:
            X.append(np.hstack([z_old[f"S1_{half}_X"], z_new[f"S1_{half}_Xnew"]]))
            d = load_half(m, half)
            t, et, ty = d["time"], d["event_time"], d["event_type"]
            cut = z_old[f"S1_{half}_cut"]
            for e, (kind, _) in EVENTS.items():
                ev = et[ty == kind]
                for h in HORIZONS:
                    Y[e][h].append(np.array([int(((ev > t[c]) & (ev <= t[c] + h)).any()) for c in cut]))
            if True:                                                    # the 30-s label must equal round 1's
                y30 = np.column_stack([Y["shot"][30][-1], Y["foul"][30][-1]])
                assert np.array_equal(y30, z_old[f"S1_{half}_y"]), "30-s labels differ from round 1"
        data[m] = {"X": np.vstack(X), "y": {e: {h: np.concatenate(Y[e][h]) for h in HORIZONS} for e in EVENTS}}
    return data


def fit(data, train, cols, e, h, C):
    X = np.vstack([data[m]["X"][:, cols] for m in train]); y = np.concatenate([data[m]["y"][e][h] for m in train]).astype(float)
    p = nm.fit_prepare(X)
    return p, newton(nm.prepare(p, X), y, C, np.ones(len(y)))


def predict(model, X):
    p, m = model
    return 1 / (1 + np.exp(-np.clip(nm.prepare(p, X) @ m["coef"] + m["intercept"], -30, 30)))


def top_rate(y, q, share):
    k = max(int(round(share * len(q))), 1)
    return float(y[np.argsort(-q, kind="stable")[:k]].mean())


if __name__ == "__main__":
    data = build()
    res = {}
    for e, (_, clues) in EVENTS.items():
        cols = [ALL.index(c) for c in clues]
        res[e] = {}
        for h in HORIZONS:
            q, yy, per = {}, {}, {}
            for test in MATCHES:
                train = [m for m in MATCHES if m != test]
                score = {C: np.mean([logloss(data[v]["y"][e][h], predict(fit(data, [m for m in train if m != v], cols, e, h, C),
                                                                          data[v]["X"][:, cols])) for v in train]) for C in C_GRID}
                C = min(C_GRID, key=score.get)
                q[test] = predict(fit(data, train, cols, e, h, C), data[test]["X"][:, cols]); yy[test] = data[test]["y"][e][h]
                per[test] = {"auc": auc(yy[test], q[test]), "events_windows": int(yy[test].sum()), "C": C}
            Q, Y = np.concatenate([q[m] for m in MATCHES]), np.concatenate([yy[m] for m in MATCHES])
            aucs = [v["auc"] for v in per.values() if np.isfinite(v["auc"])]
            hi = Q > 0.5
            r = {"windows": int(len(Y)), "positive_windows": int(Y.sum()), "base_rate": float(Y.mean()),
                 "auc_match_mean": float(np.mean(aucs)), "auc_match_min": float(np.min(aucs)), "auc_match_max": float(np.max(aucs)),
                 "matches_auc_above_0.5": int(sum(a > 0.5 for a in aucs)), "auc_pooled": auc(Y, Q),
                 "average_precision": average_precision(Y, Q), "top2_rate": top_rate(Y, Q, 0.02), "top5_rate": top_rate(Y, Q, 0.05),
                 "max_probability": float(Q.max()), "p_above_0.5": int(hi.sum()),
                 "p_above_0.5_with_event": int(Y[hi].sum()), "by_match": per}
            res[e][str(h)] = r
            print(f"{e:4s} within {h:2d} s | base {r['base_rate']:5.1%} ({r['positive_windows']:4d} of {r['windows']}) | AUC per match "
                  f"{r['auc_match_mean']:.3f} [{r['auc_match_min']:.2f}-{r['auc_match_max']:.2f}] >0.5 in {r['matches_auc_above_0.5']}/6"
                  f" | pooled {r['auc_pooled']:.3f} | AP {r['average_precision']:.3f} | top 2% {r['top2_rate']:5.1%} top 5% "
                  f"{r['top5_rate']:5.1%} | max p {r['max_probability']:.2f} | p>0.5: {r['p_above_0.5']} ({r['p_above_0.5_with_event']} right)", flush=True)
    res["convergence"] = dict(FITS)
    print("Newton fits:", FITS)
    (OUT / "horizons.json").write_text(json.dumps(res, indent=1))
