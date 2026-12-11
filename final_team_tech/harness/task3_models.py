"""
[TASK 3, 11 Dec, Mila] Phases C and D of the Task 3 plan (with corrections 1-3 and the training-density experiment).

Test: the OFFICIAL Task 3 windows of the left-out match (each of the 6 matches once). Scoring = the kit's points:
answer 1 or 0, +3 if right, -1 if wrong (no abstention: with a probability p, answering earns 4p - 1 or 3 - 4p > 0).
Models (separately for shots and fouls):
  B0  always 0 (official baseline)
  B1  historical rate of the training windows, threshold 0.5
  M2  logistic regression, L2 penalty (C chosen inside the training matches on log-loss), threshold 0.5
  I1  M2 with class weighting (positives weighted n_neg / n_pos), probabilities corrected back to the real rate
      (prior correction: intercept - log(weight)) BEFORE the 0.5 threshold (correction 2)
  I2  M2 with the threshold chosen inside the training matches (0.30-0.70, step 0.05) by official points (correction 2)
Training windows: S30 (official rule), S5, S1 (every 30 / 5 / 1 s, same eligibility). Everything that is chosen
(C, threshold) is chosen inside the 5 training matches: inner leave-one-match-out, validated on the OFFICIAL windows of
the inner left-out match. Clues fixed in advance (4 per event); shots in two versions: nearest goal (as planned) and
attacked goal (added after Phase B, see task3_build.py).
Phase D: the same models + load (effort_P, effort_D).
Metrics: points (total and match by match vs B0), number of "yes" answers and how many were right, AUC, Brier.
Run from final_team_tech/ after harness/task3_build.py:  python harness/task3_models.py
Results: outputs/task3/models.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
import npmodels as nm  # noqa: E402
from task3_build import MATCHES, NAMES, SHOT, FOUL, LOAD, SHOT_ATT, OUT  # noqa: E402

C_GRID = [0.01, 0.1, 1.0, 10.0]
THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(9)]
CLUE_SETS = {"shot": {"nearest goal": SHOT, "attacked goal": SHOT_ATT}, "foul": {"planned": FOUL}}

DATA = {}
for m in MATCHES:
    z = np.load(OUT / f"{m}.npz")
    DATA[m] = {s: (np.vstack([z[f"{s}_{h}_X"] for h in z["halves"]]), np.vstack([z[f"{s}_{h}_y"] for h in z["halves"]]))
               for s in ("official", "S5", "S1")}
    DATA[m]["S30"] = DATA[m]["official"]


def rows(matches, density, cols, k):
    X = np.vstack([DATA[m][density][0] for m in matches])[:, cols]
    y = np.concatenate([DATA[m][density][1][:, k] for m in matches]).astype(float)
    return X, y


def fit_logistic_w(Z, y, C, w, iters=50):
    """npmodels.fit_logistic with sample weights (C * sum w_i log-loss_i + 0.5 ||beta||^2, intercept free)."""
    A = np.column_stack([np.ones(len(Z)), Z]); b = np.zeros(A.shape[1]); pen = np.r_[0.0, np.ones(Z.shape[1])]
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(A @ b, -30, 30)))
        g = C * A.T @ (w * (p - y)) + pen * b
        H = C * (A * (w * p * (1 - p))[:, None]).T @ A + np.diag(pen)
        step = np.linalg.solve(H, g); b -= step
        if np.abs(step).max() < 1e-10:
            break
    return {"coef": b[1:], "intercept": b[0]}


def fit(train, density, cols, k, C, weighted):
    X, y = rows(train, density, cols, k)
    p = nm.fit_prepare(X); Z = nm.prepare(p, X)
    if weighted:
        wpos = (y == 0).sum() / max((y == 1).sum(), 1)
        m = fit_logistic_w(Z, y, C, np.where(y == 1, wpos, 1.0))
        m["intercept"] -= np.log(wpos)                       # prior correction back to the real event rate
    else:
        m = nm.fit_logistic(Z, y, C)
    return p, m


def predict(model, X):
    p, m = model
    return 1 / (1 + np.exp(-np.clip(nm.prepare(p, X) @ m["coef"] + m["intercept"], -30, 30)))


def points(y, answer):
    return int(np.sum(np.where(answer == y, 3, -1)))


def logloss(y, q):
    q = np.clip(q, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def auc(y, s):
    order = np.argsort(s); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                                   # average ranks for ties
        r[s == v] = r[s == v].mean()
    n1 = (y == 1).sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def run(k, cols, density, kind):
    """One configuration, each match left out once. Returns test probabilities, answers, and the inner choices."""
    q_all, ans_all, choices = {}, {}, {}
    for test in MATCHES:
        train = [m for m in MATCHES if m != test]
        Xte, yte = DATA[test]["official"][0][:, cols], DATA[test]["official"][1][:, k]
        if kind == "B1":
            rate = rows(train, "official", cols, k)[1].mean()
            q = np.full(len(yte), rate); q_all[test], ans_all[test] = q, (q > 0.5).astype(int); continue
        weighted = kind == "I1"
        inner = {C: {} for C in C_GRID}                     # inner left-out predictions on official windows
        for C in C_GRID:
            for v in train:
                mdl = fit([m for m in train if m != v], density, cols, k, C, weighted)
                inner[C][v] = predict(mdl, DATA[v]["official"][0][:, cols])
        yin = {v: DATA[v]["official"][1][:, k] for v in train}
        C = min(C_GRID, key=lambda c: np.mean([logloss(yin[v], inner[c][v]) for v in train]))
        th = 0.5
        if kind == "I2":
            sc = {t: sum(points(yin[v], (inner[C][v] > t).astype(int)) for v in train) for t in THRESHOLDS}
            best = max(sc.values()); th = max(t for t in THRESHOLDS if sc[t] == best)   # ties -> the most careful
        q = predict(fit(train, density, cols, k, C, weighted), Xte)
        q_all[test], ans_all[test], choices[test] = q, (q > th).astype(int), {"C": C, "threshold": th}
    return q_all, ans_all, choices


def summarize(k, q_all, ans_all, choices):
    y = {m: DATA[m]["official"][1][:, k] for m in MATCHES}
    yy = np.concatenate([y[m] for m in MATCHES]); qq = np.concatenate([q_all[m] for m in MATCHES])
    aa = np.concatenate([ans_all[m] for m in MATCHES])
    base = {m: points(y[m], np.zeros_like(y[m])) for m in MATCHES}
    pm = {m: points(y[m], ans_all[m]) for m in MATCHES}
    return {"points": int(sum(pm.values())), "baseline_points": int(sum(base.values())),
            "points_by_match": pm, "better_than_B0_in": int(sum(pm[m] > base[m] for m in MATCHES)),
            "worse_than_B0_in": int(sum(pm[m] < base[m] for m in MATCHES)),
            "yes_answers": int(aa.sum()), "yes_right": int(((aa == 1) & (yy == 1)).sum()),
            "auc": auc(yy, qq), "brier": float(np.mean((qq - yy) ** 2)),
            "max_probability": float(qq.max()), "choices": choices}


if __name__ == "__main__":
    res = {}
    for event, k in (("shot", 0), ("foul", 1)):
        res[event] = {}
        y_all = np.concatenate([DATA[m]["official"][1][:, k] for m in MATCHES])
        print(f"\n===== {event.upper()}: official windows {len(y_all)}, with the event {int(y_all.sum())};"
              f" B0 always 0 = {points(y_all, np.zeros_like(y_all))} points", flush=True)
        for set_name, clue_list in CLUE_SETS[event].items():
            for with_load in (False, True):
                cols = [NAMES.index(c) for c in clue_list + (LOAD if with_load else [])]
                tag = f"{set_name}{' + load' if with_load else ''}"
                for density in ("S30", "S5", "S1"):
                    for kind in ("B1", "M2", "I1", "I2"):
                        if kind == "B1" and (density != "S30" or with_load or set_name != list(CLUE_SETS[event])[0]):
                            continue
                        r = summarize(k, *run(k, cols, density, kind))
                        key = f"{kind} | {tag} | {density}"; res[event][key] = r
                        ch = r["choices"]
                        extra = (f" | C {sorted(set(c['C'] for c in ch.values()))}" if ch else "") + \
                                (f" thr {sorted(set(c['threshold'] for c in ch.values()))}" if kind == "I2" else "")
                        print(f"{key:40s} points {r['points']:4d} (B0 {r['baseline_points']}) | better/worse than B0 in "
                              f"{r['better_than_B0_in']}/{r['worse_than_B0_in']} matches | yes {r['yes_answers']:3d} "
                              f"(right {r['yes_right']}) | AUC {r['auc']:.3f} | Brier {r['brier']:.4f} | max p {r['max_probability']:.2f}{extra}",
                              flush=True)
    (OUT / "models.json").write_text(json.dumps(res, indent=1))
