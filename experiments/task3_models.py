"""
[TASK 3, 11 Dec] Phases C and D of the Task 3 plan (corrections 1-3, training-density experiment, and the review
of 11 Dec, marked [REVIEW]).

Test: the OFFICIAL Task 3 windows of the left-out match (each of the 6 matches once). Scoring = the kit's points:
answer 1 or 0, +3 if right, -1 if wrong.
Models (separately for shots and fouls):
  B0  always 0 (official baseline)
  B1  historical rate of the training windows, threshold 0.5
  M2  logistic regression, L2 penalty (C chosen inside the training matches on log-loss), threshold 0.5
  I1  M2 with class weighting (positives weighted n_neg / n_pos), probabilities corrected back to the real rate
      (prior correction: intercept - log(weight)) BEFORE the 0.5 threshold (correction 2)
  I2  M2 with the threshold chosen inside the training matches by official points (correction 2);
      [REVIEW] grid 0.05, 0.10, ..., 1.00 (1.00 = never "yes" = the baseline, so the inner choice can always pick it);
      ties -> the highest (most careful) threshold
Training windows: S30 (official rule), S5, S1. Everything that is chosen (C, threshold) is chosen inside the 5 training
matches (inner leave-one-match-out, validated on the OFFICIAL windows of the inner left-out match).
Clues fixed in advance (4 per event); shots also in the EXPLORATORY attacked-goal version. Phase D: + load.
[REVIEW] Metrics: points (total, per match vs B0), "yes" answers and how many right, pooled AUC and AUC per match (with
the number of events), average precision (vs the base rate), Brier, training vs validation AUC (mean over the 6
rounds), calibration (reliability by quintile, calibration slope/intercept, windows with p > 0.4), convergence of
every Newton fit. All fits use the same Newton solver (weights 1 for M2/I2) so convergence is recorded.
Run from the repository root after experiments/task3_build_features.py:  python experiments/task3_models.py
Results: outputs/task3/models.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import numpy_models as nm  # noqa: E402
from task3_build_features import MATCHES, NAMES, SHOT, FOUL, LOAD, SHOT_ATT, OUT  # noqa: E402

C_GRID = [0.01, 0.1, 1.0, 10.0]
THRESHOLDS = [float(t) for t in np.round(np.arange(0.05, 1.01, 0.05), 2)]           # [REVIEW]
CLUE_SETS = {"shot": {"nearest goal": SHOT, "attacked goal (exploratory)": SHOT_ATT}, "foul": {"planned": FOUL}}
FITS = {"total": 0, "not_converged": 0}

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


def newton(Z, y, C, w, iters=100, tol=1e-10):
    """C * sum w_i log-loss_i + 0.5 ||beta||^2 (intercept free); records convergence [REVIEW]."""
    A = np.column_stack([np.ones(len(Z)), Z]); b = np.zeros(A.shape[1]); pen = np.r_[0.0, np.ones(Z.shape[1])]
    converged = False
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(A @ b, -30, 30)))
        g = C * A.T @ (w * (p - y)) + pen * b
        H = C * (A * (w * p * (1 - p))[:, None]).T @ A + np.diag(pen)
        step = np.linalg.solve(H, g); b -= step
        if np.abs(step).max() < tol:
            converged = True
            break
    FITS["total"] += 1; FITS["not_converged"] += int(not converged)
    return {"coef": b[1:], "intercept": b[0], "intercept_raw": b[0]}


def fit(train, density, cols, k, C, weighted):
    X, y = rows(train, density, cols, k)
    p = nm.fit_prepare(X); Z = nm.prepare(p, X)
    if weighted:
        wpos = (y == 0).sum() / max((y == 1).sum(), 1)
        m = newton(Z, y, C, np.where(y == 1, wpos, 1.0))
        m["intercept"] = m["intercept_raw"] - np.log(wpos)          # prior correction back to the real event rate
    else:
        m = newton(Z, y, C, np.ones(len(y)))
    return p, m


def predict(model, X, raw=False):
    p, m = model
    b0 = m["intercept_raw"] if raw else m["intercept"]
    return 1 / (1 + np.exp(-np.clip(nm.prepare(p, X) @ m["coef"] + b0, -30, 30)))


def points(y, answer):
    return int(np.sum(np.where(answer == y, 3, -1)))


def logloss(y, q):
    q = np.clip(q, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    n1 = int((y == 1).sum()); n0 = len(y) - n1
    if not n1 or not n0:
        return float("nan")
    order = np.argsort(s); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):                                   # average ranks for ties
        r[s == v] = r[s == v].mean()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y, s):
    """[REVIEW] mean precision at each event, windows sorted by score (ties broken by order, as usual)."""
    y = np.asarray(y)[np.argsort(-np.asarray(s, float), kind="stable")]
    if not y.sum():
        return float("nan")
    hits = np.cumsum(y)
    return float(np.mean((hits / np.arange(1, len(y) + 1))[y == 1]))


def calibration(y, q):
    """[REVIEW] reliability by quintile of predicted probability, calibration slope/intercept, decision zone p > 0.4."""
    edges = np.quantile(q, np.linspace(0, 1, 6)); groups = []
    for i in range(5):
        s = (q >= edges[i]) & ((q <= edges[i + 1]) if i == 4 else (q < edges[i + 1]))
        if s.sum():
            groups.append({"windows": int(s.sum()), "mean_predicted": float(q[s].mean()), "actual_rate": float(y[s].mean())})
    lo = np.log(np.clip(q, 1e-9, 1 - 1e-9) / (1 - np.clip(q, 1e-9, 1 - 1e-9)))
    cal = newton(lo[:, None], y.astype(float), 1e6, np.ones(len(y)))           # practically unpenalized
    FITS["total"] -= 1                                                          # not a model fit
    zone = q > 0.4
    return {"reliability": groups, "slope": float(cal["coef"][0]), "intercept": float(cal["intercept"]),
            "p_above_0.4": {"windows": int(zone.sum()), "actual_rate": float(y[zone].mean()) if zone.sum() else None}}


def run(k, cols, density, kind):
    """One configuration, each match left out once. Test probabilities, answers, inner choices, training AUC."""
    q_all, raw_all, ans_all, choices, train_auc = {}, {}, {}, {}, []
    for test in MATCHES:
        train = [m for m in MATCHES if m != test]
        Xte, yte = DATA[test]["official"][0][:, cols], DATA[test]["official"][1][:, k]
        if kind == "B1":
            rate = rows(train, "official", cols, k)[1].mean()
            q = np.full(len(yte), rate); q_all[test] = raw_all[test] = q; ans_all[test] = (q > 0.5).astype(int); continue
        weighted = kind == "I1"
        inner = {C: {} for C in C_GRID}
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
        model = fit(train, density, cols, k, C, weighted)
        Xtr_off = np.vstack([DATA[m]["official"][0][:, cols] for m in train])
        ytr_off = np.concatenate([DATA[m]["official"][1][:, k] for m in train])
        train_auc.append(auc(ytr_off, predict(model, Xtr_off)))                  # windows the model was trained on
        q = predict(model, Xte)
        q_all[test], raw_all[test], ans_all[test] = q, predict(model, Xte, raw=True), (q > th).astype(int)
        choices[test] = {"C": C, "threshold": th}
    return q_all, raw_all, ans_all, choices, train_auc


def summarize(k, q_all, raw_all, ans_all, choices, train_auc, kind):
    y = {m: DATA[m]["official"][1][:, k] for m in MATCHES}
    yy = np.concatenate([y[m] for m in MATCHES]); qq = np.concatenate([q_all[m] for m in MATCHES])
    aa = np.concatenate([ans_all[m] for m in MATCHES])
    base = {m: points(y[m], np.zeros_like(y[m])) for m in MATCHES}
    pm = {m: points(y[m], ans_all[m]) for m in MATCHES}
    per_auc = {m: {"auc": auc(y[m], q_all[m]), "events": int(y[m].sum())} for m in MATCHES}
    finite = [v["auc"] for v in per_auc.values() if np.isfinite(v["auc"])]
    r = {"points": int(sum(pm.values())), "baseline_points": int(sum(base.values())),
         "points_by_match": pm, "better_than_B0_in": int(sum(pm[m] > base[m] for m in MATCHES)),
         "worse_than_B0_in": int(sum(pm[m] < base[m] for m in MATCHES)),
         "yes_answers": int(aa.sum()), "yes_right": int(((aa == 1) & (yy == 1)).sum()),
         "auc_pooled": auc(yy, qq), "auc_by_match": per_auc, "auc_match_mean": float(np.mean(finite)) if finite else None,
         "average_precision": average_precision(yy, qq), "base_rate": float(yy.mean()),
         "brier": float(np.mean((qq - yy) ** 2)), "max_probability": float(qq.max()), "choices": choices}
    if kind != "B1":
        r["auc_training_mean"] = float(np.nanmean(train_auc))
        r["calibration"] = calibration(yy, qq)
        if kind == "I1":
            r["calibration_uncorrected"] = calibration(yy, np.concatenate([raw_all[m] for m in MATCHES]))
    return r


if __name__ == "__main__":
    res = {}
    for event, k in (("shot", 0), ("foul", 1)):
        res[event] = {}
        y_all = np.concatenate([DATA[m]["official"][1][:, k] for m in MATCHES])
        print(f"\n===== {event.upper()}: official windows {len(y_all)}, with the event {int(y_all.sum())} (base rate {y_all.mean():.3f});"
              f" B0 always 0 = {points(y_all, np.zeros_like(y_all))} points", flush=True)
        for set_name, clue_list in CLUE_SETS[event].items():
            for with_load in (False, True):
                cols = [NAMES.index(c) for c in clue_list + (LOAD if with_load else [])]
                tag = f"{set_name}{' + load' if with_load else ''}"
                for density in ("S30", "S5", "S1"):
                    for kind in ("B1", "M2", "I1", "I2"):
                        if kind == "B1" and (density != "S30" or with_load or set_name != list(CLUE_SETS[event])[0]):
                            continue
                        r = summarize(k, *run(k, cols, density, kind), kind)
                        key = f"{kind} | {tag} | {density}"; res[event][key] = r
                        ch = r["choices"]
                        extra = (f" | thr {sorted(set(c['threshold'] for c in ch.values()))}" if kind == "I2" else "")
                        cal = r.get("calibration")
                        print(f"{key:52s} pts {r['points']:4d} (B0 {r['baseline_points']}) b/w {r['better_than_B0_in']}/{r['worse_than_B0_in']}"
                              f" | yes {r['yes_answers']:2d} ({r['yes_right']}) | AUC val {r['auc_pooled']:.3f} (match mean "
                              f"{r['auc_match_mean'] if r['auc_match_mean'] is None else round(r['auc_match_mean'], 3)})"
                              + (f" train {r['auc_training_mean']:.3f}" if "auc_training_mean" in r else "")
                              + f" | AP {r['average_precision']:.3f} (base {r['base_rate']:.3f}) | Brier {r['brier']:.4f}"
                              + (f" | cal slope {cal['slope']:.2f} p>0.4: {cal['p_above_0.4']['windows']}" if cal else "") + extra, flush=True)
    res["convergence"] = dict(FITS)
    print(f"\nNewton fits: {FITS['total']}, not converged: {FITS['not_converged']}")
    (OUT / "models.json").write_text(json.dumps(res, indent=1))
