"""
Project plan, phase 2: Task 1 (possession), the team plan in order, in the harness (official windows, each match left out
once, every setting chosen on the 5 training matches only, kit scoring). NumPy only.

  Diagnosis  predicted vs real number of switches per window; macro F1 for each second
  A          tune Ridge: threshold 0.30-0.70 and anti-flicker margin 0-0.15 on the starting-model Ridge
  B          tune logistic hazard: the team's discrete-time hazard (probability of >= 1 switch in each second; features,
             features x "first 5 s", horizon-band intercepts; L2 penalty C chosen inside), then where switches go:
             first one where the expected count passes a (0.3-2.5), the next ones every b (0.5-2.0)
  C          direct logistic regression: one per second, "team on the ball keeps the majority of the second";
             plain (0.5) and tuned (threshold + margin)
  E          combine Ridge (who has the ball) + hazard (when it switches): sequence decoder (Viterbi), balance
             between the two chosen inside (0 = plain Ridge)
Choice criterion (the team's, predeclared): % gain over persistence in macro F1 + % gain in switch MAE.
Run from the repository root (environment xgoats-codabench):  python experiments/task1_initial_ideas.py      Results: outputs/phase2/
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import numpy_models as nm  # noqa: E402
import evaluation_harness as hs  # noqa: E402

OUT = ROOT / "outputs" / "phase2"
D = hs.load()
MATCH = hs.MATCH = D["match"]
MATCHES = hs.MATCHES
Y = D["task1_target"].astype(np.int64)
P0 = D["p0"].astype(np.int64)
N = len(Y)
X = np.column_stack([hs.col(D, f) for f in hs.T1_VARS])
K = hs.kept_share(D)                                           # share of each second kept by the team on the ball
Z = np.hstack([P0[:, None], Y])
SWITCH_BLOCK = (Z[:, 1:] != Z[:, :-1]).reshape(N, 40, 25).any(axis=2).astype(float)
KEEP_MAJ = (K > 0.5).astype(float)
BANDS = [(1, 2), (3, 5), (6, 10), (11, 20), (21, 40)]


# ---------------------------------------------------------------- scoring (kit formulas)

def f1(y, p):
    return hs.kit_scoring.macro_f1(y, p)


def n_switches(lab):
    return np.sum(np.diff(lab, axis=1) != 0, axis=1)


def smae(y, p):
    return float(np.mean(np.abs(n_switches(y) - n_switches(p))))


def balanced(y, p, p0):
    base = np.repeat(p0[:, None], 1000, axis=1)
    fb, mb = f1(y, base), float(n_switches(y).mean())
    return (f1(y, p) - fb) / fb + (mb - smae(y, p)) / mb


# ---------------------------------------------------------------- decision rules

def labels_keep(keep, p0):
    return np.repeat(np.where(keep, p0[:, None], 3 - p0[:, None]), 25, axis=1).astype(np.int64)


def rule_threshold(share, p0, r):
    t, m = r
    keep = np.ones_like(share, dtype=bool)
    state = np.ones(len(share), dtype=bool)
    for b in range(share.shape[1]):
        state = np.where(state, share[:, b] >= t - m, share[:, b] > t + m)
        keep[:, b] = state
    return labels_keep(keep, p0)


def rule_hazard(p, p0, r):
    a, gap = r
    out = np.repeat(p0[:, None], 1000, axis=1).astype(np.int64)
    exp = np.cumsum(p, axis=1)
    for i in range(len(p)):
        last, s = -1, 0
        while exp[i, -1] >= a + s * gap:
            blk = int(np.argmax(exp[i] >= a + s * gap))
            fr = max(blk * 25 + 12, last + 1)
            if fr >= 1000:
                break
            out[i, fr:] = 3 - out[i, fr:]
            last, s = fr, s + 1
    return out


def viterbi(q, h, bal):
    q, h = np.clip(q, 1e-3, 1 - 1e-3), np.clip(h, 1e-3, 1 - 1e-3)
    emit = np.stack([np.log(q), np.log(1 - q)], axis=2)
    stay, move = bal * np.log(1 - h), bal * np.log(h)
    n = len(q)
    score = np.column_stack([stay[:, 0], move[:, 0]]) + emit[:, 0]
    back = np.zeros((n, 40, 2), dtype=np.int8)
    for b in range(1, 40):
        new = np.empty_like(score)
        for s in (0, 1):
            same, other = score[:, s] + stay[:, b], score[:, 1 - s] + move[:, b]
            back[:, b, s] = np.where(same >= other, s, 1 - s)
            new[:, s] = np.maximum(same, other) + emit[:, b, s]
        score = new
    path = np.zeros((n, 40), dtype=np.int8)
    path[:, -1] = np.argmax(score, axis=1)
    for b in range(39, 0, -1):
        path[:, b - 1] = back[np.arange(n), b, path[:, b]]
    return path == 0


def choose(inner, make, grid, default):
    # rule with the best team criterion on the inner validation predictions (never the test match)
    y = np.vstack([Y[va] for va, _ in inner]); p0 = np.concatenate([P0[va] for va, _ in inner])
    sc = {r: balanced(y, np.vstack([make(pr, P0[va], r) for va, pr in inner]), p0) for r in grid}
    return max(sc, key=sc.get)


# ---------------------------------------------------------------- nested leave-one-match-out

def nested(fit, predict, loss, grid):
    out = {}
    for test in MATCHES:
        te, pool = MATCH == test, [m for m in MATCHES if m != test]
        res = {}
        for g in grid:
            preds, ls = [], []
            for v in pool:
                tr, va = (MATCH != test) & (MATCH != v), MATCH == v
                p = predict(fit(tr, g), va); preds.append((va, p)); ls.append(loss(va, p))
            res[g] = (np.mean(ls), preds)
        g = min(res, key=lambda k: res[k][0])
        out[test] = (te, predict(fit(MATCH != test, g), te), g, res[g][1])
    return out


def ridge_fit(tr, a):
    return nm.fit_ridge(X[tr], K[tr], a)


def ridge_pred(m, rows):
    return np.clip(nm.predict_ridge(m, X[rows]), 0, 1)


def hazard_design(Zs):
    n = len(Zs)
    k = np.tile(np.arange(1, 41), n)
    Xr = np.repeat(Zs, 40, axis=0)
    early = (k <= 5).astype(float)[:, None]
    bands = np.column_stack([((k >= lo) & (k <= hi)) for lo, hi in BANDS[1:]]).astype(float)
    return np.hstack([Xr, Xr * early, bands])


def hazard_fit(tr, C):
    p = nm.fit_prepare(X[tr])
    m = nm.fit_logistic(hazard_design(nm.prepare(p, X[tr])), SWITCH_BLOCK[tr].ravel(), C)
    return p, m


def hazard_pred(model, rows):
    p, m = model
    return nm.predict_logistic(m, hazard_design(nm.prepare(p, X[rows]))).reshape(-1, 40)


def logloss(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def direct_fit(tr, C):
    p = nm.fit_prepare(X[tr]); Zs = nm.prepare(p, X[tr])
    return p, [nm.fit_logistic(Zs, KEEP_MAJ[tr, b], C) for b in range(40)]


def direct_pred(model, rows):
    p, ms = model
    Zs = nm.prepare(p, X[rows])
    return np.column_stack([nm.predict_logistic(m, Zs) for m in ms])


def assemble(res, make, grid=None, default=None):
    lab, picks = np.zeros_like(Y), {}
    for test, (te, pred, g, inner) in res.items():
        r = choose(inner, make, grid, default) if grid else default
        lab[te] = make(pred, P0[te], r)
        picks[test] = {"model setting": g, "rule": r}
    return lab, picks


# ---------------------------------------------------------------- report helpers

def report(lab):
    r = {"macro_f1": f1(Y, lab), "switch_mae": smae(Y, lab), "balanced": balanced(Y, lab, P0),
         "mean_switches": float(n_switches(lab).mean())}
    r["by_match"] = {m: {"macro_f1": f1(Y[MATCH == m], lab[MATCH == m]), "switch_mae": smae(Y[MATCH == m], lab[MATCH == m])}
                     for m in MATCHES}
    t = np.nonzero(np.diff(lab, axis=1) != 0)[1] / 25
    r["switch_timing_pct"] = (np.histogram(t, range(0, 45, 5))[0] / max(len(t), 1) * 100).round(1).tolist()
    return r


def paired(lab, ref):
    d1 = np.array([f1(Y[MATCH == m], lab[MATCH == m]) - f1(Y[MATCH == m], ref[MATCH == m]) for m in MATCHES])
    d2 = np.array([smae(Y[MATCH == m], lab[MATCH == m]) - smae(Y[MATCH == m], ref[MATCH == m]) for m in MATCHES])
    return {"F1 diff mean": float(d1.mean()), "F1 worst match": float(d1.min()), "F1 better in": int((d1 > 0).sum()),
            "MAE diff mean": float(d2.mean()), "MAE worst match": float(d2.max()), "MAE better in": int((d2 < 0).sum())}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    TH_GRID = [(round(t, 2), m) for t in np.arange(0.30, 0.701, 0.02) for m in (0.0, 0.02, 0.05, 0.10, 0.15)]
    persistence = np.repeat(P0[:, None], 1000, axis=1).astype(np.int64)

    ridge = nested(ridge_fit, ridge_pred, lambda va, p: float(np.mean((p - K[va]) ** 2)), hs.ALPHAS)
    start, _ = assemble(ridge, rule_threshold, None, (0.5, 0.0))
    A, picks_A = assemble(ridge, rule_threshold, TH_GRID, (0.5, 0.0))
    print("A done", flush=True)
    hazard = nested(hazard_fit, hazard_pred, lambda va, p: logloss(SWITCH_BLOCK[va], p), [0.01, 0.1, 1.0])
    B_GRID = [(a, b) for a in (0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5) for b in (0.5, 0.75, 1.0, 1.5, 2.0)]
    B_plain, _ = assemble(hazard, rule_hazard, None, (0.5, 1.0))
    B, picks_B = assemble(hazard, rule_hazard, B_GRID, (0.5, 1.0))
    print("B done", flush=True)
    direct = nested(direct_fit, direct_pred, lambda va, p: logloss(KEEP_MAJ[va], p), [0.01, 0.1, 1.0])
    C_plain, _ = assemble(direct, rule_threshold, None, (0.5, 0.0))
    C, picks_C = assemble(direct, rule_threshold, TH_GRID, (0.5, 0.0))
    print("C done", flush=True)
    E, picks_E = np.zeros_like(Y), {}
    for test in MATCHES:
        te, q, ga, inner_r = ridge[test]
        _, h, gc, inner_h = hazard[test]
        inner = [(va, (pr, ph)) for (va, pr), (_, ph) in zip(inner_r, inner_h)]
        bal = choose(inner, lambda pair, p0, b: labels_keep(viterbi(pair[0], pair[1], b), p0), [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0], 0.0)
        E[te] = labels_keep(viterbi(q, h, bal), P0[te]); picks_E[test] = {"balance": bal}
    print("E done", flush=True)

    models = {"Persistence (baseline)": persistence, "Starting model (Ridge, 0.5)": start, "A. Tuned Ridge": A,
              "B. Hazard, team rule": B_plain, "B. Tuned hazard": B, "C. Direct logistic, 0.5": C_plain,
              "C. Direct logistic, tuned": C, "E. Ridge + hazard": E}
    res = {k: {**report(v), "paired_vs_start": paired(v, start)} for k, v in models.items()}
    real = report(Y)
    diag = {"real_switches_pct": {str(k): float(np.mean(n_switches(Y) == k)) for k in range(5)} | {"5+": float(np.mean(n_switches(Y) >= 5))},
            "start_switches_pct": {str(k): float(np.mean(n_switches(start) == k)) for k in range(5)} | {"5+": float(np.mean(n_switches(start) >= 5))},
            "real_mean": float(n_switches(Y).mean()), "real_timing_pct": real["switch_timing_pct"],
            "f1_by_second": {k: [f1(Y[:, s * 25:(s + 1) * 25], v[:, s * 25:(s + 1) * 25]) for s in range(40)]
                             for k, v in models.items() if k in ("Persistence (baseline)", "Starting model (Ridge, 0.5)", "A. Tuned Ridge", "B. Tuned hazard")}}
    (OUT / "task1.json").write_text(json.dumps({"results": res, "diagnosis": diag,
                                                "picks": {"A": picks_A, "B": picks_B, "C": picks_C, "E": picks_E}},
                                               indent=1, default=str))
    np.savez_compressed(OUT / "task1_labels.npz", **{k: v for k, v in models.items()})
    print(f"real switches: mean {diag['real_mean']:.2f}; share 0/1/2/3/4/5+: {[round(v, 2) for v in diag['real_switches_pct'].values()]}")
    print(f"starting model:  share 0/1/2/3/4/5+: {[round(v, 2) for v in diag['start_switches_pct'].values()]}")
    print(f"{'model':36s} {'F1':>6s} {'MAE':>5s} {'crit':>6s} {'mean sw':>7s} | paired vs start: F1 mean/worst/better, MAE mean/worst/better | timing % (0-5,...,35-40 s)")
    for k, r in res.items():
        p = r["paired_vs_start"]
        print(f"{k:36s} {r['macro_f1']:.3f} {r['switch_mae']:5.2f} {r['balanced']:6.3f} {r['mean_switches']:7.2f} | "
              f"{p['F1 diff mean']:+.4f}/{p['F1 worst match']:+.4f}/{p['F1 better in']}  {p['MAE diff mean']:+.2f}/{p['MAE worst match']:+.2f}/{p['MAE better in']} | {r['switch_timing_pct']}")
    print("real timing %:", real["switch_timing_pct"])
    print("picks A:", {k: v["rule"] for k, v in picks_A.items()})
    print("picks B:", {k: (v["model setting"], v["rule"]) for k, v in picks_B.items()})
    print("picks C:", {k: (v["model setting"], v["rule"]) for k, v in picks_C.items()})
    print("picks E:", picks_E)
