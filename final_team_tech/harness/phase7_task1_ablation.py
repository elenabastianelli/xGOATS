"""
[TASK 1 v2 REVIEW, 11 Dec, Mila] Plan agreed with Mila:
STEP 1 (ablation): Elena's two ideas added one at a time to the 10 Dec model, threshold kept at 0.50:
  1. 10 Dec model                                    (one penalty C for all 40 s, chosen inside the training matches)
  2. 10 Dec model + pass in flight (block B)         (one penalty C)
  3. 10 Dec model + penalty C per 10-s band          (Elena's method: chosen inside the training matches)
  4. 10 Dec model + both                             (= v2 without the 0.40 threshold)
STEP 2 (reviewer's E1 + E2): the same 4 models, each with a FAIR threshold: in each round the 5 training matches (each
  predicted by a model fitted on the other 4) try 0.20, 0.22, ..., 0.80; the best is applied unchanged to the
  left-out match. "Best" by macro F1 only, or by the team rule (relative F1 gain + relative switch-MAE gain over
  persistence; Codabench grades both).
Each match left out once, kit scoring; macro F1 (total and per 10-s band), switch MAE, team rule, match by match.
Run from final_team_tech/ after harness/build_t1_extra.py:  python harness/phase7_task1_ablation.py
Results: outputs/phase7/task1_ablation.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness")); sys.path.insert(0, str(ROOT / "submission"))
import phase2_task1 as p2  # noqa: E402
from phase7_task1_features import X0, block, scores  # noqa: E402
from phase7_task1_bandC import GRID, SEC_BANDS  # noqa: E402

Y, P0, MATCH, MATCHES, KEEP = p2.Y, p2.P0, p2.MATCH, p2.MATCHES, p2.KEEP_MAJ
THRESHOLDS = [round(0.20 + 0.02 * i, 2) for i in range(31)]          # 0.20 ... 0.80
CRITERIA = {"F1": lambda rows, lab: p2.f1(Y[rows], lab),
            "team rule": lambda rows, lab: p2.balanced(Y[rows], lab, P0[rows])}


def one_C(X):
    """10 Dec method: one C (0.01, 0.1, 1) on log-loss inside the training matches. Returns test and inner predictions."""
    p2.X = X
    direct = p2.nested(p2.direct_fit, p2.direct_pred, lambda va, p: p2.logloss(KEEP[va], p), [0.01, 0.1, 1.0])
    Q, inner_q = np.zeros((len(Y), 40)), {}
    for t, (te, pr, g, inner) in direct.items():
        Q[te] = pr
        inner_q[t] = np.zeros((len(Y), 40))
        for va, p in inner:
            inner_q[t][va] = p
    return Q, inner_q


def C_per_band(X):
    """Elena's method (phase7_task1_bandC.band_nested), also keeping the inner predictions."""
    p2.X = X
    Q, inner_q = np.zeros((len(Y), 40)), {}
    for test in MATCHES:
        pool = [m for m in MATCHES if m != test]
        loss, pred = {C: np.zeros(4) for C in GRID}, {}
        for C in GRID:
            for v in pool:
                tr, va = (MATCH != test) & (MATCH != v), MATCH == v
                pred[C, v] = p2.direct_pred(p2.direct_fit(tr, C), va)
                for k, secs in enumerate(SEC_BANDS):
                    loss[C][k] += p2.logloss(KEEP[va][:, list(secs)], pred[C, v][:, list(secs)]) / len(pool)
        best = [min(GRID, key=lambda C: loss[C][k]) for k in range(4)]
        inner_q[test] = np.zeros((len(Y), 40))
        for v in pool:
            for k, secs in enumerate(SEC_BANDS):
                inner_q[test][np.ix_(MATCH == v, list(secs))] = pred[best[k], v][:, list(secs)]
        te = MATCH == test
        for C in set(best):
            pr = p2.direct_pred(p2.direct_fit(MATCH != test, C), te)
            for k, secs in enumerate(SEC_BANDS):
                if best[k] == C:
                    Q[np.ix_(te, list(secs))] = pr[:, list(secs)]
    return Q, inner_q


def fair_threshold(Q, inner_q, f):
    lab, picks = np.zeros((len(Y), 1000), dtype=np.int64), {}
    for test in MATCHES:
        rows = MATCH != test                                          # the 5 training matches only
        sc = {t: f(rows, p2.rule_threshold(inner_q[test][rows], P0[rows], (t, 0.0))) for t in THRESHOLDS}
        picks[test] = max(sc, key=sc.get)
        te = MATCH == test
        lab[te] = p2.rule_threshold(Q[te], P0[te], (picks[test], 0.0))
    return lab, picks


if __name__ == "__main__":
    XB = np.column_stack([X0, block("B")])
    models = {"1. 10 Dec model": one_C(X0),
              "2. 10 Dec + pass in flight": one_C(XB),
              "3. 10 Dec + penalty per 10-s band": C_per_band(X0),
              "4. 10 Dec + both": C_per_band(XB)}
    pers = scores(np.repeat(P0[:, None], 1000, axis=1).astype(np.int64))
    fb, mb = pers["f1"], float(p2.n_switches(Y).mean())
    res, labels = {"persistence": pers}, {}
    for name, (Q, inner_q) in models.items():
        labels[f"{name}, threshold 0.50"] = p2.rule_threshold(Q, P0, (0.5, 0.0))
        for crit, f in CRITERIA.items():
            lab, picks = fair_threshold(Q, inner_q, f)
            labels[f"{name}, fair threshold by {crit}"] = lab
            res[f"{name}, fair threshold by {crit}"] = {"thresholds": picks}
    ref_lab = labels["1. 10 Dec model, threshold 0.50"]
    for key, lab in labels.items():
        r = scores(lab); r.update(res.get(key, {}))
        r["team_rule"] = (r["f1"] - fb) / fb + (mb - r["switch_mae"]) / mb
        r["f1_better_than_10Dec_in"] = int(sum(r["by_match"][m] > scores(ref_lab)["by_match"][m] for m in MATCHES)) \
            if key != "1. 10 Dec model, threshold 0.50" else None
        r["switch_mae_better_than_10Dec_in"] = int(sum(
            p2.smae(Y[MATCH == m], lab[MATCH == m]) < p2.smae(Y[MATCH == m], ref_lab[MATCH == m]) for m in MATCHES)) \
            if key != "1. 10 Dec model, threshold 0.50" else None
        res[key] = r
    res["persistence"]["team_rule"] = 0.0
    for key, r in res.items():
        print(f"{key:58s} F1 {r['f1']:.3f} | bands " + " ".join(f"{v:.3f}" for v in r["bands"])
              + f" | MAE {r['switch_mae']:.2f} | team {r['team_rule']:+.3f}"
              + (f" | better than 10 Dec: F1 {r['f1_better_than_10Dec_in']}/6, MAE {r['switch_mae_better_than_10Dec_in']}/6"
                 if r.get("f1_better_than_10Dec_in") is not None else "")
              + (f" | thresholds {sorted(set(r['thresholds'].values()))}" if "thresholds" in r else ""), flush=True)
    out = ROOT / "outputs" / "phase7"; out.mkdir(parents=True, exist_ok=True)
    (out / "task1_ablation.json").write_text(json.dumps(res, indent=1))
