"""
Project plan, phase 4: the 5 alternative load measures (defined in the plan before testing).

Each measure replaces the current load in the "all variables" model (same model, same left-out matches, penalty
chosen inside) and is compared, match by match, with the same model WITHOUT load and with the CURRENT load:
  L1 effort over the last 10 s · L2 near-ball players (3 nearest the ball) · L3 front line (3 most advanced)
  L4 difference: team on the ball minus defending team (Task 1) / home minus away (Task 2), one variable
  L5 current load + load x control change over the last 5 s
Task 1: Ridge, threshold 0.5 (macro F1, switch MAE). Task 2: Ridge, interpolated output (MAE in 4 bands).
Run from the repository root (environment xgoats-codabench):  python experiments/load_alternative_measures.py   Results: outputs/phase4/
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import evaluation_harness as hs  # noqa: E402
import load_analysis as p4  # noqa: E402
import task2_ridge_ideas as p3  # noqa: E402

D, MATCH, MATCHES, P0, S = p4.D, p4.MATCH, p4.MATCHES, p4.P0, p4.S
LV = np.concatenate([np.load(ROOT / "outputs" / "windows" / f"{m}_load.npz")["values"] for m in MATCHES])
LN = list(np.load(ROOT / "outputs" / "windows" / f"{MATCHES[0]}_load.npz")["names"])
L = lambda n: LV[:, LN.index(n)]
ids = np.concatenate([np.load(ROOT / "outputs" / "windows" / f"{m}_load.npz")["ids"] for m in MATCHES])
assert (ids == D["ids"]).all()

eP, eD, eH, eA = (hs.col(D, n) for n in ("effort_P", "effort_D", "effort_home", "effort_away"))
trend_home = hs.col(D, "control_trend")                       # change of home control over the last 5 s
trend_P = S * trend_home
T1_EXTRA = {"no load": [], "current load": [eP, eD],
            "L1 last 10 s": [L("L1_P"), L("L1_D")], "L2 near-ball": [L("L2_P"), L("L2_D")],
            "L3 front line": [L("L3_P"), L("L3_D")], "L4 difference": [eP - eD],
            "L5 load x control change": [eP, eD, eP * trend_P, eD * trend_P]}
T2_EXTRA = {"no load": [], "current load": [eH, eA],
            "L1 last 10 s": [L("L1_home"), L("L1_away")], "L2 near-ball": [L("L2_home"), L("L2_away")],
            "L3 front line": [L("L3_home"), L("L3_away")], "L4 difference": [eH - eA],
            "L5 load x control change": [eH, eA, eH * trend_home, eA * trend_home]}

if __name__ == "__main__":
    ALL = np.ones(len(P0), bool)
    base1 = np.column_stack([hs.col(D, f) for f in p4.T1_ALL])
    res = {"task1": {}, "task2": {}}
    for name, extra in T1_EXTRA.items():
        X = np.column_stack([base1] + extra) if extra else base1
        share = p4.lomo(lambda tr: X, p4.K, lambda va, p: float(np.mean((p - p4.K[va]) ** 2)), lambda te, p: np.clip(p, 0, 1))
        lab = hs.labels_from_share(share, P0)
        res["task1"][name] = {"pooled": p4.task1_scores(lab, share, ALL), **{m: p4.task1_scores(lab, share, MATCH == m) for m in MATCHES}}
    print("task 1 done", flush=True)
    for name, extra in T2_EXTRA.items():
        def build(tr, extra=extra):
            X = p4.t2_matrix(tr, ["state", "tactical"])
            return np.column_stack([X] + extra) if extra else X
        blocks = p4.lomo(build, p4.T2, lambda va, p: float(np.mean(np.abs(p3.staircase(p4.C_NOW[va][:, None] + p) - p4.HOME[va]))),
                         lambda te, p: p4.C_NOW[te][:, None] + p)
        pred = p3.interpolate(blocks, p4.START)
        res["task2"][name] = {"pooled": p4.task2_scores(pred, ALL), **{m: p4.task2_scores(pred, MATCH == m) for m in MATCHES}}
    print("task 2 done", flush=True)

    def vs(task, a, b, metric):
        d = np.array([res[task][b][m][metric] - res[task][a][m][metric] for m in MATCHES])
        return d
    out = {"scores": res, "comparisons": {}}
    print("\nTASK 1 (Ridge, 0.5)            F1      MAE   | vs NO load: F1 diff (better in)  MAE diff (better in)")
    for n in T1_EXTRA:
        p = res["task1"][n]["pooled"]
        if n == "no load":
            print(f"  {n:28s} {p['macro_f1']:.4f}  {p['switch_mae']:.3f}"); continue
        d1, d2 = vs("task1", "no load", n, "macro_f1"), vs("task1", "no load", n, "switch_mae")
        out["comparisons"][f"task1 {n}"] = {"f1": d1.round(5).tolist(), "mae": d2.round(4).tolist()}
        print(f"  {n:28s} {p['macro_f1']:.4f}  {p['switch_mae']:.3f} | {d1.mean():+.4f} ({int((d1 > 0).sum())}/6)   {d2.mean():+.3f} ({int((d2 < 0).sum())}/6)")
    print("\nTASK 2 (interpolated)          0-10   10-20  20-30  30-40  0-40  | vs NO load 0-40: diff (better in)")
    for n in T2_EXTRA:
        p = res["task2"][n]["pooled"]
        line = f"  {n:28s} " + " ".join(f"{p[k]:6.3f}" for k in ("mae_0_10", "mae_10_20", "mae_20_30", "mae_30_40", "mae_0_40"))
        if n != "no load":
            d = vs("task2", "no load", n, "mae_0_40")
            out["comparisons"][f"task2 {n}"] = {"mae_0_40": d.round(4).tolist()}
            line += f" | {d.mean():+.3f} ({int((d < 0).sum())}/6)"
        print(line)
    (p4.OUT / "load_alternatives.json").write_text(json.dumps(out, indent=1))
