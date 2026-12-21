"""What each group of variables is worth, on the official Codabench windows (6 matches, each left out once).
Task 1 model = 10 Dec recipe (direct logistic per second, one C from 0.01/0.1/1 chosen on log-loss inside the
training matches, threshold 0.50), optionally + pass in flight (block B).
Task 2 model = final Ridge with smooth output (load_first.task2).
Run from the repository root:  python experiments/task1_group_contributions.py OUT.json
"""
import json
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "pipeline")); sys.path.insert(0, str(ROOT / "submission"))

# phase4_load computes the kit's effort40 at import, which needs the converted matches (not on disk). It is not used
# here, so the module is loaded with that one line replaced.
src = (ROOT / "experiments" / "load_analysis.py").read_text().replace("KIT = kit_effort()", "KIT = None")
p4 = types.ModuleType("load_analysis"); p4.__file__ = str(ROOT / "experiments" / "load_analysis.py")
sys.modules["phase4_load"] = p4
exec(compile(src, p4.__file__, "exec"), p4.__dict__)

import evaluation_harness as hs  # noqa: E402
import task1_initial_ideas as p2  # noqa: E402
import load_first_ladder as lf  # noqa: E402
from task1_new_features import block  # noqa: E402

D, MATCH, MATCHES = p4.D, p4.MATCH, p4.MATCHES
ALL = np.ones(len(p4.P0), bool)
B = block("B")
T1 = {"load": ["effort_P", "effort_D"], "game state": hs.STATE, "zone & control": ["ball_x", "ball_y_abs", "control_P"],
      "proximity & pressing": ["proximity_ratio", "pressure_carrier"], "support area": ["support_area"],
      "ball movement": hs.BALL, "recent change (3 s)": ["pressure_change_3s", "ball_progress_3s", "control_change_3s"],
      "pass in flight": "B"}
T2 = {"load": "load", "game state": "state", "zone & control": "zone", "proximity & pressing": "pressing",
      "support area": "support", "movement & projection": "movement"}


def design1(groups, reverse=False):
    cols = []
    for g in groups:
        cols += [B] if T1[g] == "B" else [hs.col(D, f)[:, None] for f in T1[g]]
    X = np.column_stack(cols)
    return X[:, ::-1] if reverse else X


def task1(groups, reverse=False):
    p2.X = design1(groups, reverse)
    res = p2.nested(p2.direct_fit, p2.direct_pred, lambda va, p: p2.logloss(p2.KEEP_MAJ[va], p), [0.01, 0.1, 1.0])
    lab = p2.assemble(res, p2.rule_threshold, None, (0.5, 0.0))[0]
    share = np.zeros((len(lab), 40))
    for te, pred, _, _ in res.values():
        share[te] = pred
    return lab, {"pooled": p4.task1_scores(lab, share, ALL),
                 "by_match": {m: p4.task1_scores(lab, share, MATCH == m) for m in MATCHES}}


def task2(groups):
    pred = lf.task2([T2[g] for g in groups])
    return {"pooled": p4.task2_scores(pred, ALL), "by_match": {m: p4.task2_scores(pred, MATCH == m) for m in MATCHES}}


out = {"task1": {}, "task2": {}}
full1 = list(T1)                                   # 10 Dec + pass in flight
for name, groups in [("10 Dec + pass in flight (full)", full1), ("10 Dec model", full1[:-1])]:
    lab_full, r = task1(groups)
    out["task1"][name] = r
    print(name, r["pooled"], flush=True)
    for g in groups:
        _, r = task1([x for x in groups if x != g])
        out["task1"][f"{name} minus {g}"] = r
        print("  minus", g, r["pooled"], flush=True)
    if name.endswith("(full)"):
        lab_rev, r = task1(groups, reverse=True)
        out["task1"]["order check"] = {"same labels": float((lab_rev == lab_full).mean()), "f1 reversed": r["pooled"]["macro_f1"]}
        print("order check", out["task1"]["order check"], flush=True)
# ladders for the full Task 1 model: load first, and load last
for order_name, order in [("load first", full1), ("load last", full1[1:] + ["load"])]:
    for k in range(1, len(order) + 1):
        _, r = task1(order[:k])
        out["task1"][f"ladder {order_name} {k}: + {order[k - 1]}"] = r
        print(order_name, k, order[k - 1], r["pooled"], flush=True)

full2 = list(T2)
r = task2(full2); out["task2"]["final (with load)"] = r; print("T2 final", r["pooled"], flush=True)
for g in full2:
    r = task2([x for x in full2 if x != g]); out["task2"][f"final minus {g}"] = r; print("  minus", g, r["pooled"], flush=True)
for k in range(1, len(full2)):
    order = full2[1:] + ["load"]
    r = task2(order[:k]); out["task2"][f"ladder load last {k}: + {order[k - 1]}"] = r
    print("T2 load last", k, order[k - 1], r["pooled"], flush=True)
(ROOT / "outputs" / "phase8" / "groups.json").write_text(json.dumps(out, indent=1))
