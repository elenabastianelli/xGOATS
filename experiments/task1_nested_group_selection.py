"""Fair group selection for Task 1 (10 Dec model + pass in flight, threshold 0.50, C = 0.01 as chosen in every round).
For each left-out match: backward elimination of variable groups using ONLY the 5 training matches (each predicted by
a model fitted on the other 4), by macro F1; then the chosen set is fitted on the 5 and scored on the left-out match.
Variant "load kept": load can never be removed.
Run from the repository root:  python experiments/task1_nested_group_selection.py OUT.json
"""
import json
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "pipeline")); sys.path.insert(0, str(ROOT / "submission"))
src = (ROOT / "experiments" / "load_analysis.py").read_text().replace("KIT = kit_effort()", "KIT = None")
p4 = types.ModuleType("load_analysis"); p4.__file__ = str(ROOT / "experiments" / "load_analysis.py")
sys.modules["phase4_load"] = p4
exec(compile(src, p4.__file__, "exec"), p4.__dict__)
import evaluation_harness as hs  # noqa: E402
import task1_initial_ideas as p2  # noqa: E402
from task1_new_features import block  # noqa: E402

D, MATCH, MATCHES, Y1, P0 = p4.D, p4.MATCH, p4.MATCHES, p4.Y1, p4.P0
B = block("B")
T1 = {"load": ["effort_P", "effort_D"], "game state": hs.STATE, "zone & control": ["ball_x", "ball_y_abs", "control_P"],
      "proximity & pressing": ["proximity_ratio", "pressure_carrier"], "support area": ["support_area"],
      "ball movement": hs.BALL, "recent change (3 s)": ["pressure_change_3s", "ball_progress_3s", "control_change_3s"],
      "pass in flight": "B"}
C = 0.01


def X_of(groups):
    cols = []
    for g in groups:
        cols += [B] if T1[g] == "B" else [hs.col(D, f)[:, None] for f in T1[g]]
    return np.column_stack(cols)


def labels(groups, train, test):
    p2.X = X_of(groups)
    q = p2.direct_pred(p2.direct_fit(train, C), test)
    return p2.rule_threshold(q, P0[test], (0.5, 0.0))


def inner_f1(groups, pool):
    lab = np.zeros((len(Y1), 1000), dtype=np.int64); rows = np.isin(MATCH, pool)
    for v in pool:
        lab[MATCH == v] = labels(groups, np.isin(MATCH, pool) & (MATCH != v), MATCH == v)
    return hs.kit_scoring.macro_f1(Y1[rows], lab[rows])


def backward(pool, keep):
    cur = list(T1); best = inner_f1(cur, pool); path = []
    while True:
        cands = [(inner_f1([x for x in cur if x != g], pool), g) for g in cur if g not in keep]
        if not cands:
            break
        f, g = max(cands)
        if f <= best:
            break
        best, cur = f, [x for x in cur if x != g]; path.append(g)
    return cur, path


out = {}
for variant, keep in [("free", set()), ("load kept", {"load"})]:
    lab = np.zeros((len(Y1), 1000), dtype=np.int64); dropped = {}
    for test in MATCHES:
        pool = [m for m in MATCHES if m != test]
        groups, path = backward(pool, keep)
        dropped[test] = path
        lab[MATCH == test] = labels(groups, MATCH != test, MATCH == test)
        print(variant, test, "dropped", path, flush=True)
    allr = np.ones(len(Y1), bool)
    share = np.zeros((len(Y1), 40))
    sc = {"macro_f1": hs.kit_scoring.macro_f1(Y1, lab),
          "switch_mae": float(np.mean(np.abs(np.sum(np.diff(Y1, axis=1) != 0, 1) - np.sum(np.diff(lab, axis=1) != 0, 1)))),
          "by_match_f1": {m: hs.kit_scoring.macro_f1(Y1[MATCH == m], lab[MATCH == m]) for m in MATCHES}}
    out[variant] = {"dropped": dropped, **sc}
    print(variant, {k: v for k, v in sc.items() if k != "by_match_f1"}, flush=True)
(ROOT / "outputs" / "phase8" / "fair_groups.json").write_text(json.dumps(out, indent=1))
