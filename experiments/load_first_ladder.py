"""
Load first (staff feedback at a lab session; the course's Task 2 question "how much future control does effort buy?").

The final models with the feature groups added one at a time, physical LOAD FIRST, on the official Codabench windows
(1,839 windows, 6 matches, each match left out once, penalty chosen inside the training matches, kit scoring):

  S0 load                        effort40 of the two teams (Task 1: team on the ball and defending team; Task 2:
                                 home and away)
  S1 + state                     possession history (Task 2: also current home control and who has the ball)
  S2 + zone & control            ball position towards the goal attacked, |y| (Task 1: also control of the team on
                                 the ball)
  S3 + proximity & pressing
  S4 + support area
  S5 + ball movement             Task 2: also control trend over 5 s and players projected 2 s and 5 s ahead.
                                 = the final Task 2 model
  S6 + lagged variables          Task 1 only: pressure, ball progress and control, now minus 3 s ago.
                                 = the final Task 1 model
  final model without load       the final model minus the load group, refitted: what load adds once everything
                                 else is known (a check, never uploaded)

Models = the final ones: Task 1 direct logistic regression, one per second, threshold 0.5; Task 2 Ridge on the change
of the home share in each second, smooth (interpolated) output.
Run from the repository root:  python experiments/load_first_ladder.py      Results: outputs/load_first/load_first.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import evaluation_harness as hs  # noqa: E402
import task1_initial_ideas as p2  # noqa: E402
import task2_ridge_ideas as p3  # noqa: E402
import load_analysis as p4  # noqa: E402

OUT = ROOT / "outputs" / "load_first"
D, MATCH, MATCHES = p4.D, p4.MATCH, p4.MATCHES
ALL = np.ones(len(p4.P0), bool)
C_GRID = [0.01, 0.1, 1.0]                                   # as in train_v4_models.py

T1_GROUPS = [("S0 load", ["effort_P", "effort_D"]),
             ("S1 + state", hs.STATE),
             ("S2 + zone & control", ["ball_x", "ball_y_abs", "control_P"]),
             ("S3 + proximity & pressing", ["proximity_ratio", "pressure_carrier"]),
             ("S4 + support area", ["support_area"]),
             ("S5 + ball movement", hs.BALL),
             ("S6 + lagged variables (final Task 1 model)", ["pressure_change_3s", "ball_progress_3s", "control_change_3s"])]
T2_GROUPS = [("S0 load", "load"), ("S1 + state", "state"), ("S2 + zone & control", "zone"),
             ("S3 + proximity & pressing", "pressing"), ("S4 + support area", "support"),
             ("S5 + ball movement (final Task 2 model)", "movement")]
NO_LOAD = "final model without load (check)"


def t2_design(train, groups):
    # home view; variables of the team on the ball enter multiplied by S = +1 (home) / -1 (away), centred on train
    S = p4.S

    def signed(names):
        return [S * (hs.col(D, f) - np.nanmean(hs.col(D, f)[train])) for f in names]
    blocks = {"load": [hs.col(D, "effort_home"), hs.col(D, "effort_away")],
              "state": [hs.col(D, "control_home_now") - 0.5, S] + signed(hs.STATE),
              "zone": signed(["ball_x", "ball_y_abs"]),
              "pressing": signed(["proximity_ratio", "pressure_carrier"]),
              "support": signed(["support_area"]),
              "movement": signed(hs.BALL) + [hs.col(D, f) for f in hs.DYNAMICS]}
    return np.column_stack(sum((blocks[g] for g in groups), []))


def task1(names):
    p2.X = np.column_stack([hs.col(D, f) for f in names])
    res = p2.nested(p2.direct_fit, p2.direct_pred, lambda va, p: p2.logloss(p2.KEEP_MAJ[va], p), C_GRID)
    lab = p2.assemble(res, p2.rule_threshold, None, (0.5, 0.0))[0]
    share = np.zeros((len(lab), 40))
    for te, pred, _, _ in res.values():
        share[te] = pred
    chosen = {m: res[m][2] for m in MATCHES}
    return lab, share, chosen


def task2(groups):
    blocks = p4.lomo(lambda tr: t2_design(tr, groups), p4.T2,
                     lambda va, p: float(np.mean(np.abs(p3.staircase(p4.C_NOW[va][:, None] + p) - p4.HOME[va]))),
                     lambda te, p: p4.C_NOW[te][:, None] + p)
    return p3.interpolate(blocks, p4.START)


def by_match(fn):
    return {m: fn(MATCH == m) for m in MATCHES}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"task1": {}, "task2": {}}

    # Task 1 baselines
    persistence = np.repeat(p4.P0[:, None], 1000, axis=1)
    out["task1"]["Persistence (baseline)"] = {"pooled": p4.task1_scores(persistence, np.ones((len(persistence), 40)), ALL)}
    labels = {}
    for k in range(len(T1_GROUPS)):
        names = sum((g for _, g in T1_GROUPS[:k + 1]), [])
        lab, share, chosen = task1(names)
        step = T1_GROUPS[k][0]
        labels[step] = lab
        out["task1"][step] = {"pooled": p4.task1_scores(lab, share, ALL), "C chosen": chosen,
                              "by_match": by_match(lambda r: p4.task1_scores(lab, share, r))}
        print("task 1:", step, "done", flush=True)
    final1 = T1_GROUPS[-1][0]
    lab, share, chosen = task1(sum((g for s, g in T1_GROUPS if s != "S0 load"), []))
    labels[NO_LOAD] = lab
    out["task1"][NO_LOAD] = {"pooled": p4.task1_scores(lab, share, ALL), "C chosen": chosen,
                             "by_match": by_match(lambda r: p4.task1_scores(lab, share, r))}
    out["task1"]["load added last, per match (final with minus final without)"] = p2.paired(labels[final1], labels[NO_LOAD])
    print("task 1: without load done", flush=True)

    # Task 2 baselines
    mean_share = np.zeros_like(p4.HOME)
    for m in MATCHES:
        mean_share[MATCH == m] = p4.HOME[MATCH != m].mean()
    out["task2"]["Persistence (baseline)"] = {"pooled": p4.task2_scores(np.repeat(p4.START[:, None], 1000, axis=1), ALL)}
    out["task2"]["Mean home share (baseline)"] = {"pooled": p4.task2_scores(mean_share, ALL)}
    preds = {}
    for k in range(len(T2_GROUPS)):
        pred = task2([g for _, g in T2_GROUPS[:k + 1]])
        step = T2_GROUPS[k][0]
        preds[step] = pred
        out["task2"][step] = {"pooled": p4.task2_scores(pred, ALL), "by_match": by_match(lambda r: p4.task2_scores(pred, r))}
        print("task 2:", step, "done", flush=True)
    final2 = T2_GROUPS[-1][0]
    pred = task2([g for _, g in T2_GROUPS if g != "load"])
    preds[NO_LOAD] = pred
    out["task2"][NO_LOAD] = {"pooled": p4.task2_scores(pred, ALL), "by_match": by_match(lambda r: p4.task2_scores(pred, r))}
    d = np.array([p4.task2_scores(preds[final2], MATCH == m)["mae_0_40"] - p4.task2_scores(preds[NO_LOAD], MATCH == m)["mae_0_40"]
                  for m in MATCHES])
    out["task2"]["load added last, per match (final with minus final without)"] = {
        "MAE 0-40 diff mean": float(d.mean()), "MAE 0-40 better in": int((d < 0).sum())}
    print("task 2: without load done", flush=True)

    (OUT / "load_first.json").write_text(json.dumps(out, indent=1))
    print("\nTask 1 (direct logistic, threshold 0.5)\n| Model | Macro F1 | Switch MAE | AUC loss within 5 s |\n|---|---|---|---|")
    for name, r in out["task1"].items():
        if "pooled" in r:
            p = r["pooled"]
            print(f"| {name} | {p['macro_f1']:.3f} | {p['switch_mae']:.2f} | {p['auc_loss_5s']:.3f} |")
    print(out["task1"]["load added last, per match (final with minus final without)"])
    print("\nTask 2 (Ridge, smooth output), MAE in percentage points\n| Model | 0-10 | 10-20 | 20-30 | 30-40 | 0-40 |\n|---|---|---|---|---|---|")
    for name, r in out["task2"].items():
        if "pooled" in r:
            p = r["pooled"]
            print(f"| {name} | " + " | ".join(f"{p[k]:.2f}" for k in ("mae_0_10", "mae_10_20", "mae_20_30", "mae_30_40", "mae_0_40")) + " |")
    print(out["task2"]["load added last, per match (final with minus final without)"])
