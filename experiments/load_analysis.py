"""
Project plan, phase 4: physical load (TA feedback; Codabench Task 2 question "how much future control does effort buy?").

Hierarchical (blockwise) comparison + ablation, for BOTH tasks, in the harness (official windows, each match left out
once, Ridge penalty chosen inside, official metrics). The same model is refitted with 6 sets of variables:
  1 load only · 2 state only · 3 state + load · 4 all without load · 5 all with load (our model)
  6 all variables, with the kit's supplied effort40 instead of ours
Task 1 model: Ridge on the share of each second kept, threshold 0.5 (+ AUC "ball lost within 5 s" as an extra).
Task 2 model: Ridge on the change of home control per second, output interpolated (Phase 3 A).
Load = effort40 (sum of |acceleration| x time over 40 s, divided by coverage, averaged over the players of a team):
team on the ball and defending team (Task 1); home and away (Task 2).
Also: Pearson and Spearman correlation of load with every other variable, and how often load is missing.
Run from the repository root (environment xgoats-codabench):  python experiments/load_analysis.py      Results: outputs/phase4/
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paths import CODABENCH_DIR  # noqa: E402  (folders outside git: see paths.py)
sys.path.insert(0, str(ROOT / "pipeline"))
import numpy_models as nm  # noqa: E402
import evaluation_harness as hs  # noqa: E402
import task2_ridge_ideas as p3  # noqa: E402

OUT = ROOT / "outputs" / "phase4"
D = p3.D
MATCH, MATCHES = p3.MATCH, p3.MATCHES
Y1, P0 = D["task1_target"].astype(np.int64), D["p0"].astype(np.int64)
K = hs.kept_share(D)
HOME, C_NOW, T2 = p3.HOME, p3.C_NOW, p3.T2
START = np.where(np.isfinite(D["control_at_cutoff"]), D["control_at_cutoff"], C_NOW)
S = np.where(P0 == 1, 1.0, -1.0)


# ---------------------------------------------------------------- the kit's effort40, team means at the cutoff

def kit_effort():
    out = np.full((len(P0), 4), np.nan)                       # P, D, home, away
    k = 0
    for m in MATCHES:
        man = json.loads((CODABENCH_DIR / m / "manifest.json").read_text())
        data = {}
        for h in man["halves"]:
            with np.load(CODABENCH_DIR / m / f"{h}.npz") as z:
                data[h] = {s: (z[s], z[f"{s}_effort40"], z[f"{s}_effort_coverage40"]) for s in ("home", "away")}
        for w in man["windows"]["task1"]:
            c = w["cutoff_index"]; vals = {}
            for s in ("home", "away"):
                xy, e, cov = (a[c] for a in data[w["half"]][s])
                ok = np.isfinite(xy).all(axis=1) & (cov >= 0.5) & np.isfinite(e)
                vals[s] = float(np.mean(e[ok] / cov[ok])) if ok.any() else np.nan
            P = "home" if P0[k] == 1 else "away"; Dd = "away" if P == "home" else "home"
            out[k] = [vals[P], vals[Dd], vals["home"], vals["away"]]
            k += 1
    return out


KIT = kit_effort()


# ---------------------------------------------------------------- variable sets

def t1_matrix(names, kit=False):
    cols = []
    for n in names:
        if kit and n in ("effort_P", "effort_D"):
            cols.append(KIT[:, 0 if n == "effort_P" else 1])
        else:
            cols.append(hs.col(D, n))
    return np.column_stack(cols)


T1_LOAD = ["effort_P", "effort_D"]
T1_STATE = hs.STATE
T1_ALL = [v for v in hs.T1_VARS if v not in T1_LOAD]
T1_SETS = {"1 load only": T1_LOAD, "2 state only": T1_STATE, "3 state + load": T1_STATE + T1_LOAD,
           "4 all without load": T1_ALL, "5 all with load (our model)": T1_ALL + T1_LOAD,
           "6 all, kit effort40": T1_ALL + T1_LOAD}


def t2_matrix(train, part, kit=False):
    # Task 2 design (home view), centring on the training rows; part selects the blocks
    state = [hs.col(D, "control_home_now") - 0.5, S] + [S * (hs.col(D, f) - np.nanmean(hs.col(D, f)[train])) for f in hs.STATE]
    tactical = [S * (hs.col(D, f) - np.nanmean(hs.col(D, f)[train])) for f in hs.SIGNED if f not in hs.STATE] + \
               [hs.col(D, f) for f in hs.DYNAMICS]
    load = [KIT[:, 2], KIT[:, 3]] if kit else [hs.col(D, "effort_home"), hs.col(D, "effort_away")]
    blocks = {"load": load, "state": state, "tactical": tactical}
    return np.column_stack(sum((blocks[b] for b in part), []))


T2_SETS = {"1 load only": ["load"], "2 state only": ["state"], "3 state + load": ["state", "load"],
           "4 all without load": ["state", "tactical"], "5 all with load (our model)": ["state", "tactical", "load"],
           "6 all, kit effort40": ["state", "tactical", "load"]}


# ---------------------------------------------------------------- fitting (each match left out; alpha inside)

def lomo(build, target, loss, predict_out):
    pred = None
    for test in MATCHES:
        te, tr = MATCH == test, MATCH != test
        best, best_loss = None, np.inf
        for a in hs.ALPHAS:
            ls = []
            for v in [m for m in MATCHES if m != test]:
                itr, iva = tr & (MATCH != v), MATCH == v
                X = build(itr)
                ls.append(loss(iva, nm.predict_ridge(nm.fit_ridge(X[itr], target[itr], a), X[iva])))
            if np.mean(ls) < best_loss:
                best, best_loss = a, np.mean(ls)
        X = build(tr)
        p = predict_out(te, nm.predict_ridge(nm.fit_ridge(X[tr], target[tr], best), X[te]))
        pred = np.zeros((len(P0),) + p.shape[1:], p.dtype) if pred is None else pred
        pred[te] = p
    return pred


def auc(y, score):
    order = np.argsort(score, kind="mergesort"); r = np.empty(len(score)); r[order] = np.arange(1, len(score) + 1)
    for v in np.unique(score):                                  # average ranks for ties
        m = score == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    pos = y == 1
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


LOSS5 = (Y1[:, :125] != P0[:, None]).any(axis=1).astype(int)


def task1_scores(lab, share, rows):
    return {"macro_f1": hs.kit_scoring.macro_f1(Y1[rows], lab[rows]),
            "switch_mae": float(np.mean(np.abs(np.sum(np.diff(Y1[rows], axis=1) != 0, 1) - np.sum(np.diff(lab[rows], axis=1) != 0, 1)))),
            "auc_loss_5s": auc(LOSS5[rows], 1 - share[rows, :5].mean(axis=1))}


def task2_scores(pred, rows):
    b = p3.bands(pred[rows], rows)
    return {"mae_0_10": b[0], "mae_10_20": b[1], "mae_20_30": b[2], "mae_30_40": b[3], "mae_0_40": float(np.mean(b))}


def rank(x):
    # [review fix 10 Dec] tied values get the average of their ranks (Spearman's definition)
    o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(len(x), dtype=float)
    vals, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return (sums / counts)[inv]


def corr(a, b, spearman=False):
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:     # [review fix] too few pairs or a constant input
        return float("nan")
    if spearman:
        a, b = rank(a), rank(b)
    return float(np.corrcoef(a, b)[0, 1])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    ALL = np.ones(len(P0), bool)
    res = {"task1": {}, "task2": {}}
    t1_pred = {}
    for name, vars_ in T1_SETS.items():
        X = t1_matrix(vars_, kit=name.startswith("6"))
        share = lomo(lambda tr: X, K, lambda va, p: float(np.mean((p - K[va]) ** 2)),
                     lambda te, p: np.clip(p, 0, 1))
        lab = hs.labels_from_share(share, P0)
        t1_pred[name] = (lab, share)
        res["task1"][name] = {"pooled": task1_scores(lab, share, ALL),
                              **{m: task1_scores(lab, share, MATCH == m) for m in MATCHES}}
        print("task 1:", name, "done", flush=True)
    t2_pred = {}
    for name, part in T2_SETS.items():
        kit = name.startswith("6")
        blocks = lomo(lambda tr: t2_matrix(tr, part, kit), T2,
                      lambda va, p: float(np.mean(np.abs(p3.staircase(C_NOW[va][:, None] + p) - HOME[va]))),
                      lambda te, p: C_NOW[te][:, None] + p)
        pred = p3.interpolate(blocks, START)
        t2_pred[name] = pred
        res["task2"][name] = {"pooled": task2_scores(pred, ALL), **{m: task2_scores(pred, MATCH == m) for m in MATCHES}}
        print("task 2:", name, "done", flush=True)

    # paired per-match differences: load added first (3 vs 2) and last (5 vs 4)
    def paired(task, a, b, metric):
        d = np.array([res[task][b][m][metric] - res[task][a][m][metric] for m in MATCHES])
        return {"mean": float(d.mean()), "min": float(d.min()), "max": float(d.max()), "per_match": d.round(5).tolist()}
    pairs = {}
    for task, metrics in (("task1", ["macro_f1", "switch_mae", "auc_loss_5s"]), ("task2", ["mae_0_10", "mae_10_20", "mae_20_30", "mae_30_40", "mae_0_40"])):
        for label, a, b in (("load first (3 vs 2)", "2 state only", "3 state + load"),
                            ("load last (5 vs 4)", "4 all without load", "5 all with load (our model)"),
                            ("kit effort40 vs ours (6 vs 5)", "5 all with load (our model)", "6 all, kit effort40")):
            pairs[f"{task} {label}"] = {mt: paired(task, a, b, mt) for mt in metrics}

    # correlations of load with every other variable
    cor = {"task1": {}, "task2": {}}
    for ln in T1_LOAD:
        cor["task1"][ln] = {v: {"pearson": corr(hs.col(D, ln), hs.col(D, v)), "spearman": corr(hs.col(D, ln), hs.col(D, v), True)}
                            for v in T1_ALL}
    t2_vars = ["control_home_now"] + hs.SIGNED + hs.DYNAMICS
    for ln in ("effort_home", "effort_away"):
        cor["task2"][ln] = {v: {"pearson": corr(hs.col(D, ln), (S * hs.col(D, v)) if v in hs.SIGNED else hs.col(D, v)),
                                "spearman": corr(hs.col(D, ln), (S * hs.col(D, v)) if v in hs.SIGNED else hs.col(D, v), True)}
                            for v in t2_vars}
    extra = {"loads_correlation": {"P_vs_D": corr(hs.col(D, "effort_P"), hs.col(D, "effort_D")),
                                   "home_vs_away": corr(hs.col(D, "effort_home"), hs.col(D, "effort_away"))},
             "ours_vs_kit_effort": {"P": corr(hs.col(D, "effort_P"), KIT[:, 0]), "D": corr(hs.col(D, "effort_D"), KIT[:, 1])},
             "missing_share": {n: float(np.mean(~np.isfinite(hs.col(D, n)))) for n in ("effort_P", "effort_D", "effort_home", "effort_away")}}
    (OUT / "load.json").write_text(json.dumps({"scores": res, "paired": pairs, "correlations": cor, "extra": extra}, indent=1))

    print("\nTASK 1 (Ridge, 0.5)              F1     MAE    AUC5s")
    for n, r in res["task1"].items():
        p = r["pooled"]; print(f"  {n:32s} {p['macro_f1']:.4f} {p['switch_mae']:.3f} {p['auc_loss_5s']:.3f}")
    print("\nTASK 2 (Ridge, interpolated)     0-10   10-20  20-30  30-40  0-40 (pp)")
    for n, r in res["task2"].items():
        p = r["pooled"]; print(f"  {n:32s} " + " ".join(f"{p[k]:6.3f}" for k in ("mae_0_10", "mae_10_20", "mae_20_30", "mae_30_40", "mae_0_40")))
    print("\nPAIRED (mean diff; per match)")
    for k, v in pairs.items():
        for mt, d in v.items():
            print(f"  {k:42s} {mt:12s} {d['mean']:+.4f}  {d['per_match']}")
    print("\nCORRELATIONS of load (|r| max):")
    for task in cor:
        for ln, dct in cor[task].items():
            top = sorted(dct.items(), key=lambda kv: -abs(kv[1]["pearson"]))[:3]
            print(f"  {task} {ln}: max |pearson| {max(abs(x['pearson']) for x in dct.values()):.3f}, max |spearman| {max(abs(x['spearman']) for x in dct.values()):.3f}; top: " +
                  ", ".join(f"{k} {x['pearson']:+.2f}/{x['spearman']:+.2f}" for k, x in top))
    print("\nextra:", json.dumps(extra))
