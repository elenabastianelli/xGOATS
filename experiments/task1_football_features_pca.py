"""
[PHASE 9, 13 Dec] Task 1, a fifth test variant: more football information in part A ("where") of the two-step
model, then PCA to keep the number of inputs small. Parts B (count = tempo) and C (decoding) do not change, so the
switch error does not change either: only F1 can move.

New variables (37): the 31 of submission/t1_football_features.py (duels, clearance, ball claims, pass height and
length per team, shots, possession of the half, cross, goalkeeper distribution, dribbling, corners and free kicks
beyond the three-quarter line, convex-hull area per team) + 6 shape variables already built for block E/E2
(length, width and main-axis orientation of both teams).

Variants (part A = load first | principal components | carrier's role, as the official model):
  official        PCA of the 24 official variables, 6 components (= pca_role_load, the submitted model)
  E5_k6           PCA of the 24 + 37 = 61 variables, 6 components (same size as the official model)
  E5_kfair        PCA of the 61 variables, number of components chosen inside the training matches
                  (6 / 8 / 10 / 12 / 15 / 20 / 25)
  E5_blocks       check: the official 6 components of the 24 variables + a SEPARATE PCA of the 37 new variables,
                  its number of components chosen inside the training matches (2 / 4 / 6 / 8)
  E5_screened     check: the official model + the new variables that, ON THEIR OWN, rank "the ball is lost within
                  5 s" with |AUC - 0.5| >= 0.10 on the training windows and in the same direction in every training
                  match (chosen again in each fold), as separate standardised columns (no PCA)
  E5_screened_pca same screened variables, but inside ONE PCA with the 24 official variables (6 / 8 / 10 components,
                  chosen inside the training matches)
Penalty C (0.01 / 0.1 / 1) and the numbers of components: chosen together inside the 5 training matches of each fold
(each one left out in turn, mean log-loss), as in train_two_step.py. Each match is left out once; kit scoring.
Run from the repository root (after pipeline/build_football_features.py):  python experiments/task1_football_features_pca.py
Output: outputs/phase9/task1_football_pca.json
"""
import json
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline")); sys.path.insert(0, str(ROOT / "submission"))
import evaluation_harness as hs  # noqa: E402
import numpy_models as nm  # noqa: E402
import train_two_step as tt  # noqa: E402  (data of the official model: windows, load, 24 variables, role, tempo)
import two_step as ts  # noqa: E402
import t1_football_features as ff  # noqa: E402

D, MATCH, P0, KEEP = tt.D, tt.MATCH, tt.P0, tt.KEEP
parts = [np.load(ROOT / "outputs" / "windows_football" / f"{m}.npz") for m in hs.MATCHES]
assert (np.concatenate([p["ids"] for p in parts]) == D["ids"]).all()
NEW = np.hstack([np.concatenate([p["features"] for p in parts]),
                 np.column_stack([hs.col(D, n) for n in ff.SHAPE_FROM_EXTRA])])
NEW_NAMES = ff.NAMES + ff.SHAPE_FROM_EXTRA
BLOCKS = {"load": tt.RAW["load"], "rest": tt.RAW["rest"], "role": tt.RAW["role"], "new": NEW,
          "rest_new": np.hstack([tt.RAW["rest"], NEW])}
C_GRID = (0.01, 0.1, 1.0)
VARIANTS = {   # list of (block, number of components or None) ; grids are searched inside the training matches
    "official": [("load", [None]), ("rest", [6]), ("role", [None])],
    "E5_k6": [("load", [None]), ("rest_new", [6]), ("role", [None])],
    "E5_kfair": [("load", [None]), ("rest_new", [6, 8, 10, 12, 15, 20, 25]), ("role", [None])],
    "E5_blocks": [("load", [None]), ("rest", [6]), ("new", [2, 4, 6, 8]), ("role", [None])],
    "E5_screened": [("load", [None]), ("rest", [6]), ("screened", [None]), ("role", [None])],
    "E5_screened_pca": [("load", [None]), ("rest_screened", [6, 8, 10]), ("role", [None])],
}
SCREEN_MIN = 0.10          # |AUC - 0.5| needed to keep a new variable in E5_screened / E5_screened_pca
LOST5 = (D["task1_target"][:, :125] != P0[:, None]).any(axis=1).astype(int)


def auc(y, s):
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = np.empty(len(s)); r[np.argsort(s, kind="stable")] = np.arange(1, len(s) + 1)
    r = (np.bincount(inv, r) / cnt)[inv]; n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def screen(rows):
    """New variables kept for E5_screened, chosen on the training rows only."""
    keep = []
    for j in range(NEW.shape[1]):
        a = auc(LOST5[rows], NEW[rows, j])
        per = [auc(LOST5[rows & (MATCH == m)], NEW[rows & (MATCH == m), j]) for m in hs.MATCHES
               if (rows & (MATCH == m)).any()]
        if abs(a - 0.5) >= SCREEN_MIN and all((x - 0.5) * (a - 0.5) > 0 for x in per):
            keep.append(j)
    return keep


def fit_design(rows, spec):
    """spec: list of (block, k). Preprocessing fitted on rows: medians, means, scales, principal components."""
    model, cols = [], []
    for block, k in spec:
        p = nm.fit_prepare(BLOCKS[block][rows]); z = nm.prepare(p, BLOCKS[block][rows])
        if k:
            mu = z.mean(axis=0); _, s, Vt = np.linalg.svd(z - mu, full_matrices=False)
            V = Vt[:k].T; sd = ((z - mu) @ V).std(axis=0); sd[sd == 0] = 1
            p.update(mu=mu, V=V, sd=sd, explained=float((s[:k] ** 2).sum() / (s ** 2).sum()))
        model.append((block, k, p))
    return model


def design(model, rows):
    cols = []
    for block, k, p in model:
        z = nm.prepare(p, BLOCKS[block][rows])
        cols.append((z - p["mu"]) @ p["V"] / p["sd"] if k else z)
    return np.column_stack(cols)


def fit_q(rows, spec, C):
    model = fit_design(rows, spec)
    Z = design(model, rows)
    fits = [nm.fit_logistic(Z, KEEP[rows, b], C) for b in range(40)]
    return model, fits


def predict_q(model, fits, rows):
    Z = design(model, rows)
    return np.column_stack([nm.predict_logistic(f, Z) for f in fits])


def choose(rows, name):
    """(numbers of components, C) with the lowest mean log-loss, each training match left out in turn."""
    grids = [g for _, g in VARIANTS[name]]
    best, best_loss, losses = None, np.inf, {}
    for ks, C in product(product(*grids), C_GRID):
        spec = [(b, k) for (b, _), k in zip(VARIANTS[name], ks)]
        ls = []
        for m in [m for m in hs.MATCHES if (rows & (MATCH == m)).any()]:
            tr, va = rows & (MATCH != m), rows & (MATCH == m)
            q = np.clip(predict_q(*fit_q(tr, spec, C), va), 1e-9, 1 - 1e-9)
            ls.append(float(-np.mean(KEEP[va] * np.log(q) + (1 - KEEP[va]) * np.log(1 - q))))
        losses[f"{ks} C={C}"] = float(np.mean(ls))
        if np.mean(ls) < best_loss:
            best, best_loss = (spec, C), np.mean(ls)
    return best, losses


def outer(args):
    name, test = args
    tr, te = MATCH != test, MATCH == test
    kept = screen(tr) if name.startswith("E5_screened") else []
    BLOCKS["screened"] = NEW[:, kept]
    BLOCKS["rest_screened"] = np.hstack([tt.RAW["rest"], NEW[:, kept]])
    (spec, C), _ = choose(tr, name)
    model, fits = fit_q(tr, spec, C)
    Q = predict_q(model, fits, te)
    wb = tt.fit_part_b(tr, {})
    N = np.array([ts.n_changes(t, wb) for t in tt.TEMPO[te]])
    lab = ts.frame_labels(ts.decode(Q, N), P0[te])
    expl = {b: round(p["explained"], 3) for b, k, p in model if k}
    if name.startswith("E5_screened"):
        expl["screened"] = [NEW_NAMES[j] for j in kept]
    return name, test, lab, [(b, k) for b, k in spec], C, expl


def f1(y, p):
    return float(hs.kit_scoring.macro_f1(y, p))


if __name__ == "__main__":
    jobs = [(n, m) for n in VARIANTS for m in hs.MATCHES]
    with Pool(12) as pool:
        res = pool.map(outer, jobs)
    Y = D["task1_target"]; n = len(MATCH)
    pers = np.repeat(P0[:, None], 1000, axis=1).astype(np.int64)
    out = {"persistence": {"single": {m: f1(Y[MATCH == m], pers[MATCH == m]) for m in hs.MATCHES}}}
    out["persistence"]["single_mean"] = float(np.mean(list(out["persistence"]["single"].values())))
    out["persistence"]["pooled"] = f1(Y, pers)
    for name in VARIANTS:
        lab = np.zeros((n, 1000), np.int64); picks = {}
        for n_, m, l, spec, C, expl in res:
            if n_ == name:
                lab[MATCH == m] = l; picks[m] = {"components": spec, "C": C, "variance_kept": expl}
        single = {m: f1(Y[MATCH == m], lab[MATCH == m]) for m in hs.MATCHES}
        sw = np.abs((np.diff(Y, axis=1) != 0).sum(1) - (np.diff(lab, axis=1) != 0).sum(1)).mean()
        out[name] = {"pooled": f1(Y, lab), "single": single, "single_mean": float(np.mean(list(single.values()))),
                     "bands": [f1(Y[:, k * 250:(k + 1) * 250], lab[:, k * 250:(k + 1) * 250]) for k in range(4)],
                     "switch_mae": float(sw), "choices": picks}
    for name in list(VARIANTS)[1:]:
        out[name]["better_than_official_in"] = int(sum(out[name]["single"][m] > out["official"]["single"][m]
                                                       for m in hs.MATCHES))
    (ROOT / "outputs" / "phase9").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "phase9" / "task1_football_pca.json").write_text(json.dumps(out, indent=1, default=str))
    print(f"{'variant':16s} {'F1 pooled':>9s} {'mean 1-match':>12s} {'MAE':>5s}  bands 0-10 10-20 20-30 30-40   "
          + " ".join(f"{m[-2:]:>6s}" for m in hs.MATCHES) + "  better than official")
    for name, o in out.items():
        line = f"{name:16s} {o['pooled']:9.3f} {o['single_mean']:12.3f} "
        line += f"{o['switch_mae']:5.2f}  " + " ".join(f"{x:5.3f}" for x in o["bands"]) if "bands" in o else f"{'':5s}  {'':23s}"
        line += "   " + " ".join(f"{o['single'][m]:6.3f}" for m in hs.MATCHES)
        line += f"  {o.get('better_than_official_in', '')}"
        print(line)
    for name in VARIANTS:
        print(name, {m[-2:]: (c["components"], c["C"], c["variance_kept"]) for m, c in out[name]["choices"].items()})
