"""
Project plan, phase 1.5-1.7: the harness, the baselines and the starting model.

The harness (used by every later phase):
  - windows = the official-format windows of the 6 matches (outputs/windows/*.npz, built by build_windows.py);
  - each match is left out once: models are trained on the other 5 (penalties chosen inside those 5 only, each of
    them left out in turn) and predict the left-out match;
  - scores = the kit's own scoring code (starting_kit_v2/scoring_program/scoring.py): macro F1, switch MAE and the 4
    control bands, pooled over the 6 left-out matches and match by match.
Models here (NumPy only, pipeline/numpy_models.py):
  baselines   persistence; mean switches / mean control (training matches); the kit's staff baseline (its own
              features.py variables + Ridge alpha 10, as in train.py, but trained on the training matches)
  starting    the TT2 Ridge models, unchanged: Task 1 = 18 variables -> share of each second kept by the team on the
              ball, >= 0.5 keeps it; Task 2 = 22 variables (home view, centred on the training matches) -> change of
              the home share in each second, added to the current share; each second repeated over its 25 frames
Run from the repository root:  python pipeline/evaluation_harness.py      Results: outputs/phase1/
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paths import KIT_DIR as KIT  # noqa: E402  (folders outside git: see paths.py)
sys.path.insert(0, str(ROOT / "pipeline"))
import numpy_models as nm  # noqa: E402

_s = importlib.util.spec_from_file_location("kit_scoring", KIT / "scoring_program" / "scoring.py")
kit_scoring = importlib.util.module_from_spec(_s); _s.loader.exec_module(kit_scoring)

MATCHES = ["J03WMX", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
OUT = ROOT / "outputs" / "phase1"
ALPHAS = [1.0, 10.0, 100.0, 1000.0]                       # the team's Ridge grid
STATE = ["time_since_switch", "switches_40s", "switches_120s", "poss_share_60s", "poss_share_300s"]
BALL = ["ball_speed", "ball_free", "near_touchline", "near_goalline", "out_soon"]
T1_VARS = STATE + ["ball_x", "ball_y_abs", "control_P", "proximity_ratio", "pressure_carrier", "support_area"] + \
    BALL + ["effort_P", "effort_D"]
SIGNED = STATE + ["ball_x", "ball_y_abs", "proximity_ratio", "pressure_carrier", "support_area"] + BALL
DYNAMICS = ["control_trend", "proj_change_2s", "proj_change_5s"]


# ---------------------------------------------------------------- data

def load():
    parts = [dict(np.load(ROOT / "outputs" / "windows" / f"{m}.npz")) for m in MATCHES]
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k not in ("feature_names", "extra_names")}
    D["names"] = list(parts[0]["feature_names"])
    if "extra_names" in parts[0]:                           # Task 1 blocks: appended as extra columns
        D["features"] = np.hstack([D["features"], D.pop("extra_features")])
        D["names"] += list(parts[0]["extra_names"])
    D["match"] = np.concatenate([[m] * len(p["ids"]) for m, p in zip(MATCHES, parts)])
    return D


def col(D, name):
    return D["features"][:, D["names"].index(name)]


def kept_share(D):
    # Task 1 Ridge target: share of each of the 40 seconds kept by the team on the ball at the cutoff
    return (D["task1_target"].reshape(-1, 40, 25) == D["p0"][:, None, None]).mean(axis=2)


def task2_design(D, train):
    # TT2 Task 2 variables, home view; the signed variables are centred with the training matches' means
    s = np.where(D["p0"] == 1, 1.0, -1.0)
    cols = [col(D, "control_home_now") - 0.5, s]
    for f in SIGNED:
        x = col(D, f)
        cols.append(s * (x - np.nanmean(x[train])))
    cols += [col(D, f) for f in DYNAMICS] + [col(D, "effort_home"), col(D, "effort_away")]
    return np.column_stack(cols)


# ---------------------------------------------------------------- scoring (the kit's own code)

def score(D, rows, lab1, home2):
    y = {"task1": D["task1_target"][rows], "task2": np.stack([D["task2_target"][rows], 1 - D["task2_target"][rows]], -1),
         "task3": np.zeros((rows.sum() if rows.dtype == bool else len(rows), 2), dtype=int)}
    p = {"task1": lab1[rows], "task2": np.stack([home2[rows], 1 - home2[rows]], -1), "task3": y["task3"]}
    s = kit_scoring.metrics(y, p)
    return {k: v for k, v in s.items() if not k.endswith("_points")}


def table(D, preds):
    out = {}
    for name, (lab1, home2) in preds.items():
        out[name] = {"pooled": score(D, np.ones(len(lab1), bool), lab1, home2)}
        for m in MATCHES:
            out[name][m] = score(D, D["match"] == m, lab1, home2)
    return out


# ---------------------------------------------------------------- models

def labels_from_share(share, p0):
    return np.repeat(np.where(share >= 0.5, p0[:, None], 3 - p0[:, None]), 25, axis=1).astype(np.int64)


def frames_from_blocks(blocks):
    return np.repeat(np.clip(blocks, 0, 1), 25, axis=1)


def choose_alpha(X, Y, train, loss, predict_fn):
    # inner loop: each training match left out in turn; the alpha with the lowest mean loss wins
    best, best_loss = None, np.inf
    for a in ALPHAS:
        ls = []
        for v in np.unique(MATCH[train]):
            tr, va = train & (MATCH != v), train & (MATCH == v)
            m = nm.fit_ridge(X[tr], Y[tr], a)
            ls.append(loss(va, predict_fn(m, va)))
        if np.mean(ls) < best_loss:
            best, best_loss = a, np.mean(ls)
    return best


def run(D):
    n = len(D["ids"])
    p0 = D["p0"]
    K = kept_share(D)
    C_NOW = col(D, "control_home_now")
    preds, chosen = {}, {"task1": {}, "task2": {}}
    L = {k: np.zeros((n, 1000), dtype=np.int64) for k in ("persistence", "mean", "staff", "start")}
    H = {k: np.zeros((n, 1000)) for k in ("persistence", "mean", "staff", "start")}
    X1 = np.column_stack([col(D, f) for f in T1_VARS])
    S = D["staff_features"]
    home_frac = (D["task1_target"].reshape(-1, 40, 25) == 1).mean(axis=2)
    home_ctrl = D["task2_target"].reshape(-1, 40, 25).mean(axis=2)
    for test in MATCHES:
        te, tr = MATCH == test, MATCH != test
        # persistence
        L["persistence"][te] = np.repeat(p0[te][:, None], 1000, axis=1)
        H["persistence"][te] = np.repeat(D["control_at_cutoff"][te][:, None], 1000, axis=1)
        # mean switches (team's TT2 baseline: rounded training mean, placed evenly) / mean control
        n_sw = int(round(np.mean(np.sum(np.diff(D["task1_target"][tr], axis=1) != 0, axis=1))))
        lab = np.repeat(p0[te][:, None], 1000, axis=1).astype(np.int64)
        for k in range(1, n_sw + 1):
            fr = int(1000 * k / (n_sw + 1)); lab[:, fr:] = 3 - lab[:, fr:]
        L["mean"][te] = lab
        H["mean"][te] = D["task2_target"][tr].mean()
        # staff baseline (kit: Ridge alpha 10 on its own variables; Home fraction / home control per second)
        for task, Yb in (("task1", home_frac), ("task2", home_ctrl)):
            mu, sc = S[tr].mean(axis=0), S[tr].std(axis=0); sc[sc < 1e-8] = 1
            A = np.column_stack([np.ones(tr.sum()), (S[tr] - mu) / sc])
            pen = np.eye(A.shape[1]) * 10.0; pen[0, 0] = 0
            coef = np.linalg.solve(A.T @ A + pen, A.T @ Yb[tr])
            pr = np.column_stack([np.ones(te.sum()), (S[te] - mu) / sc]) @ coef
            if task == "task1":
                L["staff"][te] = np.repeat(np.where(pr >= 0.5, 1, 2), 25, axis=1)
            else:
                H["staff"][te] = frames_from_blocks(pr)
        # starting model, Task 1
        a1 = choose_alpha(X1, K, tr, lambda va, p: float(np.mean((p - K[va]) ** 2)), lambda m, va: nm.predict_ridge(m, X1[va]))
        m1 = nm.fit_ridge(X1[tr], K[tr], a1)
        L["start"][te] = labels_from_share(np.clip(nm.predict_ridge(m1, X1[te]), 0, 1), p0[te])
        # starting model, Task 2 (centring with the training matches; inside the inner loop, with its own training)
        X2 = task2_design(D, tr)
        T2 = home_ctrl - C_NOW[:, None]

        def t2_loss(va, p):
            return float(np.mean(np.abs(frames_from_blocks(C_NOW[va][:, None] + p) - D["task2_target"][va])))

        best, best_loss = None, np.inf
        for a in ALPHAS:
            ls = []
            for v in np.unique(MATCH[tr]):
                itr, iva = tr & (MATCH != v), tr & (MATCH == v)
                Xi = task2_design(D, itr)
                ls.append(t2_loss(iva, nm.predict_ridge(nm.fit_ridge(Xi[itr], T2[itr], a), Xi[iva])))
            if np.mean(ls) < best_loss:
                best, best_loss = a, np.mean(ls)
        m2 = nm.fit_ridge(X2[tr], T2[tr], best)
        H["start"][te] = frames_from_blocks(C_NOW[te][:, None] + nm.predict_ridge(m2, X2[te]))
        chosen["task1"][test], chosen["task2"][test] = a1, best
    names = {"persistence": "Persistence (baseline)", "mean": "Mean switches / mean control (baseline)",
             "staff": "Staff baseline (kit)", "start": "Starting model (TT2 Ridge)"}
    preds = {names[k]: (L[k], H[k]) for k in names}
    return preds, chosen


def fmt(results):
    keys = ["macro_f1", "switch_count_mae", "control_mae_0_10", "control_mae_10_20", "control_mae_20_30",
            "control_mae_30_40"]
    lines = ["| Model | Macro F1 ↑ | Switch MAE ↓ | Control 0–10 ↓ | 10–20 ↓ | 20–30 ↓ | 30–40 ↓ |",
             "|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        p = r["pooled"]
        lines.append(f"| {name} | {p[keys[0]]:.3f} | {p[keys[1]]:.2f} | " + " | ".join(f"{p[k]:.2f}" for k in keys[2:]) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    D = load()
    MATCH = D["match"]
    preds, chosen = run(D)
    res = table(D, preds)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scores.json").write_text(json.dumps({"scores": res, "alpha_chosen": chosen}, indent=1))
    np.savez_compressed(OUT / "predictions.npz", **{f"{k}|task1": v[0] for k, v in preds.items()},
                        **{f"{k}|task2": v[1] for k, v in preds.items()})
    sw = np.sum(np.diff(D["task1_target"], axis=1) != 0, axis=1)
    print(f"windows: {len(D['ids'])}; real switches per 40-s window: mean {sw.mean():.2f}, "
          f"share with 0: {np.mean(sw == 0):.0%}")
    print(fmt(res))
    print("alpha chosen:", chosen)
