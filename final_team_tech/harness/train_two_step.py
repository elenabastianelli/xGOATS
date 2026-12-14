"""
[TWO-STEP, 12 Dec] Task 1 two-step model (submission/two_step.py): fair check of the 4 variants and final weights.

Variants (part A; parts B and C are the same in all four):
  pca_role_load      OFFICIAL until 13 Dec. Load first (effort_P, effort_D), then the first 6 principal components of the other
                     24 variables, then the ball carrier's role (depth, goalkeeper yes/no, width)
  pca_role_noload    the same without load
  full_role_load     load first, the 24 other variables as they are, the carrier's role
  full_role_noload   the same without load
  <variant>_plus     (13 Dec, Elena) the same 4, plus 4 football variables as they are, before the role: long and short
                     pass share of the team on the ball (t1_football_features.pass_shares) and the players behind /
                     ahead of the ball (d_behind_ball, p_ahead_ball, block E of t1_extra_features). RESULTS_TWO_STEP.md 7c.
                     pca_role_load_plus = OFFICIAL in the v3 package (14 Dec).
  pca_role_load_plus_momentum  (v4, 14 Dec, Elena) pca_role_load_plus + the momentum of the match (two_step.momentum:
                     where the ball has been over the last 10 minutes, seen by the team on the ball), after the role.
                     OFFICIAL since v4 (harness/phase17_v4.py).
Part B: N = round(k * tempo of the last 10 minutes); k = median regression through the origin on the training windows.
Part C: exact decoding with N changes. Penalty C of the 40 logistic regressions: chosen inside the training matches
(each one left out once, mean log-loss), grid 0.01 / 0.1 / 1, as in train_final.py. PCA_K = 6: the number chosen inside
the training matches in 5 of 6 folds on 12 Dec (Corso/.../due-passi/risultati_selezione_pca.json).

Needs outputs/windows, outputs/windows_t1extra (harness/build_t1_extra.py), outputs/windows_twostep
(harness/build_two_step_features.py) and outputs/windows_football (harness/build_football_features.py). Run from final_team_tech/ (Python 3.11 + numpy):
    python harness/train_two_step.py --evaluate          # each match left out once, all variants -> table + json
    python harness/train_two_step.py                     # all 6 matches -> outputs/two_step/<variant>.npz and
                                                         #   submission/task1_two_step.npz (= the official variant)
    python harness/train_two_step.py --exclude J03WPY    # 5 matches -> outputs/two_step/<variant>_without_J03WPY.npz
"""
import argparse
import json
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness")); sys.path.insert(0, str(ROOT / "submission"))
import harness as hs  # noqa: E402
import npmodels as nm  # noqa: E402
import two_step as ts  # noqa: E402

VARIANTS = {"pca_role_load": dict(pca=True, load=True, role=True),
            "pca_role_noload": dict(pca=True, load=False, role=True),
            "full_role_load": dict(pca=False, load=True, role=True),
            "full_role_noload": dict(pca=False, load=False, role=True)}
VARIANTS.update({f"{k}_plus": dict(v, plus=True) for k, v in list(VARIANTS.items())})
VARIANTS["pca_role_load_plus_momentum"] = dict(VARIANTS["pca_role_load_plus"], momentum=True)   # v4
OFFICIAL = "pca_role_load_plus_momentum"   # v4, 14 Dec (v3: pca_role_load_plus; before: pca_role_load)
PCA_K = 6
C_GRID = (0.01, 0.1, 1.0)
OUT = ROOT / "outputs" / "two_step"


def load_data():
    D = hs.load()
    parts_b = [np.load(ROOT / "outputs" / "windows_t1extra" / f"{m}.npz") for m in hs.MATCHES]
    parts_t = [np.load(ROOT / "outputs" / "windows_twostep" / f"{m}.npz") for m in hs.MATCHES]
    for parts in (parts_b, parts_t):
        assert (np.concatenate([p["ids"] for p in parts]) == D["ids"]).all()
        names = [str(s) for s in parts[0]["names"]]
        X = np.concatenate([p["features"] for p in parts])
        D["features"] = np.hstack([D["features"], X]); D["names"] += names
    football = [np.load(ROOT / "outputs" / "windows_football" / f"{m}.npz") for m in hs.MATCHES]
    assert (np.concatenate([p["ids"] for p in football]) == D["ids"]).all()
    fnames = [str(s) for s in football[0]["names"]]
    fX = np.concatenate([p["features"] for p in football])
    plus_col = lambda n: fX[:, fnames.index(n)] if n in fnames else hs.col(D, n)
    raw = {"load": np.column_stack([hs.col(D, f) for f in ts.LOAD]),
           "plus": np.column_stack([plus_col(f) for f in ts.PLUS]),
           "rest": np.column_stack([hs.col(D, f) for f in ts.REST]),
           "role": np.column_stack([hs.col(D, f) for f in ts.ROLE]),
           "momentum": np.column_stack([hs.col(D, f) for f in ts.MOMENTUM])}
    return D, raw, hs.col(D, "tempo_10min"), (hs.kept_share(D) > 0.5).astype(float), \
        np.sum(np.diff(D["task1_target"], axis=1) != 0, axis=1).astype(float)


D, RAW, TEMPO, KEEP, NSW = load_data()
MATCH, P0 = D["match"], D["p0"].astype(int)


def _block_prep(X):
    p = nm.fit_prepare(X)
    return p, nm.prepare(p, X)


def fit_design(rows, v):
    """Preprocessing of part A fitted on the rows (medians, means, scales, principal components). Returns the weights
    dict (without the 40 regressions) and the design matrix of those rows."""
    w = {"use_pca": int(v["pca"]), "use_load": int(v["load"]), "use_role": int(v["role"]),
         "names_load": np.array(ts.LOAD), "names_rest": np.array(ts.REST), "names_role": np.array(ts.ROLE)}
    if v.get("plus"):
        w["use_plus"], w["names_plus"] = 1, np.array(ts.PLUS)
    if v.get("momentum"):
        w["use_momentum"], w["names_momentum"] = 1, np.array(ts.MOMENTUM)
    blocks = ("load", "rest", "role") + (("plus",) if v.get("plus") else ()) + (("momentum",) if v.get("momentum") else ())
    for b in blocks:
        p, _ = _block_prep(RAW[b][rows])
        w[f"{b}_median"], w[f"{b}_mean"], w[f"{b}_scale"] = p["median"], p["mean"], p["scale"]
    if v["pca"]:
        z = nm.prepare({k: w[f"rest_{k}"] for k in ("median", "mean", "scale")}, RAW["rest"][rows])
        mu = z.mean(axis=0)
        _, s, Vt = np.linalg.svd(z - mu, full_matrices=False)
        V = Vt[:PCA_K].T
        sd = ((z - mu) @ V).std(axis=0); sd[sd == 0] = 1
        w["pca_mean"], w["pca_V"], w["pca_sd"] = mu, V, sd
        w["pca_explained"] = float((s[:PCA_K] ** 2).sum() / (s ** 2).sum())
    else:
        w["pca_mean"], w["pca_V"], w["pca_sd"] = np.zeros(len(ts.REST)), np.eye(len(ts.REST)), np.ones(len(ts.REST))
        w["pca_explained"] = 1.0
    return w, design_rows(w, rows)


def design_rows(w, rows):
    return ts.design({b: RAW[b][rows] for b in RAW}, w)


def fit_part_a(rows, v, C):
    w, Z = fit_design(rows, v)
    fits = [nm.fit_logistic(Z, KEEP[rows, b], C) for b in range(40)]
    w["coef"] = np.array([f["coef"] for f in fits]); w["intercept"] = np.array([f["intercept"] for f in fits])
    w["C"] = C
    return w


def fit_part_b(rows, w):
    ok = rows & np.isfinite(TEMPO) & (TEMPO > 0)
    r, wt = NSW[ok] / TEMPO[ok], TEMPO[ok]
    o = np.argsort(r); cw = np.cumsum(wt[o])
    w["tempo_k"] = float(r[o][np.searchsorted(cw, cw[-1] / 2)])     # weighted median of n / tempo = LAD through 0
    w["tempo_median"] = float(np.nanmedian(TEMPO[rows]))            # used only if a window has < 0.5 min of play
    w["tempo_window_minutes"] = ts.TEMPO_FRAMES / ts.FPS / 60
    return w


def predict_rows(w, rows):
    Q = ts.probabilities(design_rows(w, rows), w)
    N = np.array([ts.n_changes(t, w) for t in TEMPO[rows]])
    return ts.frame_labels(ts.decode(Q, N), P0[rows]), Q, N


def choose_C(rows, v):
    """Mean log-loss with each training match left out once."""
    loss = {}
    pool = [m for m in hs.MATCHES if (rows & (MATCH == m)).any()]
    for C in C_GRID:
        ls = []
        for m in pool:
            tr, va = rows & (MATCH != m), rows & (MATCH == m)
            w = fit_part_a(tr, v, C)
            q = np.clip(ts.probabilities(design_rows(w, va), w), 1e-9, 1 - 1e-9)
            ls.append(float(-np.mean(KEEP[va] * np.log(q) + (1 - KEEP[va]) * np.log(1 - q))))
        loss[C] = float(np.mean(ls))
    return min(loss, key=loss.get), loss


def train(rows, v):
    C, loss = choose_C(rows, v)
    w = fit_part_b(rows, fit_part_a(rows, v, C))
    w["C_loss"] = json.dumps(loss)
    return w


def outer_fold(args):
    name, test = args
    w = train(MATCH != test, VARIANTS[name])
    lab, Q, N = predict_rows(w, MATCH == test)
    return name, test, lab, N, float(w["C"]), float(w["tempo_k"])


def scores(rows, lab):
    y = D["task1_target"][rows]
    return {"f1": float(hs.kit_scoring.macro_f1(y, lab)),
            "switch_mae": float(np.mean(np.abs(np.sum(np.diff(y, axis=1) != 0, axis=1) -
                                               np.sum(np.diff(lab, axis=1) != 0, axis=1)))),
            "switches_predicted": float(np.mean(np.sum(np.diff(lab, axis=1) != 0, axis=1)))}


def evaluate():
    jobs = [(n, m) for n in VARIANTS for m in hs.MATCHES]
    with Pool(min(12, len(jobs))) as pool:
        res = pool.map(outer_fold, jobs)
    staff = json.loads((ROOT / "outputs" / "phase8" / "hybrid.json").read_text())["S0 staff baseline (kit recipe, alpha 10)"]
    out = {"staff baseline": {"f1": staff["f1"], "switch_mae": staff["switch_mae"], "by_match": staff["by_match"]}}
    lines = [f"{'variant':18s} {'F1':>6s} {'MAE':>5s} {'pred':>5s}   F1 > staff  MAE < staff   C chosen   k (tempo)"]
    lines.append(f"{'staff baseline':18s} {staff['f1']:6.3f} {staff['switch_mae']:5.2f}")
    for name in VARIANTS:
        lab = np.zeros((len(MATCH), 1000), np.int64); by, Cs, ks = {}, {}, {}
        for n_, m, l, N, C, k in res:
            if n_ == name:
                lab[MATCH == m] = l; Cs[m] = C; ks[m] = round(k, 3)
        for m in hs.MATCHES:
            by[m] = scores(MATCH == m, lab[MATCH == m])
        allr = np.ones(len(MATCH), bool)
        s = scores(allr, lab)
        bf = sum(by[m]["f1"] > staff["by_match"][m]["f1"] for m in hs.MATCHES)
        bm = sum(by[m]["switch_mae"] < staff["by_match"][m]["switch_mae"] for m in hs.MATCHES)
        out[name] = {**s, "by_match": by, "C_chosen": Cs, "tempo_k": ks, "F1 better than staff in": bf,
                     "MAE better than staff in": bm}
        lines.append(f"{name:18s} {s['f1']:6.3f} {s['switch_mae']:5.2f} {s['switches_predicted']:5.2f}   {bf}/6         "
                     f"{bm}/6         {sorted(set(Cs.values()))}   {min(ks.values())}-{max(ks.values())}")
    lines.append("\nby match (F1 / MAE):")
    lines.append(f"{'':18s} " + " ".join(f"{m:>13s}" for m in hs.MATCHES))
    lines.append(f"{'staff baseline':18s} " + " ".join(
        f"{staff['by_match'][m]['f1']:6.3f}/{staff['by_match'][m]['switch_mae']:5.2f}" for m in hs.MATCHES))
    for name in VARIANTS:
        lines.append(f"{name:18s} " + " ".join(
            f"{out[name]['by_match'][m]['f1']:6.3f}/{out[name]['by_match'][m]['switch_mae']:5.2f}" for m in hs.MATCHES))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "evaluation.json").write_text(json.dumps(out, indent=1))
    (OUT / "evaluation.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def train_all(exclude):
    rows = MATCH != exclude if exclude else np.ones(len(MATCH), bool)
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(len(VARIANTS)) as pool:
        ws = pool.starmap(train, [(rows, v) for v in VARIANTS.values()])
    for name, w in zip(VARIANTS, ws):
        w["variant"] = name; w["trained_on"] = np.array([m for m in hs.MATCHES if m != exclude])
        target = OUT / f"{name}{'_without_' + exclude if exclude else ''}.npz"
        np.savez(target, **w)
        print(f"{target.relative_to(ROOT)}: C {w['C']}, k {w['tempo_k']:.4f}, tempo median {w['tempo_median']:.3f}, "
              f"PCA variance {w['pca_explained']:.2f}, columns {w['coef'].shape[1]}", flush=True)
        if name == OFFICIAL and not exclude:
            shutil.copy(target, ROOT / "submission" / "task1_two_step.npz")
            print("  -> copied to submission/task1_two_step.npz (official variant)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Two-step Task 1 model: fair check and final weights.")
    ap.add_argument("--evaluate", action="store_true", help="leave each match out once and score the 4 variants")
    ap.add_argument("--exclude", choices=hs.MATCHES, help="leave this match out of training (e.g. J03WPY)")
    a = ap.parse_args()
    evaluate() if a.evaluate else train_all(a.exclude)
