"""
[PHASE 9, 13 Dec] Task 1: the 4 two-step variants of 12 Dec (PCA or the 24 variables as they are; with or without
load; carrier role always), redone with the new variables as extra standardised columns next to part A:
  plus_all (8): long_pass_share_P/_D, short_pass_share_P/_D (passes of the half), clearances_5min, d_behind_ball
                (outfield players of the team without the ball between the ball and their own goal), p_ahead_ball
                (outfield players of the team on the ball ahead of the ball; the others are behind it), goal_diff_P
                (goals of the current half, team on the ball minus the other; the history holds one half only)
  plus_P   (6): the same without the two shares of the team without the ball
  plus_long (1): long_pass_share_P only (the one variable that stood out one at a time, docs/03-task1-possession.md)
  plus_pass_P (2): long_pass_share_P and short_pass_share_P
  plus_pass_behind_P (4): plus_pass_P + d_behind_ball + p_ahead_ball (13 Dec evening)
  plus_pass_behind_both (6): the same with the long and short pass shares of both teams
Checks: plus_all INSIDE the PCA of the 24 (6 / 8 / 10 components, chosen inside the training matches), and the 4
variables never tried before one at a time on the official model.
Penalty C chosen inside the training matches; each match left out once; kit scoring (task1_football_features_pca.py).
Run from the repository root (after pipeline/build_football_features.py):  python experiments/task1_variants_with_football_features.py
Output: outputs/phase9/task1_four_models_plus.json
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import task1_football_features_pca as fp  # noqa: E402

hs, tt = fp.hs, fp.tt
parts = [np.load(ROOT / "outputs" / "windows_football" / f"{m}.npz") for m in hs.MATCHES]
F1N = [str(x) for x in parts[0]["names"]]
F2N = [str(x) for x in parts[0]["names2"]]
F1X = np.concatenate([p["features"] for p in parts])
F2X = np.concatenate([p["features2"] for p in parts])


def column(name):
    if name in F1N:
        return F1X[:, F1N.index(name)]
    if name in F2N:
        return F2X[:, F2N.index(name)]
    return hs.col(fp.D, name)                     # block E of t1_extra_features.py


PLUS_ALL = ["long_pass_share_P", "long_pass_share_D", "short_pass_share_P", "short_pass_share_D",
            "clearances_5min", "d_behind_ball", "p_ahead_ball", "goal_diff_P"]
PLUS_P = [n for n in PLUS_ALL if n not in ("long_pass_share_D", "short_pass_share_D")]
NEVER_TRIED = ["clearances_5min", "d_behind_ball", "p_ahead_ball", "goal_diff_P"]
fp.BLOCKS["plus_all"] = np.column_stack([column(n) for n in PLUS_ALL])
fp.BLOCKS["plus_P"] = np.column_stack([column(n) for n in PLUS_P])
fp.BLOCKS["plus_long"] = column("long_pass_share_P")[:, None]
fp.BLOCKS["plus_pass_P"] = np.column_stack([column("long_pass_share_P"), column("short_pass_share_P")])
fp.BLOCKS["plus_pass_behind_P"] = np.column_stack([column(n) for n in
                                                  ("long_pass_share_P", "short_pass_share_P", "d_behind_ball",
                                                   "p_ahead_ball")])
fp.BLOCKS["plus_pass_behind_both"] = np.column_stack([column(n) for n in
                                                     ("long_pass_share_P", "long_pass_share_D", "short_pass_share_P",
                                                      "short_pass_share_D", "d_behind_ball", "p_ahead_ball")])
fp.BLOCKS["rest_plus"] = np.hstack([tt.RAW["rest"], fp.BLOCKS["plus_all"]])
BASE = {"pca_role_load": [("load", [None]), ("rest", [6]), ("role", [None])],
        "pca_role_noload": [("rest", [6]), ("role", [None])],
        "full_role_load": [("load", [None]), ("rest", [None]), ("role", [None])],
        "full_role_noload": [("rest", [None]), ("role", [None])]}
fp.VARIANTS.clear()
for name, spec in BASE.items():
    fp.VARIANTS[name] = spec
    for plus in ("plus_all", "plus_P", "plus_pass_P", "plus_long", "plus_pass_behind_P", "plus_pass_behind_both"):
        fp.VARIANTS[f"{name} + {plus}"] = spec[:-1] + [(plus, [None])] + spec[-1:]
fp.VARIANTS["pca_role_load, plus_all inside the PCA"] = [("load", [None]), ("rest_plus", [6, 8, 10]),
                                                         ("role", [None])]
for n in NEVER_TRIED:
    fp.BLOCKS[f"only_{n}"] = column(n)[:, None]
    fp.VARIANTS[f"pca_role_load + {n} alone"] = BASE["pca_role_load"][:-1] + [(f"only_{n}", [None])] + [("role", [None])]


if __name__ == "__main__":
    names = list(fp.VARIANTS)
    with Pool(12) as pool:
        res = pool.map(fp.outer, [(n, m) for n in names for m in hs.MATCHES])
    Y, MATCH = fp.D["task1_target"], fp.MATCH
    out = {}
    for name in names:
        lab = np.zeros((len(MATCH), 1000), np.int64); picks = {}
        for n_, m, l, spec, C, expl in res:
            if n_ == name:
                lab[MATCH == m] = l; picks[m] = {"C": C, "components": [k for b, k in spec if k]}
        single = {m: fp.f1(Y[MATCH == m], lab[MATCH == m]) for m in hs.MATCHES}
        out[name] = {"pooled": fp.f1(Y, lab), "single": single, "single_mean": float(np.mean(list(single.values()))),
                     "switch_mae": float(np.abs((np.diff(Y, axis=1) != 0).sum(1)
                                                - (np.diff(lab, axis=1) != 0).sum(1)).mean()),
                     "choices": picks}
    for name in names:
        base = name.split(" + ")[0].split(",")[0]
        if base != name:
            out[name]["vs"] = base
            out[name]["better_in"] = int(sum(out[name]["single"][m] > out[base]["single"][m] for m in hs.MATCHES))
    (ROOT / "outputs" / "phase9" / "task1_four_models_plus.json").write_text(json.dumps(out, indent=1))
    print(f"{'model':44s} {'pooled':>6s} {'mean':>6s} {'MAE':>5s}  " + " ".join(f"{m[-2:]:>5s}" for m in hs.MATCHES)
          + "  better than its base")
    for name, o in out.items():
        print(f"{name:44s} {o['pooled']:6.3f} {o['single_mean']:6.4f} {o['switch_mae']:5.2f}  "
              + " ".join(f"{o['single'][m]:5.3f}" for m in hs.MATCHES) + f"  {o.get('better_in', '')}")
    print("components chosen (inside the PCA):", out["pca_role_load, plus_all inside the PCA"]["choices"])
    for n in NEVER_TRIED:
        x = column(n)
        print(f"{n:16s} per match mean:", {m[-2:]: round(float(x[MATCH == m].mean()), 2) for m in hs.MATCHES},
              f" AUC 5 s {fp.auc(fp.LOST5, x):.3f}")
