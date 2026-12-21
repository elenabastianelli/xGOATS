"""
[PHASE 17, 14 Dec] The v4 package against v3, both tasks, each match left out once.

v4 = v3 + two additions, the only ones that held up in the 14 Dec tests (private notes; the zone densities, block
heights, smoothed intensity, fouls and stoppages, possession-spell length and chances did not help):
  Task 1  part A gets the momentum of the match (submission/two_step.momentum): where the ball has been over the last
          10 minutes, seen by the team on the ball now (mean x and attacking-third minus defensive-third share), as 2
          more columns after the role. Variant pca_role_load_plus_momentum of pipeline/train_two_step.py.
  Task 2  one more Ridge variable, tempo_5min: possession changes per minute of play over the last 5 minutes
          (two_step.tempo), an idea from an exploratory team branch, there on top of the older grid-control
          base. pipeline/train_v4_models.py, the last column.
Task 1: C chosen inside the training matches; decoding two-step (decode) and hybrid (decode_hybrid, the final one).
Mean of the single-match macro F1 (the final evaluation scores one hidden match), switch-count MAE, part-A log-loss.
Task 2: Ridge with alpha chosen inside, smooth output; MAE x 100 in the kit's 4 bands.
Overfitting check (as docs/02-methods.md): the same models scored on their 5 training matches.
Results (14 Dec):
  Task 1 hybrid F1 0.6608 -> 0.6686 (+0.0079 ± 0.0059, better in 5 of 6, worse in 1); two-step 0.6603 -> 0.6666;
         switch MAE 1.86 both; log-loss 0.5494 -> 0.5478; training-left-out gap of the F1 -0.017 -> -0.013.
  Task 2 0-40 s 8.37 -> 8.16 (-0.25 ± 0.14, better in 4 of 6; 0-10 s better in 6 of 6); gap +6.8 % -> +7.9 %.
Run from the repository root:  python experiments/v4_evaluation.py      Output: outputs/phase17/v4.json
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "pipeline")); sys.path.insert(0, str(ROOT / "submission"))
import evaluation_harness as hs  # noqa: E402
import numpy_models as nm  # noqa: E402
import train_two_step as tt  # noqa: E402
import train_v4_models as fin  # noqa: E402
import two_step as ts  # noqa: E402

OUT = ROOT / "outputs" / "phase17"
T1 = {"v3": "pca_role_load_plus", "v4": "pca_role_load_plus_momentum"}
ALL = np.ones(len(tt.MATCH), bool)


def logloss(y, q):
    q = np.clip(q, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def t1_fold(args):
    name, test = args
    w = tt.train(tt.MATCH != test, tt.VARIANTS[T1[name]])
    _, Q, N = tt.predict_rows(w, ALL)                       # every window: left-out match and training matches
    return name, test, Q, N, float(w["C"])


def task1():
    with Pool(12) as pool:
        res = pool.map(t1_fold, [(n, m) for n in T1 for m in hs.MATCHES], chunksize=1)
    y, match = tt.D["task1_target"], tt.MATCH
    nsw = lambda a: np.sum(np.diff(a, axis=1) != 0, axis=1)
    f1 = lambda rows, lab: float(hs.kit_scoring.macro_f1(y[rows], lab[rows]))
    out = {}
    for name in T1:
        keep2 = np.zeros((len(match), 40), bool); keeph = keep2.copy(); Qo = np.zeros((len(match), 40))
        gap = {"train_f1": [], "test_f1": [], "train_ll": [], "test_ll": []}; Cs = {}
        for n_, test, Q, N, C in res:
            if n_ != name:
                continue
            te = match == test; Cs[test] = C
            labh = ts.frame_labels(np.array([ts.decode_hybrid(q, n) for q, n in zip(Q, N)]), tt.P0)
            keep2[te] = ts.decode(Q[te], N[te]); keeph[te] = labh[te][:, ::ts.FPS] == tt.P0[te, None]; Qo[te] = Q[te]
            gap["train_f1"].append(np.mean([f1(match == m, labh) for m in hs.MATCHES if m != test]))
            gap["test_f1"].append(f1(te, labh))
            gap["train_ll"].append(logloss(tt.KEEP[~te], Q[~te])); gap["test_ll"].append(logloss(tt.KEEP[te], Q[te]))
        r = {"C": Cs, "log_loss": logloss(tt.KEEP, Qo), **{k: float(np.mean(v)) for k, v in gap.items()}}
        for dec, keep in (("two_step", keep2), ("hybrid", keeph)):
            lab = ts.frame_labels(keep, tt.P0)
            r[dec] = {m: f1(match == m, lab) for m in hs.MATCHES}
            r[dec + "_switch_mae"] = float(np.mean(np.abs(nsw(y) - nsw(lab))))
        out[name] = r
    return out


def task2():
    D = fin.load()
    match = D["match"]; base = fin.t2_base(D); home = D["task2_target"]
    T = home.reshape(-1, 40, 25).mean(axis=2) - base[:, None]
    frames = lambda blocks: np.clip(np.array([np.interp(np.arange(1, 1001), np.r_[0, np.arange(40) * 25 + 13],
                                                        np.r_[s, b]) for b, s in zip(blocks, base)]), 0, 1)
    out = {}
    for name, tempo5 in (("v3", False), ("v4", True)):
        blocks = np.zeros_like(T); gap = {"train": [], "test": []}; alphas = {}
        for test in hs.MATCHES:
            tr, te = match != test, match == test
            loss = {}
            for a in hs.ALPHAS:
                ls = []
                for v in [m for m in hs.MATCHES if m != test]:
                    itr, iva = tr & (match != v), match == v
                    X, _ = fin.t2_design(D, itr, tempo5)
                    p = base[iva][:, None] + nm.predict_ridge(nm.fit_ridge(X[itr], T[itr], a), X[iva])
                    ls.append(np.abs(np.repeat(np.clip(p, 0, 1), 25, axis=1) - home[iva]).mean())
                loss[a] = float(np.mean(ls))
            a = min(loss, key=loss.get); alphas[test] = a
            X, _ = fin.t2_design(D, tr, tempo5)
            b_all = base[:, None] + nm.predict_ridge(nm.fit_ridge(X[tr], T[tr], a), X)
            blocks[te] = b_all[te]
            err_all = 100 * np.abs(frames(b_all) - home)
            gap["train"].append(np.mean([err_all[match == m].mean() for m in hs.MATCHES if m != test]))
            gap["test"].append(err_all[te].mean())
        err = 100 * np.abs(frames(blocks) - home)
        out[name] = {"pooled": [float(err[:, k * 250:(k + 1) * 250].mean()) for k in range(4)], "alpha": alphas,
                     "train_mae": float(np.mean(gap["train"])), "test_mae": float(np.mean(gap["test"])),
                     **{m: [float(err[match == m][:, k * 250:(k + 1) * 250].mean()) for k in range(4)]
                        for m in hs.MATCHES}}
    return out


if __name__ == "__main__":
    res = {"task1": task1(), "task2": task2()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "v4.json").write_text(json.dumps(res, indent=1))
    r1, r2 = res["task1"], res["task2"]
    print("Task 1 (mean single-match macro F1)")
    print(f"{'':4s} {'decoding':9s} " + " ".join(f"{m[-2:]:>6s}" for m in hs.MATCHES) + "    mean   diff vs v3 (better/worse)   switch MAE")
    for name in T1:
        for dec in ("two_step", "hybrid"):
            s = r1[name][dec]; d = np.array([s[m] - r1["v3"][dec][m] for m in hs.MATCHES])
            print(f"{name:4s} {dec:9s} " + " ".join(f"{s[m]:6.3f}" for m in hs.MATCHES) +
                  f"  {np.mean(list(s.values())):.4f}  {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(6):.4f} "
                  f"({int((d > 1e-12).sum())}/{int((d < -1e-12).sum())})    {r1[name][dec + '_switch_mae']:.3f}")
    for name in T1:
        r = r1[name]
        print(f"{name}: C {sorted(set(r['C'].values()))}; log-loss {r['log_loss']:.4f}; training vs left-out: log-loss "
              f"{r['train_ll']:.4f} / {r['test_ll']:.4f} ({100 * (r['test_ll'] / r['train_ll'] - 1):+.1f} %), "
              f"hybrid F1 {r['train_f1']:.4f} / {r['test_f1']:.4f} ({r['test_f1'] - r['train_f1']:+.4f})")
    print("\nTask 2 (MAE x 100)  0-10  10-20 20-30 30-40 | 0-40  | 0-40 better than v3 in, 0-10 better in | alpha")
    for name in ("v3", "v4"):
        o = r2[name]; p = o["pooled"]
        d = np.array([np.mean(o[m]) - np.mean(r2["v3"][m]) for m in hs.MATCHES])
        b10 = sum(o[m][0] < r2["v3"][m][0] - 1e-12 for m in hs.MATCHES)
        print(f"{name:18s} " + " ".join(f"{x:5.2f}" for x in p) + f" | {np.mean(p):5.3f} | {d.mean():+.3f} ± "
              f"{d.std(ddof=1) / np.sqrt(6):.3f}, {int((d < -1e-12).sum())}/6, {b10}/6 | {sorted(set(o['alpha'].values()))}")
        print(f"{'':18s} training vs left-out MAE {o['train_mae']:.3f} / {o['test_mae']:.3f} "
              f"({100 * (o['test_mae'] / o['train_mae'] - 1):+.1f} %)")
