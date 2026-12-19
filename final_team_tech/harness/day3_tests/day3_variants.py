"""Day 3 Task 1 variants: training as harness/train_v5_task1.py (Flavio's train_t1.py) with the weight settings as
arguments; leave-one-match-out on our 6 matches; final weights on all 6 for the zips.
Usage: python day3_variants.py FTT KIT OUTDIR"""
import json, sys
from pathlib import Path
import numpy as np
FTT, KIT, OUTDIR = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path[:0] = [str(FTT / "harness"), str(FTT / "submission"), str(KIT / "scoring_program")]
import train_two_step as tt  # noqa
import npmodels as nm  # noqa
import two_step as ts  # noqa
from scoring import macro_f1  # noqa
C, VARIANT, PCA_K, FPS = 0.001, "pca_role_noload_plus", 6, 25
names = [str(n) for n in tt.D["names"]]
T5RAW = tt.D["features"][:, names.index("tempo_5min")].astype(float)
Y = tt.D["task1_target"]
MATCHES = sorted(set(tt.MATCH))

def fit_weighted_logistic(Z, y, C, s, iters=50, tol=1e-10):
    n, k = Z.shape; A = np.column_stack([np.ones(n), Z]); w = np.zeros(k + 1); pen = np.r_[0.0, np.ones(k)]
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(A @ w)))
        g = C * A.T @ (s * (p - y)) + pen * w
        H = C * (A * (s * p * (1 - p))[:, None]).T @ A + np.diag(pen)
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < tol: break
    return w

def fit(rows, c_reg=0.3, c_pca=1.0, p_reg=2.0, p_pca=2.0):
    t10 = np.nan_to_num(tt.TEMPO, nan=np.nanmedian(tt.TEMPO[rows]))
    t5 = np.where(np.isfinite(T5RAW) & (T5RAW > 0), T5RAW, np.nanmedian(T5RAW[rows]))
    tempo = 0.5 * (t5 + t10)
    nsw = tt.NSW.astype(float)
    s = (tempo ** p_reg * (1 + c_reg * nsw))[rows]; s = s / s.mean()
    s_pca = (tempo ** p_pca * (1 + c_pca * nsw))[rows]
    w, _ = tt.fit_design(rows, tt.VARIANTS[VARIANT])
    sn = s_pca / s_pca.sum()
    z = nm.prepare({k: w[f"rest_{k}"] for k in ("median", "mean", "scale")}, tt.RAW["rest"][rows])
    mu = (sn[:, None] * z).sum(0); zc = z - mu
    _, sv, Vt = np.linalg.svd(np.sqrt(sn)[:, None] * zc, full_matrices=False)
    V = Vt[:PCA_K].T; pr = zc @ V
    sd = np.sqrt((sn[:, None] * (pr - (sn[:, None] * pr).sum(0)) ** 2).sum(0)); sd[sd == 0] = 1
    w["pca_mean"], w["pca_V"], w["pca_sd"] = mu, V, sd
    w["pca_explained"] = float((sv[:PCA_K] ** 2).sum() / (sv ** 2).sum())
    Z = tt.design_rows(w, rows)
    fits = [fit_weighted_logistic(Z, tt.KEEP[rows, b], C, s) for b in range(40)]
    w["coef"] = np.array([f[1:] for f in fits]); w["intercept"] = np.array([f[0] for f in fits]); w["C"] = C
    tb = np.nanmean([T5RAW, tt.TEMPO], axis=0); ok = rows & np.isfinite(tb) & (tb > 0)
    w["tempo_k"] = round(float(tt.NSW[ok].sum() / tb[ok].sum()), 4)
    w["tempo_median"] = float(np.nanmedian(tb[rows])); w["tempo_window_minutes"] = 7.5
    w["variant"] = VARIANT; w["trained_on"] = np.array(sorted(set(tt.MATCH[rows])))
    return w

def predict(w, rows):
    Q = ts.probabilities(tt.design_rows(w, rows), w)
    out = []
    for q, a, b, p0 in zip(Q, T5RAW[rows], tt.TEMPO[rows], tt.P0[rows]):
        q = np.convolve(np.pad(q, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
        t = [v for v in (a, b) if np.isfinite(v)]
        n = ts.n_changes(float(np.mean(t)) if t else float("nan"), w)
        out.append(ts.frame_labels(ts.decode_hybrid(q, n)[None], [p0])[0])
    return np.array(out)

def scores(y, p):
    nsw = lambda a: np.sum(np.diff(a, axis=1) != 0, axis=1)
    return macro_f1(y, p), float(np.abs(nsw(y) - nsw(p)).mean())

if __name__ == "__main__":
    OUTDIR.mkdir(parents=True, exist_ok=True)
    ALL = np.ones(len(tt.MATCH), bool)
    # 1. check: defaults on all 6 = submission weights; in-sample predictions = kit predictions of the Day 3 package
    w0 = fit(ALL); sub = np.load(FTT / "submission" / "task1_two_step.npz")
    print("check weights: max |coef diff|", float(np.abs(w0["coef"] - sub["coef"]).max()), "tempo_k", w0["tempo_k"], float(sub["tempo_k"]))
    P = predict(w0, ALL)
    kitdir = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    if kitdir:
        ids = [str(i) for i in tt.D["ids"]]; pos = {i: k for k, i in enumerate(ids)}; bad = tot = 0
        for m in MATCHES:
            for h in ("firstHalf", "secondHalf"):
                d = np.load(kitdir / m / f"task1_{h}.npz")
                for i, pr in zip(d["sample_ids"], d["prediction"]):
                    tot += 1; bad += int(not np.array_equal(P[pos[str(i)]], pr))
        print(f"check harness vs kit (Day 3 package): {bad} of {tot} windows differ")
    # 2. leave one match out
    CONFIGS = {"Day 3 (0.3 / PCA 1.0, tempo^2)": {}, "A: tempo^3 in the PCA": {"p_pca": 3.0},
               "B: PCA weight 1.5": {"c_pca": 1.5}, "C: regressions 0.25": {"c_reg": 0.25},
               "info: PCA weight 2.0": {"c_pca": 2.0}, "info: regressions 0.35": {"c_reg": 0.35},
               "info: Day 2 T55 (0.5 / 0.5)": {"c_reg": 0.5, "c_pca": 0.5},
               "info: no weights (C 0.001)": {"c_reg": 0.0, "c_pca": 0.0, "p_reg": 0.0, "p_pca": 0.0}}
    res = {}
    for name, kw in CONFIGS.items():
        per = {}
        for m in MATCHES:
            test = tt.MATCH == m
            per[m] = scores(Y[test], predict(fit(~test, **kw), test))
        res[name] = per
    base = res["Day 3 (0.3 / PCA 1.0, tempo^2)"]
    print(f"\n{'variant':34s} mean F1  better/6  mean swMAE   per match F1")
    for name, per in res.items():
        f1 = np.array([per[m][0] for m in MATCHES]); mae = np.array([per[m][1] for m in MATCHES])
        b = np.array([base[m][0] for m in MATCHES])
        print(f"{name:34s} {f1.mean():.4f}  {int((f1 > b).sum())}/6      {mae.mean():.3f}     " + " ".join(f"{x:.4f}" for x in f1))
    json.dump({n: {m: list(v) for m, v in per.items()} for n, per in res.items()}, open(OUTDIR / "lomo.json", "w"), indent=1)
    # 3. final weights on all 6 for the three variants
    for tag, kw in (("A_tempo3_pca", {"p_pca": 3.0}), ("B_pca15", {"c_pca": 1.5}), ("C_reg025", {"c_reg": 0.25})):
        np.savez(OUTDIR / f"task1_two_step_{tag}.npz", **fit(ALL, **kw))
    print("saved final weights in", OUTDIR)
