"""Speed clues in the Day 3 model: F = 6 separate columns; G = inside the PCA with the 24 (30 variables, 6 components);
H = their own weighted PCA (3 components) as separate columns. LOMO + final weights.
Usage: python player_speed_variants.py FTT KIT OUTDIR SPEED_NPZ"""
import json, sys
from pathlib import Path
import numpy as np
FTT, KIT, OUTDIR, SP = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
sys.path[:0] = [str(Path(__file__).parent), str(FTT / "pipeline"), str(FTT / "submission"), str(KIT / "scoring_program")]
import weighting_variants as dv  # noqa
tt, ts, nm = dv.tt, dv.ts, dv.nm
OUTDIR.mkdir(parents=True, exist_ok=True)
d = np.load(SP); SPX = d["X"]; SPN = [str(n) for n in d["names"]]
assert [str(i) for i in d["ids"]] == [str(i) for i in tt.D["ids"]]
ALL = np.ones(len(tt.MATCH), bool); MATCHES = dv.MATCHES
FULL_REST, FULL_RAW_REST = list(ts.REST), tt.RAW["rest"].copy()
K_SPEED = 3

def weights(rows):
    t10 = np.nan_to_num(tt.TEMPO, nan=np.nanmedian(tt.TEMPO[rows]))
    t5 = np.where(np.isfinite(dv.T5RAW) & (dv.T5RAW > 0), dv.T5RAW, np.nanmedian(dv.T5RAW[rows]))
    tempo = 0.5 * (t5 + t10); nsw = tt.NSW.astype(float)
    s = (tempo ** 2 * (1 + 0.3 * nsw))[rows]; s = s / s.mean()
    return s, (tempo ** 2 * (1 + 1.0 * nsw))[rows]

def speed_block(w, rows):
    zs = ts._prep(SPX[rows], w, "speed")
    if int(w.get("speed_pca", 0)):
        zs = (zs - w["speed_pca_mean"]) @ w["speed_pca_V"] / w["speed_pca_sd"]
    return zs

def wpca(z, sn, k):
    mu = (sn[:, None] * z).sum(0); zc = z - mu
    _, sv, Vt = np.linalg.svd(np.sqrt(sn)[:, None] * zc, full_matrices=False)
    V = Vt[:k].T; pr = zc @ V
    sd = np.sqrt((sn[:, None] * (pr - (sn[:, None] * pr).sum(0)) ** 2).sum(0)); sd[sd == 0] = 1
    return mu, V, sd, float((sv[:k] ** 2).sum() / (sv ** 2).sum())

def fit(rows, mode):
    """mode: 'day3', 'F' (columns), 'G' (in the main PCA), 'H' (own PCA)."""
    if mode == "G":
        ts.REST[:] = FULL_REST + SPN; tt.RAW["rest"] = np.hstack([FULL_RAW_REST, SPX])
    else:
        ts.REST[:] = FULL_REST; tt.RAW["rest"] = FULL_RAW_REST
    s, s_pca = weights(rows)
    w, _ = tt.fit_design(rows, tt.VARIANTS[dv.VARIANT])
    sn = s_pca / s_pca.sum()
    z = nm.prepare({k: w[f"rest_{k}"] for k in ("median", "mean", "scale")}, tt.RAW["rest"][rows])
    w["pca_mean"], w["pca_V"], w["pca_sd"], w["pca_explained"] = wpca(z, sn, dv.PCA_K)
    Z = tt.design_rows(w, rows)
    if mode in ("F", "H"):
        p = nm.fit_prepare(SPX[rows])
        w["use_speed"], w["names_speed"] = 1, np.array(SPN)
        w["speed_median"], w["speed_mean"], w["speed_scale"] = p["median"], p["mean"], p["scale"]
        if mode == "H":
            w["speed_pca"] = 1
            w["speed_pca_mean"], w["speed_pca_V"], w["speed_pca_sd"], w["speed_pca_explained"] = wpca(nm.prepare(p, SPX[rows]), sn, K_SPEED)
        Z = np.hstack([Z, speed_block(w, rows)])
    fits = [dv.fit_weighted_logistic(Z, tt.KEEP[rows, b], dv.C, s) for b in range(40)]
    w["coef"] = np.array([f[1:] for f in fits]); w["intercept"] = np.array([f[0] for f in fits]); w["C"] = dv.C
    tb = np.nanmean([dv.T5RAW, tt.TEMPO], axis=0); ok = rows & np.isfinite(tb) & (tb > 0)
    w["tempo_k"] = round(float(tt.NSW[ok].sum() / tb[ok].sum()), 4)
    w["tempo_median"] = float(np.nanmedian(tb[rows])); w["tempo_window_minutes"] = 7.5
    w["variant"] = dv.VARIANT + {"day3": "", "F": "_speedcols", "G": "_speedpca30", "H": "_speedownpca"}[mode]
    w["trained_on"] = np.array(sorted(set(tt.MATCH[rows])))
    return w

def predict(w, rows, mode):
    if mode == "G":
        ts.REST[:] = FULL_REST + SPN; tt.RAW["rest"] = np.hstack([FULL_RAW_REST, SPX])
    else:
        ts.REST[:] = FULL_REST; tt.RAW["rest"] = FULL_RAW_REST
    Z = tt.design_rows(w, rows)
    if int(w.get("use_speed", 0)):
        Z = np.hstack([Z, speed_block(w, rows)])
    Q = ts.probabilities(Z, w)
    out = []
    for q, a, b, p0 in zip(Q, dv.T5RAW[rows], tt.TEMPO[rows], tt.P0[rows]):
        q = np.convolve(np.pad(q, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
        t = [v for v in (a, b) if np.isfinite(v)]
        n = ts.n_changes(float(np.mean(t)) if t else float("nan"), w)
        out.append(ts.frame_labels(ts.decode_hybrid(q, n)[None], [p0])[0])
    return np.array(out)

if __name__ == "__main__":
    w0 = fit(ALL, "day3"); sub = np.load(FTT / "submission" / "task1_two_step.npz")
    print("check: Day 3 rebuilt, max |coef diff|", float(np.abs(w0["coef"] - sub["coef"]).max()))
    res = {}
    LABEL = {"day3": "Day 3", "F": "F: speed, 6 separate columns", "G": "G: speed inside the PCA (30)", "H": "H: speed, own PCA (3 comps)"}
    for mode in ("day3", "F", "G", "H"):
        res[LABEL[mode]] = {m: dv.scores(dv.Y[tt.MATCH == m], predict(fit(tt.MATCH != m, mode), tt.MATCH == m, mode)) for m in MATCHES}
    b = res["Day 3"]
    print(f"\n{'variant':30s} mean F1  better/6  mean swMAE   per match F1 ({' '.join(MATCHES)})")
    for name, per in res.items():
        f1 = np.array([per[m][0] for m in MATCHES]); mae = np.array([per[m][1] for m in MATCHES]); bb = np.array([b[m][0] for m in MATCHES])
        print(f"{name:30s} {f1.mean():.4f}  {int((f1 > bb).sum())}/6      {mae.mean():.3f}     " + " ".join(f"{x:.4f}" for x in f1))
    json.dump({n: {m: list(v) for m, v in per.items()} for n, per in res.items()}, open(OUTDIR / "lomo3.json", "w"), indent=1)
    for mode in ("F", "G", "H"):
        w = fit(ALL, mode); np.savez(OUTDIR / f"task1_two_step_{mode}.npz", **w)
        np.save(OUTDIR / f"{mode}_harness_predictions.npy", predict(w, ALL, mode))
        if mode == "G": print("G pca_explained", round(w["pca_explained"], 3))
        if mode == "H": print("H speed_pca_explained", round(w["speed_pca_explained"], 3))
    # coefficients of the speed columns in F (all 6 matches), at 5, 20, 40 s: sign and size
    wF = np.load(OUTDIR / "task1_two_step_F.npz"); cF = wF["coef"][:, -6:]
    print("F coefficients of the speed columns (rows 5 s, 20 s, 40 s):", SPN)
    for b_ in (4, 19, 39): print(f"  {b_+1:2d} s", np.round(cF[b_], 3))
