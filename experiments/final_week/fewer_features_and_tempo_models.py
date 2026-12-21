"""Two more Day 3 Task 1 variants (19 Dec):
 D  PCA on 16 variables: the 24 minus proximity & pressing, support area, ball movement
 E  weights by tempo similarity: tempo^2 replaced by exp(-0.5 ((tau_i - T_c) / h)^2), one model per tempo centre T_c;
    at forecast time the keep probabilities of the two centres nearest the window's tempo are interpolated.
Usage: python fewer_features_and_tempo_models.py FTT KIT OUTDIR"""
import json, sys
from pathlib import Path
import numpy as np
FTT, KIT, OUTDIR = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path[:0] = [str(Path(__file__).parent), str(FTT / "pipeline"), str(FTT / "submission"), str(KIT / "scoring_program")]
import weighting_variants as dv  # noqa  (fit, predict, scores, data)
tt, ts, nm = dv.tt, dv.ts, dv.nm
OUTDIR.mkdir(parents=True, exist_ok=True)
ALL = np.ones(len(tt.MATCH), bool)
MATCHES = dv.MATCHES
names = [str(n) for n in tt.D["names"]]
T5RAW = dv.T5RAW
FULL_REST, FULL_RAW_REST = list(ts.REST), tt.RAW["rest"].copy()
DROP = ["proximity_ratio", "pressure_carrier", "support_area", "ball_speed", "ball_free", "near_touchline",
        "near_goalline", "out_soon"]

def set_rest(keep):
    idx = [FULL_REST.index(n) for n in keep]
    ts.REST[:] = keep                                   # fit_design writes names_rest from ts.REST
    tt.RAW["rest"] = FULL_RAW_REST[:, idx]

def tau_train(rows):
    t10 = np.nan_to_num(tt.TEMPO, nan=np.nanmedian(tt.TEMPO[rows]))
    t5 = np.where(np.isfinite(T5RAW) & (T5RAW > 0), T5RAW, np.nanmedian(T5RAW[rows]))
    return 0.5 * (t5 + t10)

def tau_now(rows, w):
    out = []
    for a, b in zip(T5RAW[rows], tt.TEMPO[rows]):
        t = [v for v in (a, b) if np.isfinite(v)]
        out.append(float(np.mean(t)) if t else float(w["tempo_median"]))
    return np.array(out)

def fit_kernel(rows, centre, h, c_reg=0.3, c_pca=1.0):
    """dv.fit with tempo**2 replaced by the similarity kernel (same code path otherwise)."""
    tau = tau_train(rows); k = np.exp(-0.5 * ((tau - centre) / h) ** 2)
    nsw = tt.NSW.astype(float)
    s = (k * (1 + c_reg * nsw))[rows]; s = s / s.mean()
    s_pca = (k * (1 + c_pca * nsw))[rows]
    w, _ = tt.fit_design(rows, tt.VARIANTS[dv.VARIANT])
    sn = s_pca / s_pca.sum()
    z = nm.prepare({kk: w[f"rest_{kk}"] for kk in ("median", "mean", "scale")}, tt.RAW["rest"][rows])
    mu = (sn[:, None] * z).sum(0); zc = z - mu
    _, sv, Vt = np.linalg.svd(np.sqrt(sn)[:, None] * zc, full_matrices=False)
    V = Vt[:dv.PCA_K].T; pr = zc @ V
    sd = np.sqrt((sn[:, None] * (pr - (sn[:, None] * pr).sum(0)) ** 2).sum(0)); sd[sd == 0] = 1
    w["pca_mean"], w["pca_V"], w["pca_sd"] = mu, V, sd
    Z = tt.design_rows(w, rows)
    fits = [dv.fit_weighted_logistic(Z, tt.KEEP[rows, b], dv.C, s) for b in range(40)]
    w["coef"] = np.array([f[1:] for f in fits]); w["intercept"] = np.array([f[0] for f in fits])
    return w, float((k[rows].sum() ** 2) / (k[rows] ** 2).sum())     # effective sample size

def interp_q(Qs, centres, tnow):
    """Qs: list over centres of (windows, 40); linear interpolation in the tempo, flat outside the grid."""
    Qs = np.stack(Qs)                                   # (centres, windows, 40)
    t = np.clip(tnow, centres[0], centres[-1])
    j = np.clip(np.searchsorted(centres, t) - 1, 0, len(centres) - 2)
    a = (t - centres[j]) / (centres[j + 1] - centres[j])
    i = np.arange(len(t))
    return (1 - a)[:, None] * Qs[j, i] + a[:, None] * Qs[j + 1, i]

def predict_q(w, rows, Q):
    out = []
    for q, a, b, p0 in zip(Q, T5RAW[rows], tt.TEMPO[rows], tt.P0[rows]):
        q = np.convolve(np.pad(q, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
        t = [v for v in (a, b) if np.isfinite(v)]
        n = ts.n_changes(float(np.mean(t)) if t else float("nan"), w)
        out.append(ts.frame_labels(ts.decode_hybrid(q, n)[None], [p0])[0])
    return np.array(out)

def bank_fit(rows, centres, h):
    base = dv.fit(rows)                                 # Day 3 model: names, tempo_k, tempo_median (count unchanged)
    models, ess = [], []
    for c in centres:
        m, e = fit_kernel(rows, c, h); models.append(m); ess.append(e)
    return base, models, ess

def bank_predict(base, models, centres, rows):
    Qs = [ts.probabilities(tt.design_rows(m, rows), m) for m in models]
    return predict_q(base, rows, interp_q(Qs, np.asarray(centres, float), tau_now(rows, base)))

if __name__ == "__main__":
    res = {}
    # D: PCA on 16 variables
    set_rest([n for n in FULL_REST if n not in DROP])
    res["D: PCA on 16 variables"] = {m: dv.scores(dv.Y[tt.MATCH == m], dv.predict(dv.fit(tt.MATCH != m), tt.MATCH == m)) for m in MATCHES}
    wD = dv.fit(ALL); print("D names_rest:", len(wD["names_rest"]), "pca_explained", round(wD["pca_explained"], 3))
    np.savez(OUTDIR / "task1_two_step_D_pca16.npz", **wD)
    set_rest(FULL_REST)
    res["Day 3"] = {m: dv.scores(dv.Y[tt.MATCH == m], dv.predict(dv.fit(tt.MATCH != m), tt.MATCH == m)) for m in MATCHES}
    # E: tempo similarity
    CENTRES = [3.0, 4.5, 6.0, 7.5, 9.0]
    for h in (1.0, 1.5, 2.5):
        per = {}
        for m in MATCHES:
            base, models, ess = bank_fit(tt.MATCH != m, CENTRES, h)
            per[m] = dv.scores(dv.Y[tt.MATCH == m], bank_predict(base, models, CENTRES, tt.MATCH == m))
        res[f"E: tempo similarity, h = {h}"] = per
    base, models, ess = bank_fit(ALL, CENTRES, 1.5)
    print("E (h 1.5) effective sample size per centre:", [round(e) for e in ess], "of", int(ALL.sum()))
    bank = dict(base); bank["bank_centres"] = np.array(CENTRES); bank["bank_h"] = np.array(1.5)
    for c, m in enumerate(models):
        for k, v in m.items():
            bank[f"b{c}__{k}"] = v
    np.savez(OUTDIR / "task1_two_step_E_tempo_sim.npz", **bank)
    P = bank_predict(base, models, CENTRES, ALL)
    np.save(OUTDIR / "E_harness_predictions.npy", P)
    b = res["Day 3"]
    print(f"\n{'variant':32s} mean F1  better/6  mean swMAE   per match F1 ({' '.join(MATCHES)})")
    for name, per in res.items():
        f1 = np.array([per[m][0] for m in MATCHES]); mae = np.array([per[m][1] for m in MATCHES]); bb = np.array([b[m][0] for m in MATCHES])
        print(f"{name:32s} {f1.mean():.4f}  {int((f1 > bb).sum())}/6      {mae.mean():.3f}     " + " ".join(f"{x:.4f}" for x in f1))
    json.dump({n: {m: list(v) for m, v in per.items()} for n, per in res.items()}, open(OUTDIR / "lomo2.json", "w"), indent=1)
