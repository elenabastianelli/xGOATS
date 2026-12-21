"""Three block-PCA versions (19 Dec): every variable inside the PCA, one PCA per group, k per group by the eigenvalue > 1
rule (weighted as Day 3). V1 = possession history (+ pass shares) | ball + ball in flight | players around the ball
(+ behind/ahead + carrier role); V2 = V1 + players' speeds as their own group; V3 = V1 + pass direction in the ball group.
Usage: python group_pca_all_features.py FTT KIT OUTDIR SPEED_NPZ PASSDIR_NPZ"""
import sys
from pathlib import Path
import numpy as np
FTT, KIT, OUTDIR, SP, PD = (Path(a) for a in sys.argv[1:6])
sys.path[:0] = [str(Path(__file__).parent), str(FTT / "pipeline"), str(FTT / "submission"), str(KIT / "scoring_program")]
import weighting_variants as dv  # noqa
tt, ts, nm = dv.tt, dv.ts, dv.nm
sp, pdn = np.load(SP), np.load(PD)
for z in (sp, pdn):
    assert [str(i) for i in z["ids"]] == [str(i) for i in tt.D["ids"]]
SPN, PDN = [str(n) for n in sp["names"]], [str(n) for n in pdn["names"]]
REST0 = list(ts.REST)
SRC = {n: tt.RAW["rest"][:, i] for i, n in enumerate(REST0)}
SRC.update({n: tt.RAW["plus"][:, i] for i, n in enumerate(ts.PLUS)})
SRC.update({n: tt.RAW["role"][:, i] for i, n in enumerate(ts.ROLE)})
SRC.update({n: sp["X"][:, i] for i, n in enumerate(SPN)}); SRC.update({n: pdn["X"][:, i] for i, n in enumerate(PDN)})
HISTORY = ts.STATE + ["long_pass_share_P", "short_pass_share_P"]
BALL = ["ball_x", "ball_y_abs", "ball_speed", "ball_free", "near_touchline", "near_goalline", "out_soon", "ball_progress_3s",
         "ball_in_flight", "reach_margin_path", "flight_margin", "flight_lane_opp", "flight_receiver_dist"]
AROUND = ["control_P", "proximity_ratio", "pressure_carrier", "support_area", "pressure_change_3s", "control_change_3s",
        "d_behind_ball", "p_ahead_ball", "carrier_depth", "carrier_is_gk", "carrier_width"]
VERSIONS = {
    "V1": {"possession history": HISTORY, "ball": BALL, "players around the ball": AROUND},
    "V2": {"possession history": HISTORY, "ball": BALL, "players around the ball": AROUND, "player speeds": SPN},
    "V3": {"possession history": HISTORY, "ball": BALL + PDN, "players around the ball": AROUND},
}
V_ALLIN = {"pca": True, "load": False, "role": False}
ALL = np.ones(len(tt.MATCH), bool)

def set_groups(groups):
    names = sum(groups.values(), [])
    ts.REST[:] = names; tt.RAW["rest"] = np.column_stack([SRC[n] for n in names])

def fit(rows, groups):
    set_groups(groups)
    t10 = np.nan_to_num(tt.TEMPO, nan=np.nanmedian(tt.TEMPO[rows]))
    t5 = np.where(np.isfinite(dv.T5RAW) & (dv.T5RAW > 0), dv.T5RAW, np.nanmedian(dv.T5RAW[rows]))
    tempo = 0.5 * (t5 + t10); nsw = tt.NSW.astype(float)
    s = (tempo ** 2 * (1 + 0.3 * nsw))[rows]; s = s / s.mean(); s_pca = (tempo ** 2 * (1 + 1.0 * nsw))[rows]
    w, _ = tt.fit_design(rows, V_ALLIN); sn = s_pca / s_pca.sum()
    z = nm.prepare({k: w[f"rest_{k}"] for k in ("median", "mean", "scale")}, tt.RAW["rest"][rows])
    mus, Vs, sds, ks, col = [], [], [], [], 0
    for ns in groups.values():
        zg = z[:, col:col + len(ns)]; col += len(ns)
        mu = (sn[:, None] * zg).sum(0); zc = zg - mu
        _, sv, Vt = np.linalg.svd(np.sqrt(sn)[:, None] * zc, full_matrices=False)
        k = max(1, int((sv ** 2 > 1).sum()))
        V = Vt[:k].T; pr = zc @ V
        sd = np.sqrt((sn[:, None] * (pr - (sn[:, None] * pr).sum(0)) ** 2).sum(0)); sd[sd == 0] = 1
        mus.append(mu); Vs.append(V); sds.append(sd); ks.append(k)
    Vb = np.zeros((col, sum(ks))); r = c = 0
    for V in Vs:
        Vb[r:r + V.shape[0], c:c + V.shape[1]] = V; r += V.shape[0]; c += V.shape[1]
    w["pca_mean"], w["pca_V"], w["pca_sd"] = np.concatenate(mus), Vb, np.concatenate(sds)
    w["pca_explained"] = float("nan"); w["block_k"] = np.array(ks); w["block_names"] = np.array(list(groups))
    w["block_sizes"] = np.array([len(ns) for ns in groups.values()])
    Z = tt.design_rows(w, rows)
    fits = [dv.fit_weighted_logistic(Z, tt.KEEP[rows, b], dv.C, s) for b in range(40)]
    w["coef"] = np.array([f[1:] for f in fits]); w["intercept"] = np.array([f[0] for f in fits]); w["C"] = dv.C
    tb = np.nanmean([dv.T5RAW, tt.TEMPO], axis=0); ok = rows & np.isfinite(tb) & (tb > 0)
    w["tempo_k"] = round(float(tt.NSW[ok].sum() / tb[ok].sum()), 4)
    w["tempo_median"] = float(np.nanmedian(tb[rows])); w["tempo_window_minutes"] = 7.5
    w["variant"] = "blockpca_all"; w["trained_on"] = np.array(sorted(set(tt.MATCH[rows])))
    return w

def predict(w, rows, groups):
    set_groups(groups); return dv.predict(w, rows)

if __name__ == "__main__":
    OUTDIR.mkdir(parents=True, exist_ok=True)
    ts.REST[:] = REST0; tt.RAW["rest"] = np.column_stack([SRC[n] for n in REST0])
    res = {"18 Dec model": {m: dv.scores(dv.Y[tt.MATCH == m], dv.predict(dv.fit(tt.MATCH != m), tt.MATCH == m)) for m in dv.MATCHES}}
    for tag, groups in VERSIONS.items():
        res[tag] = {m: dv.scores(dv.Y[tt.MATCH == m], predict(fit(tt.MATCH != m, groups), tt.MATCH == m, groups)) for m in dv.MATCHES}
        w = fit(ALL, groups); np.savez(OUTDIR / f"task1_two_step_{tag}.npz", **w)
        np.save(OUTDIR / f"{tag}_harness_predictions.npy", predict(w, ALL, groups))
        print(f"{tag}: variables per group {dict(zip(groups, w['block_sizes'].tolist()))} -> components {w['block_k'].tolist()} (total {int(w['block_k'].sum())})")
    b = res["18 Dec model"]
    print(f"\n{'version':8s} mean F1  better/6  swMAE   per match ({' '.join(dv.MATCHES)})")
    for name, per in res.items():
        f1 = np.array([per[m][0] for m in dv.MATCHES]); mae = np.array([per[m][1] for m in dv.MATCHES]); bb = np.array([b[m][0] for m in dv.MATCHES])
        print(f"{name:8s} {f1.mean():.4f}   {int((f1 > bb).sum())}/6    {mae.mean():.3f}   " + " ".join(f"{x:.4f}" for x in f1))
