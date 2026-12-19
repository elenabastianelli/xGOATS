"""Variables of the PCA (24) + the 6 speed clues: correlations by group; block PCA (one PCA per group, k by the
eigenvalue > 1 rule) in leave-one-match-out. Usage: python groups_pca.py FTT KIT OUTDIR SPEED_NPZ CSV"""
import sys
from pathlib import Path
import numpy as np
FTT, KIT, OUTDIR, SP, CSV = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
sys.path[:0] = [str(Path(__file__).parent), str(FTT / "harness"), str(FTT / "submission"), str(KIT / "scoring_program")]
import day3_variants as dv  # noqa
tt, ts, nm = dv.tt, dv.ts, dv.nm
d = np.load(SP); SPX = d["X"]; SPN = [str(n) for n in d["names"]]
REST = list(ts.REST); RAW = tt.RAW["rest"].copy()
GROUPS = {
    "storia del possesso": ["time_since_switch", "switches_40s", "switches_120s", "poss_share_60s", "poss_share_300s"],
    "palla (posizione e movimento)": ["ball_x", "ball_y_abs", "ball_speed", "ball_free", "near_touchline", "near_goalline", "out_soon", "ball_progress_3s"],
    "giocatori intorno alla palla": ["control_P", "proximity_ratio", "pressure_carrier", "support_area", "pressure_change_3s", "control_change_3s"],
    "palla in volo (passaggio)": ["ball_in_flight", "reach_margin_path", "flight_margin", "flight_lane_opp", "flight_receiver_dist"],
    "velocita (versione H)": SPN,
}
assert sorted(sum(list(GROUPS.values())[:4], [])) == sorted(REST)
ALLN = REST + SPN; X = np.hstack([RAW, SPX])
Xf = np.where(np.isnan(X), np.nanmedian(X, 0), X); Cm = np.corrcoef(Xf.T)
np.savetxt(CSV, Cm, delimiter=";", fmt="%.3f", header=";".join(ALLN), comments="")
idx = {n: i for i, n in enumerate(ALLN)}; gof = {n: g for g, ns in GROUPS.items() for n in ns}
for g, ns in GROUPS.items():
    pairs = [(a, b, Cm[idx[a], idx[b]]) for i, a in enumerate(ns) for b in ns[i + 1:]]
    pairs.sort(key=lambda p: -abs(p[2]))
    print(f"\n[{g}] {len(ns)} variabili; coppie con |r| >= 0.4:", ", ".join(f"{a}~{b} {r:+.2f}" for a, b, r in pairs if abs(r) >= 0.4) or "nessuna")
cross = [(a, b, Cm[idx[a], idx[b]]) for i, a in enumerate(ALLN) for b in ALLN[i + 1:] if gof[a] != gof[b]]
cross.sort(key=lambda p: -abs(p[2]))
print("\nTra gruppi diversi, |r| >= 0.4:", ", ".join(f"{a}~{b} {r:+.2f}" for a, b, r in cross if abs(r) >= 0.4) or "nessuna")

ALL = np.ones(len(tt.MATCH), bool)
def fit_block(rows, groups):
    names = sum(groups.values(), [])
    ts.REST[:] = names; tt.RAW["rest"] = np.column_stack([X[:, idx[n]] for n in names])
    t10 = np.nan_to_num(tt.TEMPO, nan=np.nanmedian(tt.TEMPO[rows]))
    t5 = np.where(np.isfinite(dv.T5RAW) & (dv.T5RAW > 0), dv.T5RAW, np.nanmedian(dv.T5RAW[rows]))
    tempo = 0.5 * (t5 + t10); nsw = tt.NSW.astype(float)
    s = (tempo ** 2 * (1 + 0.3 * nsw))[rows]; s = s / s.mean(); s_pca = (tempo ** 2 * (1 + 1.0 * nsw))[rows]
    w, _ = tt.fit_design(rows, tt.VARIANTS[dv.VARIANT]); sn = s_pca / s_pca.sum()
    z = nm.prepare({k: w[f"rest_{k}"] for k in ("median", "mean", "scale")}, tt.RAW["rest"][rows])
    mus, Vs, sds, ks, col = [], [], [], [], 0
    for g, ns in groups.items():
        zg = z[:, col:col + len(ns)]; col += len(ns)
        mu = (sn[:, None] * zg).sum(0); zc = zg - mu
        _, sv, Vt = np.linalg.svd(np.sqrt(sn)[:, None] * zc, full_matrices=False)
        k = max(1, int((sv ** 2 > 1).sum()))                        # eigenvalue > 1 rule (weighted)
        V = Vt[:k].T; pr = zc @ V
        sd = np.sqrt((sn[:, None] * (pr - (sn[:, None] * pr).sum(0)) ** 2).sum(0)); sd[sd == 0] = 1
        mus.append(mu); Vs.append(V); sds.append(sd); ks.append(k)
    Vb = np.zeros((len(names), sum(ks))); r = c = 0
    for V in Vs:
        Vb[r:r + V.shape[0], c:c + V.shape[1]] = V; r += V.shape[0]; c += V.shape[1]
    w["pca_mean"], w["pca_V"], w["pca_sd"] = np.concatenate(mus), Vb, np.concatenate(sds)
    w["pca_explained"] = float("nan"); w["block_k"] = np.array(ks); w["block_names"] = np.array(list(groups))
    Z = tt.design_rows(w, rows)
    fits = [dv.fit_weighted_logistic(Z, tt.KEEP[rows, b], dv.C, s) for b in range(40)]
    w["coef"] = np.array([f[1:] for f in fits]); w["intercept"] = np.array([f[0] for f in fits]); w["C"] = dv.C
    tb = np.nanmean([dv.T5RAW, tt.TEMPO], axis=0); ok = rows & np.isfinite(tb) & (tb > 0)
    w["tempo_k"] = round(float(tt.NSW[ok].sum() / tb[ok].sum()), 4)
    w["tempo_median"] = float(np.nanmedian(tb[rows])); w["tempo_window_minutes"] = 7.5
    w["variant"] = dv.VARIANT + "_blockpca"; w["trained_on"] = np.array(sorted(set(tt.MATCH[rows])))
    return w

def predict_block(w, rows, groups):
    names = sum(groups.values(), [])
    ts.REST[:] = names; tt.RAW["rest"] = np.column_stack([X[:, idx[n]] for n in names])
    return dv.predict(w, rows)

G24 = {g: ns for g, ns in GROUPS.items() if not g.startswith("velocita")}
res = {}
ts.REST[:] = REST; tt.RAW["rest"] = RAW
res["Day 3 (una PCA, 6 componenti)"] = {m: dv.scores(dv.Y[tt.MATCH == m], dv.predict(dv.fit(tt.MATCH != m), tt.MATCH == m)) for m in dv.MATCHES}
for label, groups in (("PCA per gruppo, 24 variabili", G24), ("PCA per gruppo, 24 + velocita", GROUPS)):
    per = {}
    for m in dv.MATCHES:
        per[m] = dv.scores(dv.Y[tt.MATCH == m], predict_block(fit_block(tt.MATCH != m, groups), tt.MATCH == m, groups))
    res[label] = per
    wa = fit_block(ALL, groups)
    print(f"\n{label}: componenti per gruppo {dict(zip(groups, wa['block_k'].tolist()))}")
    if label.endswith("24 variabili"):
        np.savez(OUTDIR / "task1_two_step_I_blockpca24.npz", **wa); np.save(OUTDIR / "I_harness_predictions.npy", predict_block(wa, ALL, groups))
b = res["Day 3 (una PCA, 6 componenti)"]
print(f"\n{'versione':34s} F1 medio  meglio/6  swMAE   per partita")
for name, per in res.items():
    f1 = np.array([per[m][0] for m in dv.MATCHES]); mae = np.array([per[m][1] for m in dv.MATCHES]); bb = np.array([b[m][0] for m in dv.MATCHES])
    print(f"{name:34s} {f1.mean():.4f}   {int((f1 > bb).sum())}/6    {mae.mean():.3f}   " + " ".join(f"{x:.4f}" for x in f1))
