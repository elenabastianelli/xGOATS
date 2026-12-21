"""Task 1 final model (submission/): leave-one-match-out evaluation on the six matches, plus the variants reported in
docs/03-task1-possession.md. Training = pipeline/train_final_task1.py (weights tempo^2 x (1 + 0.3/1.0 x changes));
prediction = forecast_model.py (3-s smoothing, Poisson count, hybrid decoding with threshold by second).
Usage, from the repository root, after the pipeline (docs/reproducibility.md):
    python evaluation/evaluate_final_task1.py [OUT]      (default OUT: outputs/evaluation)
Trained on all six matches, the script reproduces submission/task1_two_step.npz (it prints the difference)."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]                  # the repository root
sys.path.insert(0, str(ROOT))
from paths import KIT_DIR  # noqa: E402  (the course's starting kit, see paths.py)
FTT, KIT = ROOT, KIT_DIR
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "evaluation"
sys.path[:0] = [str(FTT / "pipeline"), str(FTT / "submission"), str(KIT / "scoring_program")]
import train_two_step as tt  # noqa
import numpy_models as nm  # noqa
import two_step as ts  # noqa
from scoring import macro_f1  # noqa
C0, PCA_K = 0.001, 6
names = [str(n) for n in tt.D["names"]]
T5RAW = tt.D["features"][:, names.index("tempo_5min")].astype(float)
Y = tt.D["task1_target"]; P0 = tt.P0; MATCH = tt.MATCH
MATCHES = sorted(set(MATCH))
THR_FINAL = np.where(np.arange(40) < 10, 0.58, np.where(np.arange(40) < 25, 0.56, 0.55))


def fit_weighted_logistic(Z, y, C, s, iters=50, tol=1e-10):
    n, k = Z.shape; A = np.column_stack([np.ones(n), Z]); w = np.zeros(k + 1); pen = np.r_[0.0, np.ones(k)]
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(A @ w)))
        g = C * A.T @ (s * (p - y)) + pen * w
        H = C * (A * (s * p * (1 - p))[:, None]).T @ A + np.diag(pen)
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < tol: break
    return w


def tempo_mix(rows):
    t10 = np.nan_to_num(tt.TEMPO, nan=np.nanmedian(tt.TEMPO[rows]))
    t5 = np.where(np.isfinite(T5RAW) & (T5RAW > 0), T5RAW, np.nanmedian(T5RAW[rows]))
    return 0.5 * (t5 + t10)


def fit(rows, variant="pca_role_noload_plus", c_reg=0.3, c_pca=1.0, p_reg=2.0, p_pca=2.0, C=C0):
    tempo = tempo_mix(rows); nsw = tt.NSW.astype(float)
    s = (tempo ** p_reg * (1 + c_reg * nsw))[rows]; s = s / s.mean()
    s_pca = (tempo ** p_pca * (1 + c_pca * nsw))[rows]
    w, _ = tt.fit_design(rows, tt.VARIANTS[variant])
    if int(w["use_pca"]):
        sn = s_pca / s_pca.sum()
        z = nm.prepare({k: w[f"rest_{k}"] for k in ("median", "mean", "scale")}, tt.RAW["rest"][rows])
        mu = (sn[:, None] * z).sum(0); zc = z - mu
        _, sv, Vt = np.linalg.svd(np.sqrt(sn)[:, None] * zc, full_matrices=False)
        V = Vt[:PCA_K].T; pr = zc @ V
        sd = np.sqrt((sn[:, None] * (pr - (sn[:, None] * pr).sum(0)) ** 2).sum(0)); sd[sd == 0] = 1
        w["pca_mean"], w["pca_V"], w["pca_sd"] = mu, V, sd
        w["pca_explained"] = float((sv[:PCA_K] ** 2).sum() / (sv ** 2).sum())
        w["pca_sv2"] = sv ** 2
    Z = tt.design_rows(w, rows)
    fits = [fit_weighted_logistic(Z, tt.KEEP[rows, b], C, s) for b in range(40)]
    w["coef"] = np.array([f[1:] for f in fits]); w["intercept"] = np.array([f[0] for f in fits]); w["C"] = C
    tb = np.nanmean([T5RAW, tt.TEMPO], axis=0); ok = rows & np.isfinite(tb) & (tb > 0)
    w["tempo_k"] = round(float(tt.NSW[ok].sum() / tb[ok].sum()), 4)
    w["tempo_median"] = float(np.nanmedian(tb[rows]))
    return w


def decode(q, n, thr):
    """two_step.decode_hybrid with the threshold as an argument (thr = array of 40, or None = plain DP)."""
    keep = ts.decode(q[None], [n])[0]
    if thr is None:
        return keep
    below = np.flatnonzero(q < thr)
    if n == 0 or len(below) == 0:
        return keep
    first = int(below[0]); out = np.ones(len(q), bool); out[first:] = False
    rest = min(n - 1, len(q) - 1 - first)
    if rest > 0:
        tail = 1 - q[first:]; tail[0] = 1e6
        out[first:] = ~ts.decode(tail[None], [rest])[0]
    return out


def predict(w, rows, thr=THR_FINAL, smooth=True, count="poisson"):
    Q = ts.probabilities(tt.design_rows(w, rows), w)
    labs, Qs, Ns = [], [], []
    for q, a, b, p0 in zip(Q, T5RAW[rows], tt.TEMPO[rows], P0[rows]):
        if smooth:
            q = np.convolve(np.pad(q, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
        t = [v for v in (a, b) if np.isfinite(v)]
        n = ts.n_changes(float(np.mean(t)) if t else float("nan"), w)
        labs.append(ts.frame_labels(decode(q, n, thr)[None], [p0])[0]); Qs.append(q); Ns.append(n)
    return np.array(labs), np.array(Qs), np.array(Ns)


def nsw(a):
    return np.sum(np.diff(a, axis=1) != 0, axis=1)


def lomo(**kw):
    thr = kw.pop("thr", THR_FINAL); smooth = kw.pop("smooth", True)
    LAB = np.zeros_like(Y); Q = np.zeros((len(Y), 40)); N = np.zeros(len(Y), int); ks = {}
    for m in MATCHES:
        te = MATCH == m
        w = fit(~te, **kw)
        LAB[te], Q[te], N[te] = predict(w, te, thr=thr, smooth=smooth); ks[m] = w["tempo_k"]
    by = {m: {"f1": float(macro_f1(Y[MATCH == m], LAB[MATCH == m])),
              "mae": float(np.mean(np.abs(nsw(Y[MATCH == m]) - nsw(LAB[MATCH == m]))))} for m in MATCHES}
    res = {"pooled_f1": float(macro_f1(Y, LAB)), "mean_f1": float(np.mean([by[m]["f1"] for m in MATCHES])),
           "switch_mae": float(np.mean(np.abs(nsw(Y) - nsw(LAB)))), "by_match": by, "tempo_k": ks,
           "pred_changes_mean": float(np.mean(nsw(LAB)))}
    return res, LAB, Q, N


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    ALL = np.ones(len(MATCH), bool)
    w0 = fit(ALL); sub = np.load(FTT / "submission" / "task1_two_step.npz")
    print("check weights vs submission: max|coef diff|", float(np.abs(w0["coef"] - sub["coef"]).max()),
          "k", w0["tempo_k"], float(sub["tempo_k"]), "pca_expl", w0["pca_explained"], float(sub["pca_explained"]))
    np.save(OUT / "pca_sv2_all6.npy", w0["pca_sv2"])
    res = {}
    final, LAB, Q, N = lomo()
    persist = np.repeat(P0[:, None], 1000, axis=1)
    sl = lambda a, b: a[:, b * 250:(b + 1) * 250]
    final["bands_mean"] = [float(np.mean([macro_f1(sl(Y[MATCH == m], b), sl(LAB[MATCH == m], b)) for m in MATCHES])) for b in range(4)]
    final["bands_pooled"] = [float(macro_f1(sl(Y, b), sl(LAB, b))) for b in range(4)]
    final["acc"] = float(np.mean(Y == LAB))
    final["changes_hist"] = np.bincount(nsw(LAB), minlength=13).tolist()
    final["N_mean"] = float(N.mean()); final["placed_lt_N"] = float(np.mean(nsw(LAB) < N))
    acc = (Y == LAB).mean(axis=1); pacc = (Y == persist).mean(axis=1)
    final["win_vs_persist"] = {"better": float(np.mean(acc > pacc + 1e-9)), "same": float(np.mean(np.abs(acc - pacc) <= 1e-9)),
                               "worse": float(np.mean(acc < pacc - 1e-9)),
                               "gain_when_better": float(np.mean((acc - pacc)[acc > pacc + 1e-9])),
                               "loss_when_worse": float(np.mean((pacc - acc)[acc < pacc - 1e-9])),
                               "persist_acc": float(np.mean(Y == persist))}
    res["final"] = final
    np.savez_compressed(OUT / "task1_lomo_final.npz", ids=tt.D["ids"], LAB=LAB, Q=Q, N=N)
    byp = {m: {"f1": float(macro_f1(Y[MATCH == m], persist[MATCH == m])), "mae": float(np.mean(nsw(Y[MATCH == m])))} for m in MATCHES}
    res["persistence"] = {"pooled_f1": float(macro_f1(Y, persist)), "mean_f1": float(np.mean([byp[m]["f1"] for m in MATCHES])),
                          "switch_mae": float(np.mean(nsw(Y))), "by_match": byp,
                          "bands_mean": [float(np.mean([macro_f1(sl(Y[MATCH == m], b), sl(persist[MATCH == m], b)) for m in MATCHES])) for b in range(4)],
                          "bands_pooled": [float(macro_f1(sl(Y, b), sl(persist, b))) for b in range(4)]}
    # ladder of the steps, on our six matches (each match left out)
    steps = {
        "day3_thr055": dict(thr=np.full(40, 0.55)),
        "no_weights": dict(c_reg=0.0, c_pca=0.0, p_reg=0.0, p_pca=0.0),
        "no_weights_C001_thr05_nosmooth": dict(c_reg=0.0, c_pca=0.0, p_reg=0.0, p_pca=0.0, C=0.01, thr=np.full(40, 0.5), smooth=False),
        "with_load": dict(variant="pca_role_load_plus"),
        "no_smooth": dict(smooth=False),
        "dp_only": dict(thr=None),
    }
    for k, kw in steps.items():
        r, *_ = lomo(**kw); res[k] = r
        print(f"{k:32s} pooled {r['pooled_f1']:.4f} mean {r['mean_f1']:.4f} mae {r['switch_mae']:.3f}")
    for k in ("final", "persistence"):
        r = res[k]
        print(k, f"pooled {r['pooled_f1']:.4f} mean {r['mean_f1']:.4f} mae {r['switch_mae']:.3f}",
              {m: round(r['by_match'][m]['f1'], 4) for m in MATCHES})
    print("bands", final["bands_pooled"], res["persistence"]["bands_pooled"], "N mean", final["N_mean"], "pred", final["pred_changes_mean"],
          "placed<N", final["placed_lt_N"], "k", final["tempo_k"])
    (OUT / "t1_final.json").write_text(json.dumps(res, indent=1))
