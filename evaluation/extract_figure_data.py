"""Descriptive numbers and examples used by the figures (final models).
Usage, from the repository root:  python evaluation/extract_figure_data.py [OUT]
(after evaluate_final_task1.py and reconstruct_final_task2.py, which write into the same OUT)"""
import json, sys, runpy, importlib.util
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]                  # the repository root
sys.path.insert(0, str(ROOT))
from paths import KIT_DIR  # noqa: E402  (the course's starting kit, see paths.py)
FTT, KIT = ROOT, KIT_DIR
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "evaluation"
g = runpy.run_path(str(Path(__file__).parent / "evaluate_final_task1.py"), run_name="lib")
tt, ts, np_ = g["tt"], g["ts"], np
fit, predict, macro_f1, nsw = g["fit"], g["predict"], g["macro_f1"], g["nsw"]
Y, P0, MATCH, MATCHES, T5RAW = g["Y"], g["P0"], g["MATCH"], g["MATCHES"], g["T5RAW"]
sys.path.insert(0, str(FTT / "submission"))
import t2_extra as t2x  # noqa
from paths import CODABENCH_DIR  # noqa
out = {}
ALL = np.ones(len(MATCH), bool)

# ---- Task 1: in-sample score of the final weights (overfitting check)
w0 = fit(ALL); LAB, _, _ = predict(w0, ALL)
out["t1_insample_mean_f1"] = float(np.mean([macro_f1(Y[MATCH == m], LAB[MATCH == m]) for m in MATCHES]))
out["t1_insample_pooled_f1"] = float(macro_f1(Y, LAB))

# ---- Task 1: training weights (regressions) by tempo fifth, and by number of changes
tempo = g["tempo_mix"](ALL); n = tt.NSW.astype(float)
s = tempo ** 2 * (1 + 0.3 * n); s = s / s.mean()
s_pca = tempo ** 2 * (1 + 1.0 * n); s_pca = s_pca / s_pca.mean()
q = np.quantile(tempo, [0.2, 0.4, 0.6, 0.8])
grp = np.searchsorted(q, tempo)
out["weights_by_tempo_fifth"] = {"share_reg": [float(s[grp == k].sum() / s.sum()) for k in range(5)],
                                 "share_pca": [float(s_pca[grp == k].sum() / s_pca.sum()) for k in range(5)],
                                 "tempo_range": [[float(tempo[grp == k].min()), float(tempo[grp == k].max())] for k in range(5)],
                                 "changes_mean": [float(n[grp == k].mean()) for k in range(5)]}
out["weight_examples"] = {"min": float(s.min()), "max": float(s.max()), "median": float(np.median(s)),
                          "tempo_median": float(np.median(tempo))}
# the hidden match: 3.45 changes per window; ours by match
out["changes_per_window_by_match"] = {m: float(n[MATCH == m].mean()) for m in MATCHES}
out["tempo_vs_changes"] = {"tempo": np.round(tempo, 3).tolist(), "changes": n.astype(int).tolist(),
                           "k_all6": float(w0["tempo_k"])}
# ---- Task 1: average keep chance by second (LOMO, smoothed) and the threshold
L = np.load(OUT / "task1_lomo_final.npz")
Q = L["Q"]
out["q_mean_by_second"] = Q.mean(axis=0).round(4).tolist()
out["q_median_by_second"] = np.median(Q, axis=0).round(4).tolist()
thr = g["THR_FINAL"]
below = Q < thr
first = np.where(below.any(axis=1), below.argmax(axis=1), -1)
out["first_below_hist"] = np.bincount(first[first >= 0], minlength=40).tolist()
out["share_no_second_below"] = float(np.mean(first < 0))
out["N_hist"] = np.bincount(L["N"], minlength=10).tolist()

# ---- Task 2: how far off is the guess of where a player will be? (all official windows)
HZ = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30)
err = {k: {h: [] for h in HZ} for k in ("still", "const", "learned")}
ids = [str(i) for i in tt.D["ids"]]; idset = set(ids)
example = None
for m in MATCHES:
    man = json.loads((CODABENCH_DIR / m / "manifest.json").read_text())
    for h in man["halves"]:
        with np.load(CODABENCH_DIR / m / f"{h}.npz") as zz:
            Z = {k: zz[k] for k in zz.files}
        home, away, ball = Z["home"].astype(float), Z["away"].astype(float), Z["ball"].astype(float)
        for wd in man["windows"]["task1"]:
            if wd["half"] != h or wd["id"] not in idset:
                continue
            c = wd["cutoff_index"]
            b = ball[c]; bv = (ball[c] - ball[max(c - 5, 0)]) / 0.2
            if not (np.isfinite(b).all() and np.isfinite(bv).all()):
                b = np.nan_to_num(b); bv = np.zeros(2)
            for xy, opp in ((home, away), (away, home)):
                p, F = t2x._feats(xy[:c + 1], opp[:c + 1], c, b, bv); F = np.nan_to_num(F)
                vel = np.where(np.isfinite(xy[max(c - 10, 0)]).all(axis=1)[:, None], (xy[c] - xy[max(c - 10, 0)]) / 0.4, 0.0)
                for hz in HZ:
                    j = c + 25 * hz
                    if j >= len(xy):
                        continue
                    truth = xy[j]; ok = np.isfinite(truth).all(axis=1) & np.isfinite(p).all(axis=1)
                    co = t2x.MOTION[hz]
                    learned = p + np.stack([F[:, :, 0] @ co, F[:, :, 1] @ co], 1)
                    for k, guess in (("still", p), ("const", p + vel * hz), ("learned", learned)):
                        err[k][hz].extend(np.hypot(*(guess[ok] - truth[ok]).T).tolist())
            if wd["id"] == "J03WPY_firstHalf_51736":
                pH, FH = t2x._feats(home[:c + 1], away[:c + 1], c, b, bv); pA, FA = t2x._feats(away[:c + 1], home[:c + 1], c, b, bv)
                FH, FA = np.nan_to_num(FH), np.nan_to_num(FA); co = t2x.MOTION[10]
                vH = (home[c] - home[c - 10]) / 0.4; vA = (away[c] - away[c - 10]) / 0.4
                example = {"home_now": home[c].round(2).tolist(), "away_now": away[c].round(2).tolist(), "ball_now": ball[c].round(2).tolist(),
                           "home_10": (pH + np.stack([FH[:, :, 0] @ co, FH[:, :, 1] @ co], 1)).round(2).tolist(),
                           "away_10": (pA + np.stack([FA[:, :, 0] @ co, FA[:, :, 1] @ co], 1)).round(2).tolist(),
                           "home_const10": (home[c] + vH * 10).round(2).tolist(), "away_const10": (away[c] + vA * 10).round(2).tolist(),
                           "home_true10": home[c + 250].round(2).tolist(), "away_true10": away[c + 250].round(2).tolist(),
                           "ball_true10": ball[c + 250].round(2).tolist(), "pitch_bounds": Z["pitch_bounds"].tolist(),
                           "control_now": float(Z["control"][c, 0]), "control_true10": float(Z["control"][c + 250, 0])}
    print("movement", m, flush=True)
out["movement_error_m"] = {k: {str(h): float(np.mean(v)) for h, v in d.items()} for k, d in err.items()}
out["movement_n"] = len(err["still"][10])
out["movement_example"] = example
co = {h: t2x.MOTION[h] for h in HZ}
out["motion_coef"] = {str(h): co[h].tolist() for h in HZ}
out["motion_run_seconds"] = {str(h): float(co[h][0] + co[h][1]) for h in HZ}
out["motion_anchor"] = {str(h): float(co[h][5]) for h in HZ}

# ---- Task 2: example forecast (model that never saw J03WPY; reconstructed weights) + per-window stats
L2 = np.load(OUT / "task2_lomo_final.npz")
ids2 = [str(i) for i in L2["ids"]]
win = {m: np.load(FTT / f"outputs/windows/{m}.npz") for m in MATCHES}
for wid in ("J03WPY_firstHalf_51736", "J03WPY_firstHalf_68552"):
    m = wid.split("_")[0]; wt = win[m]; r = list(map(str, wt["ids"])).index(wid)
    truth = wt["task2_target"][r]; pred = L2["pred"][ids2.index(wid)].astype(float)
    now = float(wt["control_at_cutoff"][r]) if "control_at_cutoff" in wt.files else float("nan")
    out.setdefault("t2_examples", {})[wid] = {"truth": truth.round(4).tolist(), "pred": pred.round(4).tolist(), "now": now,
        "mae_bands": [float(100 * np.mean(np.abs(truth[b * 250:(b + 1) * 250] - pred[b * 250:(b + 1) * 250]))) for b in range(4)],
        "persist_bands": [float(100 * np.mean(np.abs(truth[b * 250:(b + 1) * 250] - now))) for b in range(4)]}
(OUT / "extract_final.json").write_text(json.dumps(out))
print("in-sample", out["t1_insample_mean_f1"], out["t1_insample_pooled_f1"])
print("weights by tempo fifth", out["weights_by_tempo_fifth"])
print("movement error", {k: {h: round(v, 2) for h, v in d.items()} for k, d in out["movement_error_m"].items()}, out["movement_n"])
print("run seconds", {h: round(v, 2) for h, v in out["motion_run_seconds"].items()})
print("anchor", {h: round(v, 2) for h, v in out["motion_anchor"].items()})
print("q mean", out["q_mean_by_second"][::5], "no second below", out["share_no_second_below"])
print("t2 ex", {k: (np.round(v["mae_bands"], 2).tolist(), np.round(v["persist_bands"], 2).tolist(), v["now"]) for k, v in out["t2_examples"].items()})
print("changes per window by match", out["changes_per_window_by_match"])
