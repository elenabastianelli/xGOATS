"""
[PHASE 16, 14 Dec] The load from Savitzky-Golay smoothed positions (course, Week 2 "Tracking data"), both tasks.

Why: the load until 13 Dec (effort40, team_tech2.py formula) used the second difference of the raw 25 Hz positions.
Its accelerations average about 5 m/s2 against 0.3-0.7 m/s2 after smoothing, and it correlates -0.17 to -0.02 with the
smoothed load (team medians 207 against 28): it measured mostly tracking noise. The course's recipe: clean, smooth positions -> velocity, smooth again ->
acceleration (submission/tt2_features.effort_at_cutoff, window 15 frames = 0.6 s, order 2, fixed before testing).

Three loads for every official window, computed here from data_codabench/ (history up to the cutoff only):
  raw      the 13 Dec formula (kept below as raw_effort_at_cutoff)
  SG       submission/tt2_features.team_effort (the final package)
  none     the same models without the two load columns
Task 1: two-step model, variant pca_role_load_plus (the final one); each match left out once, C chosen inside the
training matches; decoding two-step (decode) and hybrid (decode_hybrid). Mean of the single-match macro F1 (the final
evaluation scores one hidden match), switch-count MAE.
Task 2: the final Ridge (pipeline/train_v4_models.py design, base = exact control), alpha chosen inside, smooth output;
MAE x 100 in the kit's 4 bands.
Results (14 Dec): Task 1 hybrid F1 raw 0.6658, SG 0.6608 (better in 2 of 6), none 0.6634; two-step 0.6619 / 0.6603 /
0.6612; hybrid vs two-step with raw load +0.0039 (better in 5 of 6). Task 2 0-40 s raw 8.52, SG 8.37 (better in 5 of 6),
none 8.38. Run from the repository root:  python experiments/load_savitzky_golay.py      Output: outputs/phase16/sg_load.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "pipeline")); sys.path.insert(0, str(ROOT / "submission"))
from paths import CODABENCH_DIR  # noqa: E402
import evaluation_harness as hs  # noqa: E402
import numpy_models as nm  # noqa: E402
import tt2_features as tf  # noqa: E402
import train_two_step as tt  # noqa: E402
import train_v4_models as fin  # noqa: E402
import two_step as ts  # noqa: E402

OUT = ROOT / "outputs" / "phase16"


def raw_effort_at_cutoff(xy, c):
    # the 13 Dec load (team_tech2.py effort40 at frame c): second difference of the raw positions
    lo = max(c - tf.EFFORT_FRAMES - 1, 0)
    seg = xy[lo:c + 1]
    step = np.hypot(np.diff(seg[..., 0], axis=0), np.diff(seg[..., 1], axis=0))
    step[np.nan_to_num(step, nan=np.inf) > tf.PLAYER_MAX_STEP] = np.nan
    speed = np.vstack([np.full((1, seg.shape[1]), np.nan), step / tf.DT])
    acc = np.vstack([np.full((1, seg.shape[1]), np.nan), np.diff(speed, axis=0) / tf.DT])
    contrib = np.abs(acc) * tf.DT
    if lo == 0:
        contrib[:2] = np.nan
    window = contrib[-min(tf.EFFORT_FRAMES, c + 1):]
    valid = np.isfinite(window)
    return np.where(valid, window, 0.0).sum(axis=0), valid.sum(axis=0) / tf.EFFORT_FRAMES


def raw_team_effort(xy, c):
    e, cov = raw_effort_at_cutoff(xy, c)
    ok = np.isfinite(xy[c]).all(axis=1) & (cov >= tf.MIN_COVERAGE)
    return float(np.mean(e[ok] / cov[ok])) if ok.any() else np.nan


def loads():
    """(windows, 2) home/away load for 'raw' and 'SG', in the order of the window table."""
    val = {}
    for m in hs.MATCHES:
        man = json.loads((CODABENCH_DIR / m / "manifest.json").read_text())
        for h in man["halves"]:
            with np.load(CODABENCH_DIR / m / f"{h}.npz") as z:
                xy = {"home": np.asarray(z["home"], float), "away": np.asarray(z["away"], float)}
            for w in man["windows"]["task1"]:
                if w["half"] == h:
                    c = w["cutoff_index"]
                    val[w["id"]] = [raw_team_effort(xy["home"], c), raw_team_effort(xy["away"], c),
                                    tf.team_effort(xy["home"], c), tf.team_effort(xy["away"], c)]
    A = np.array([val[str(i)] for i in tt.D["ids"]])
    return {"raw": A[:, :2], "SG": A[:, 2:]}


def task1(home_away):
    """Each match left out once; returns {decoding: {match: F1}} and the switch MAE."""
    if home_away is None:
        v = dict(tt.VARIANTS["pca_role_load_plus"], load=False)
    else:
        v = tt.VARIANTS["pca_role_load_plus"]
        on_ball_home = tt.P0 == 1
        tt.RAW["load"] = np.column_stack([np.where(on_ball_home, home_away[:, 0], home_away[:, 1]),
                                          np.where(on_ball_home, home_away[:, 1], home_away[:, 0])])   # P, D
    keep2 = np.zeros((len(tt.MATCH), 40), bool); keeph = keep2.copy()
    for test in hs.MATCHES:
        rows = tt.MATCH == test
        w = tt.train(tt.MATCH != test, v)
        _, Q, N = tt.predict_rows(w, rows)
        keep2[rows] = ts.decode(Q, N)
        keeph[rows] = np.array([ts.decode_hybrid(q, n) for q, n in zip(Q, N)])
    y = tt.D["task1_target"]
    nsw = lambda a: np.sum(np.diff(a, axis=1) != 0, axis=1)
    out = {}
    for name, keep in (("two_step", keep2), ("hybrid", keeph)):
        lab = ts.frame_labels(keep, tt.P0)
        out[name] = {m: float(hs.kit_scoring.macro_f1(y[tt.MATCH == m], lab[tt.MATCH == m])) for m in hs.MATCHES}
        out[name + "_switch_mae"] = float(np.mean(np.abs(nsw(y) - nsw(lab))))
    return out


def task2(home_away):
    D = dict(tt.D); D["features"] = D["features"].copy(); D["names"] = list(D["names"])
    if home_away is not None:
        for j, n in enumerate(("effort_home", "effort_away")):
            D["features"][:, D["names"].index(n)] = home_away[:, j]
    match = D["match"]; base = fin.t2_base(D); home = D["task2_target"]
    T = home.reshape(-1, 40, 25).mean(axis=2) - base[:, None]

    def design(train):
        X, _ = fin.t2_design(D, train, tempo5=False)               # v3 design (no tempo_5min)
        return X if home_away is not None else X[:, 2:]          # the two load columns come first
    blocks = np.zeros_like(T)
    for test in hs.MATCHES:
        tr, te = match != test, match == test
        loss = {}
        for a in hs.ALPHAS:
            ls = []
            for v in [m for m in hs.MATCHES if m != test]:
                itr, iva = tr & (match != v), match == v
                X = design(itr)
                p = base[iva][:, None] + nm.predict_ridge(nm.fit_ridge(X[itr], T[itr], a), X[iva])
                ls.append(np.abs(np.repeat(np.clip(p, 0, 1), 25, axis=1) - home[iva]).mean())
            loss[a] = float(np.mean(ls))
        a = min(loss, key=loss.get)
        X = design(tr)
        blocks[te] = base[te][:, None] + nm.predict_ridge(nm.fit_ridge(X[tr], T[tr], a), X[te])
    frames = np.clip(np.array([np.interp(np.arange(1, 1001), np.r_[0, np.arange(40) * 25 + 13], np.r_[s, b])
                               for b, s in zip(blocks, base)]), 0, 1)
    err = 100 * np.abs(frames - home)
    return {"pooled": [float(err[:, k * 250:(k + 1) * 250].mean()) for k in range(4)],
            **{m: [float(err[match == m][:, k * 250:(k + 1) * 250].mean()) for k in range(4)] for m in hs.MATCHES}}


if __name__ == "__main__":
    L = loads()
    print("load medians (team on the ball): raw", round(float(np.nanmedian(L["raw"])), 1), " SG",
          round(float(np.nanmedian(L["SG"])), 1), "  correlation raw-SG (home)",
          round(float(np.corrcoef(*[np.nan_to_num(L[k][:, 0], nan=np.nanmedian(L[k][:, 0])) for k in ("raw", "SG")])[0, 1]), 3))
    res = {name: {"task1": task1(L.get(name)), "task2": task2(L.get(name))} for name in ("raw", "SG", "none")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sg_load.json").write_text(json.dumps(res, indent=1))
    ref = res["raw"]
    print(f"{'load':5s} {'decoding':9s} {'F1 mean':>8s}  diff vs raw (better in)  switch MAE")
    for name, r in res.items():
        for dec in ("two_step", "hybrid"):
            d = np.array([r["task1"][dec][m] - ref["task1"][dec][m] for m in hs.MATCHES])
            print(f"{name:5s} {dec:9s} {np.mean(list(r['task1'][dec].values())):8.4f}  {d.mean():+.4f} ({int((d > 1e-12).sum())}/6)"
                  f"        {r['task1'][dec + '_switch_mae']:.3f}")
    d = np.array([res["raw"]["task1"]["hybrid"][m] - res["raw"]["task1"]["two_step"][m] for m in hs.MATCHES])
    print(f"raw load, hybrid - two-step: {d.mean():+.4f} (better in {int((d > 1e-12).sum())}/6)")
    print(f"\nTask 2 (MAE x 100)  0-10  10-20 20-30 30-40 | 0-40 | 0-40 better than raw in")
    for name, r in res.items():
        bands = r["task2"]["pooled"]
        better = sum(np.mean(r["task2"][m]) < np.mean(ref["task2"][m]) - 1e-12 for m in hs.MATCHES)
        print(f"{name:18s} " + " ".join(f"{b:5.2f}" for b in bands) + f" | {np.mean(bands):5.2f} | {better}/6")
