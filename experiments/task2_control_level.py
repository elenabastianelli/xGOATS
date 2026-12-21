"""
[PHASE 9, 13 Dec] Task 2 test: (1) the kit's exact control at the cutoff as the base of the forecast, instead of our 1-m
grid Voronoi at 5 Hz; (2) the match's control LEVEL (mean home share with the ball in play over the last 5 min,
10 min and since the start of the half), because control drifts back to a level set by the two teams; (3) short
means of the exact control (1 s, 5 s, 10 s, 1 min) and its change over 1 s and 5 s.
Same model as the final Task 2 (Ridge with load, home view, smooth output), each match left out once, alpha chosen
inside the training matches (grid 1 / 10 / 100 / 1000 / 3000), kit bands. History = frames up to the cutoff only.
Run from the repository root:  python experiments/task2_control_level.py      Output: outputs/phase9/
"""
import json, sys
import numpy as np
ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT + "/pipeline"); sys.path.insert(0, ROOT)
import numpy_models as nm, evaluation_harness as hs
OUT = ROOT + "/outputs/phase9/task2_control_level.json"; __import__("os").makedirs(ROOT + "/outputs/phase9", exist_ok=True)
D = hs.load(); MATCH = hs.MATCH = D["match"]; MATCHES = hs.MATCHES
p0 = D["p0"]; HOME = D["task2_target"]; HB = HOME.reshape(-1, 40, 25).mean(axis=2)
C_OURS = hs.col(D, "control_home_now"); EX = D["control_at_cutoff"]; EX = np.where(np.isfinite(EX), EX, C_OURS)

# ---- history features from the kit's exact control (only frames <= cutoff; ball in play only for the levels)
def hist_feats():
    rows = {}
    for m in MATCHES:
        man = json.load(open(f"{ROOT}/data_codabench/{m}/manifest.json"))
        for h in man["halves"]:
            d = np.load(f"{ROOT}/data_codabench/{m}/{h}.npz"); c = d["control"][:, 0]; act = d["active"].astype(bool)
            ok = act & np.isfinite(c)
            cs = np.cumsum(np.where(ok, c, 0)); cn = np.cumsum(ok)
            def mean_last(i, n):
                a = max(0, i - n); s = cs[i] - (cs[a - 1] if a > 0 else 0); k = cn[i] - (cn[a - 1] if a > 0 else 0)
                return s / k if k > 0 else np.nan
            for w in man["windows"]["task2"]:
                if w["half"] != h: continue
                i = w["cutoff_index"]
                rows[w["id"]] = [mean_last(i, 25), mean_last(i, 125), mean_last(i, 250),
                                 mean_last(i, 1500), mean_last(i, 7500), mean_last(i, 15000), mean_last(i, 10**7),
                                 c[i] - c[max(0, i - 25)], c[i] - c[max(0, i - 125)]]
    return np.array([rows[i] for i in D["ids"]])
H = hist_feats()
NAMES = ["c1s", "c5s", "c10s", "c1min", "c5min", "c10min", "c_half", "d1s", "d5s"]
for j in range(H.shape[1]):                      # fill rare blanks with the exact control now / 0
    bad = ~np.isfinite(H[:, j]); H[bad, j] = EX[bad] if not NAMES[j].startswith("d") else 0.0

def design(train, base, extra):
    s = np.where(p0 == 1, 1.0, -1.0)
    cols = [hs.col(D, "effort_home"), hs.col(D, "effort_away"), base - 0.5, s]
    for f in hs.SIGNED:
        x = hs.col(D, f); cols.append(s * (x - np.nanmean(x[train])))
    cols += [hs.col(D, f) for f in hs.DYNAMICS]
    cols += [H[:, NAMES.index(n)] - base if n[0] == "c" else H[:, NAMES.index(n)] for n in extra]
    return np.column_stack(cols)

FR = np.arange(1, 1001); CEN = np.arange(40) * 25 + 13
def interp(blocks, start):
    return np.clip(np.array([np.interp(FR, np.r_[0, CEN], np.r_[s, b]) for b, s in zip(blocks, start)]), 0, 1)
ALPHAS = [1.0, 10.0, 100.0, 1000.0, 3000.0]
def run(base, extra):
    T = HB - base[:, None]; blocks = np.zeros_like(HB); picks = {}
    for test in MATCHES:
        te, tr = MATCH == test, MATCH != test
        best, bl = None, np.inf
        for a in ALPHAS:
            ls = []
            for v in [m for m in MATCHES if m != test]:
                itr, iva = tr & (MATCH != v), MATCH == v
                X = design(itr, base, extra)
                p = base[iva][:, None] + nm.predict_ridge(nm.fit_ridge(X[itr], T[itr], a), X[iva])
                ls.append(np.abs(np.repeat(np.clip(p, 0, 1), 25, 1) - HOME[iva]).mean())
            if np.mean(ls) < bl: best, bl = a, np.mean(ls)
        X = design(tr, base, extra); picks[test] = best
        blocks[te] = base[te][:, None] + nm.predict_ridge(nm.fit_ridge(X[tr], T[tr], best), X[te])
    pred = interp(blocks, EX)
    err = 100 * np.abs(pred - HOME)
    out = {"pooled": [float(err[:, k*250:(k+1)*250].mean()) for k in range(4)], "alpha": picks}
    for m in MATCHES: out[m] = [float(err[MATCH == m][:, k*250:(k+1)*250].mean()) for k in range(4)]
    return out
V = {"V0 final now (our grid control as base)": (C_OURS, []),
     "V1 exact kit control as base": (EX, []),
     "V2 V1 + level 5min/10min/half": (EX, ["c5min", "c10min", "c_half"]),
     "V3 V2 + 1-s/5-s/10-s means + 1min": (EX, ["c1s", "c5s", "c10s", "c1min", "c5min", "c10min", "c_half"]),
     "V4 V3 + exact changes 1s/5s": (EX, ["c1s", "c5s", "c10s", "c1min", "c5min", "c10min", "c_half", "d1s", "d5s"])}
res = {}
pers = 100*np.abs(np.repeat(EX[:, None], 1000, 1) - HOME)
res["persistence"] = {"pooled": [float(pers[:, k*250:(k+1)*250].mean()) for k in range(4)],
                      **{m: [float(pers[MATCH == m][:, k*250:(k+1)*250].mean()) for k in range(4)] for m in MATCHES}}
for k, (b, e) in V.items():
    res[k] = run(b, e)
json.dump(res, open(OUT, "w"), indent=1)
print(f"{'model':42s} 0-10  10-20 20-30 30-40 | 0-40 | J03WPY 0-10..30-40")
for k, r in res.items():
    p = r["pooled"]; w = r["J03WPY"]
    print(f"{k:42s} " + " ".join(f"{x:5.2f}" for x in p) + f" | {np.mean(p):5.2f} | " + " ".join(f"{x:5.2f}" for x in w))
base = res["V0 final now (our grid control as base)"]
for k in list(V)[1:]:
    better = [sum(res[k][m][b] < base[m][b] for m in MATCHES) for b in range(4)]
    print(k, "better than V0 in (of 6) per band:", better, " alphas:", res[k]["alpha"])
