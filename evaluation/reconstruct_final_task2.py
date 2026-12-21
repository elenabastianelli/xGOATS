"""Task 2 final model (submission/), reconstructed for evaluation: the final ridge sets were fitted during the final
evaluation days and no training script was kept, so this script rebuilds them.
1. clues of every window with the submission's own functions (as pipeline/train_task2_ridge.py), cached;
2. refit task2 / task2b / task2c (Ridge, alpha 100, weights tempo^4) and compare with submission/final_weights.npz;
3. the full output pipeline of control_model.py (blend with the movement forecast, shrink, pull to own average),
   checked against ControlModel.predict; 4. leave-one-match-out (motion2_coef kept as trained on all 6).
Usage, from the repository root, after the pipeline (docs/reproducibility.md):
    python evaluation/reconstruct_final_task2.py [OUT]   (default OUT: outputs/evaluation)
The rebuilt weights differ from the submitted ones by at most 0.03 (standardised units); the output pipeline is
identical to ControlModel.predict (checked on 40 windows). The movement model (motion2_coef.npz) is used as
submitted, trained on all six matches, so the leave-one-match-out scores are slightly optimistic."""
import json, sys, importlib.util
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]                  # the repository root
sys.path.insert(0, str(ROOT))
from paths import KIT_DIR  # noqa: E402  (the course's starting kit, see paths.py)
FTT, KIT = ROOT, KIT_DIR
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "evaluation"
SUB = FTT / "submission"
sys.path[:0] = [str(SUB), str(FTT / "pipeline"), str(FTT)]
import train_v4_models as tf  # noqa
import numpy_models as nm  # noqa
import evaluation_harness as hs  # noqa
import train_two_step as tt  # noqa
from paths import CODABENCH_DIR  # noqa
import tt2_features as tt2  # noqa
import t2_extra as t2x  # noqa
from control_model import ControlModel  # noqa
_s = importlib.util.spec_from_file_location("history", KIT / "ingestion_program" / "history.py")
history = importlib.util.module_from_spec(_s); _s.loader.exec_module(history)

D = tf.load()
ids = [str(i) for i in D["ids"]]
idx = {i: k for k, i in enumerate(ids)}
names_all = list(D["names"])
cache = OUT / "t2_clues_cache.npz"
if cache.exists():
    z = np.load(cache); effort, E = z["effort"], z["E"]; assert list(z["names"]) == t2x.EXTRA_NAMES
else:
    effort = np.full((len(ids), 2), np.nan); E = np.full((len(ids), len(t2x.EXTRA_NAMES)), np.nan)
    for m in hs.MATCHES:
        man = json.loads((CODABENCH_DIR / m / "manifest.json").read_text())
        for h in man["halves"]:
            with np.load(CODABENCH_DIR / m / f"{h}.npz") as zz:
                Z = {k: zz[k] for k in zz.files}
            for w in man["windows"]["task1"]:
                if w["half"] != h or w["id"] not in idx:
                    continue
                e = w["cutoff_index"] + 1
                tr = {k: (v[:e] if v.ndim > 0 else v) for k, v in Z.items()}
                f = tt2.cutoff_features(tr)
                effort[idx[w["id"]]] = [f["effort_home"], f["effort_away"]]
                o = t2x.extra_clues(tr)
                E[idx[w["id"]]] = [o[n] for n in t2x.EXTRA_NAMES]
        print("clues", m, flush=True)
    np.savez(cache, effort=effort, E=E, names=np.array(t2x.EXTRA_NAMES))
D["features"] = D["features"].copy()
for j, n in enumerate(("effort_home", "effort_away")):
    D["features"][:, names_all.index(n)] = effort[:, j]

MATCH = D["match"]; ALL = np.ones(len(ids), bool)
C_NOW = tf.t2_base(D)
HOME = D["task2_target"]
T2 = HOME.reshape(-1, 40, 25).mean(axis=2) - C_NOW[:, None]
base_names = (list(tf.T2_LOAD) + ["control_now", "home_on_ball"] + [f"home_on_ball_x_{f}" for f in hs.SIGNED]
              + list(hs.DYNAMICS) + ["tempo_5min"])
t5 = D["features"][:, names_all.index("tempo_5min")].astype(float)
t5 = np.where(np.isfinite(t5) & (t5 > 0), t5, np.nanmedian(t5))
t10 = np.nan_to_num(tt.TEMPO, nan=np.nanmedian(tt.TEMPO))
TEMPO = 0.5 * (t5 + t10)
EX = list(t2x.EXTRA_NAMES)
SUBW = dict(np.load(SUB / "final_weights.npz", allow_pickle=False))
SETS = {k: [str(x) for x in SUBW[f"{k}_features"]] for k in ("task2", "task2b", "task2c")}
assert [n for n in SETS["task2"] if n in base_names] == [n for n in base_names if n not in tf.T2_LOAD]
assert SETS["task2b"][:len(base_names)] == base_names and SETS["task2c"][:len(base_names)] == base_names
assert set(SETS["task2"]) - set(base_names) == set(EX)


def fit_ridge_w(X, Y, alpha, s):
    p = nm.fit_prepare(X); Zs = nm.prepare(p, X); Y = np.asarray(Y, float)
    s = s / s.mean(); ym = (s[:, None] * Y).sum(0) / s.sum()
    B = np.linalg.solve(Zs.T @ (Zs * s[:, None]) + alpha * np.eye(Zs.shape[1]), Zs.T @ ((Y - ym) * s[:, None]))
    return {**p, "coef": B, "intercept": ym}


def table(train):
    X2, means = tf.t2_design(D, train)
    cols = {n: X2[:, i] for i, n in enumerate(base_names)}
    cols.update({n: E[:, i] for i, n in enumerate(EX)})
    return cols, means


def fit_all(train, power=4.0, sets=SETS):
    cols, means = table(train)
    s = TEMPO[train] ** power
    w = {}
    for k, nmz in sets.items():
        X = np.column_stack([cols[n] for n in nmz])
        m = fit_ridge_w(X[train], T2[train], 100.0, s)
        w[f"{k}_median"], w[f"{k}_mean"], w[f"{k}_scale"] = m["median"], m["mean"], m["scale"]
        w[f"{k}_coef"], w[f"{k}_intercept"], w[f"{k}_features"] = m["coef"].T, m["intercept"], np.array(nmz)
    return w, means


MV_T = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30)
FR = np.arange(1000)
SHRINK = np.interp(FR, [0, 125, 249, 250, 500, 749, 750, 999], [1.0, 1.0, 0.8, 0.9, 0.9, 0.9, 1.0, 1.0])
PULL = np.interp(FR, [0, 250, 749, 999], [0.0, 0.0, 0.2 * 499 / 749, 0.4])
MIXW = np.r_[np.full(10, 0.5), np.full(10, 0.4), np.full(10, 0.1)]


def pipeline(w, rows, stages="all", recentre=None):
    """control_model.py for many windows. stages: 'ridge' = Ridge only (task2/b/c by band, straight lines, clip);
    'mix' = + movement blend; 'all' = + shrink and pull (the final model)."""
    cols, _ = table(recentre if recentre is not None else ALL)
    out = np.zeros((rows.sum(), 1000))
    P = {}
    for k in SETS:
        X = np.column_stack([cols[n] for n in [str(s) for s in w[f"{k}_features"]]])[rows]
        X = np.where(np.isfinite(X), X, w[f"{k}_median"]); Zs = (X - w[f"{k}_mean"]) / w[f"{k}_scale"]
        P[k] = Zs @ w[f"{k}_coef"].T + w[f"{k}_intercept"]
    start = C_NOW[rows]; mv = np.column_stack([cols[f"mv{t}"] for t in MV_T])[rows]; call = cols["call"][rows]
    for i in range(rows.sum()):
        d = np.concatenate([P["task2"][i, :10], P["task2b"][i, 10:30], P["task2c"][i, 30:]])
        if stages in ("mix", "all", "mix_pull", "mix_shrink") and np.all(np.isfinite(mv[i])):
            pr = np.interp(np.arange(40) + 0.5, [0] + list(MV_T), np.r_[0.0, mv[i]])
            d[:30] = (1 - MIXW) * d[:30] + MIXW * pr[:30]
        home = np.clip(tt2.interpolate_blocks(start[i] + d, start[i]), 0, 1)
        if stages in ("all", "mix_shrink"):
            home = start[i] + (home - start[i]) * SHRINK
        if stages in ("all", "mix_pull"):
            own = float(np.clip(start[i] + call[i], 0, 1)) if np.isfinite(call[i]) else 0.5
            home = np.clip((1 - PULL) * home + PULL * own, 0, 1)
        out[i] = home
    return out


def bands(pred, rows):
    err = 100 * np.abs(pred - HOME[rows])
    return [float(err[:, k * 250:(k + 1) * 250].mean()) for k in range(4)]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    # 2. reproduction of the uploaded weights
    for p in (4.0, 2.0, 0.0):
        w, means = fit_all(ALL, p)
        print(f"tempo^{p:g}: max|coef diff| " + " ".join(f"{k} {np.abs(w[k + '_coef'] - SUBW[k + '_coef']).max():.2e}" for k in SETS)
              + " intercept " + " ".join(f"{np.abs(w[k + '_intercept'] - SUBW[k + '_intercept']).max():.1e}" for k in SETS))
    w, means = fit_all(ALL, 4.0)
    print("centre diff", max(abs(means[f] - v) for f, v in zip(SUBW["task2_centre_names"], SUBW["task2_centre_values"])))
    # 3. pipeline with the uploaded weights vs ControlModel.predict on a sample of windows (kit history.prefix)
    cm = ControlModel(SUB)
    pred_sub = pipeline(SUBW, ALL)
    rng = np.random.default_rng(0); sample = sorted(rng.choice(len(ids), 40, replace=False))
    bad = 0; worst = 0.0; halves = {}
    for i in sample:
        m = str(MATCH[i]); man = json.loads((CODABENCH_DIR / m / "manifest.json").read_text())
        wd = {x["id"]: x for x in man["windows"]["task2"]}.get(ids[i]) or {x["id"]: x for x in man["windows"]["task1"]}[ids[i]]
        key = (m, wd["half"])
        if key not in halves:
            with np.load(CODABENCH_DIR / m / f"{wd['half']}.npz", allow_pickle=False) as zz:
                halves[key] = {k: zz[k] for k in zz.files}
        p = cm.predict(history.prefix(halves[key], wd["cutoff_index"]))[:, 0]
        diff = float(np.abs(p - pred_sub[i]).max()); worst = max(worst, diff); bad += diff > 1e-9
    print(f"pipeline vs ControlModel.predict: {bad} of {len(sample)} windows differ, max diff {worst:.2e}")
    res["insample_uploaded"] = bands(pred_sub, ALL)
    # 4. leave one match out; stages
    persist = np.repeat(C_NOW[:, None], 1000, axis=1)
    res["persistence"] = {"bands": bands(persist, ALL), "by_match": {m: float(np.mean(100 * np.abs(persist[MATCH == m] - HOME[MATCH == m]))) for m in hs.MATCHES}}
    for stage in ("ridge", "mix", "mix_shrink", "mix_pull", "all"):
        pred = np.zeros((len(ids), 1000))
        for m in hs.MATCHES:
            te = MATCH == m
            wf, _ = fit_all(~te, 4.0)
            pred[te] = pipeline(wf, te, stage, recentre=~te)
        b = bands(pred, ALL)
        res[stage] = {"bands": b, "mean_0_40": float(np.mean(b)),
                      "by_match": {m: float(np.mean(100 * np.abs(pred[MATCH == m] - HOME[MATCH == m]))) for m in hs.MATCHES}}
        if stage == "all":
            np.savez_compressed(OUT / "task2_lomo_final.npz", ids=np.array(ids), pred=pred.astype(np.float32))
        print(f"LOMO {stage:10s}", [round(x, 3) for x in b], round(float(np.mean(b)), 3), {m: round(v, 2) for m, v in res[stage]["by_match"].items()}, flush=True)
    # without effort in 10-40 s too (task2b / task2c without effort)
    sets_ne = {k: [n for n in v if n not in tf.T2_LOAD] for k, v in SETS.items()}
    pred = np.zeros((len(ids), 1000))
    for m in hs.MATCHES:
        te = MATCH == m
        wf, _ = fit_all(~te, 4.0, sets_ne)
        pred[te] = pipeline(wf, te, "all", recentre=~te)
    b = bands(pred, ALL); res["all_noeffort"] = {"bands": b, "mean_0_40": float(np.mean(b)),
        "by_match": {m: float(np.mean(100 * np.abs(pred[MATCH == m] - HOME[MATCH == m]))) for m in hs.MATCHES}}
    print("LOMO no effort", [round(x, 3) for x in b], round(float(np.mean(b)), 3))
    print("persistence", [round(x, 3) for x in res["persistence"]["bands"]], "in-sample uploaded", [round(x, 3) for x in res["insample_uploaded"]])
    (OUT / "t2_final.json").write_text(json.dumps(res, indent=1))
