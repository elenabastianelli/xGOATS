"""
[TASK 1 FEATURES, 11 Dec] Do the new variables improve macro F1? Same model and method as the final Task 1 model
(direct logistic regression, one per second, TT2 variables WITH load + 3 lagged variables, penalty C chosen on
log-loss inside the 5 training matches, each match left out once, kit scoring), each block of new variables added
on top. Macro F1 overall and in the four 10-s bands, switch MAE, match by match.
Run from the repository root after pipeline/build_task1_extra_features.py:  python experiments/task1_new_features.py
Results: outputs/phase7/task1_features.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline")); sys.path.insert(0, str(ROOT / "submission"))
import task1_initial_ideas as p2  # noqa: E402
import evaluation_harness as hs  # noqa: E402
import t1_extra_features as tx  # noqa: E402

LAGS = ["pressure_change_3s", "ball_progress_3s", "control_change_3s"]
X0 = np.column_stack([hs.col(p2.D, f) for f in hs.T1_VARS + LAGS])
E = [np.load(ROOT / "outputs" / "windows_t1extra" / f"{m}.npz") for m in p2.MATCHES]
assert all((e["ids"] == np.load(ROOT / "outputs" / "windows" / f"{m}.npz")["ids"]).all() for e, m in zip(E, p2.MATCHES))
XE = np.vstack([e["features"] for e in E]); NAMES = list(E[0]["names"])
block = lambda *bs: XE[:, [NAMES.index(n) for b in bs for n in tx.BLOCKS[b]]]
Y, P0, MATCH, MATCHES = p2.Y, p2.P0, p2.MATCH, p2.MATCHES
BANDS = [(0, 250), (250, 500), (500, 750), (750, 1000)]

VARIANTS = {
    "final model (now)": None,
    "+ A who reaches the ball first": ("A",),
    "+ B pass in flight": ("B",),
    "+ C counter-pressing": ("C",),
    "+ D free teammates": ("D",),
    "+ E shape (length, width, lines)": ("E",),
    "+ E2 PCA": ("E2",),
    "+ E + E2": ("E", "E2"),
    "+ F events": ("F",),
    "+ all (A-F)": ("A", "B", "C", "D", "E", "E2", "F"),
}


def scores(lab):
    r = {"f1": p2.f1(Y, lab), "bands": [p2.f1(Y[:, a:b], lab[:, a:b]) for a, b in BANDS], "switch_mae": p2.smae(Y, lab),
         "by_match": {m: p2.f1(Y[MATCH == m], lab[MATCH == m]) for m in MATCHES}}
    r["by_match_bands"] = {m: [p2.f1(Y[MATCH == m][:, a:b], lab[MATCH == m][:, a:b]) for a, b in BANDS] for m in MATCHES}
    return r


def line(name, r, ref):
    d = {m: r["by_match"][m] - ref["by_match"][m] for m in MATCHES}
    db = [r["bands"][k] - ref["bands"][k] for k in range(4)]
    print(f"{name:36s} F1 {r['f1']:.4f} ({r['f1'] - ref['f1']:+.4f}) | bands " + " ".join(f"{v:.3f}" for v in r["bands"])
          + " | Δ " + " ".join(f"{v:+.3f}" for v in db) + f" | MAE {r['switch_mae']:.2f} | better in {sum(v > 0 for v in d.values())}/6, "
          f"worst {min(d.values()):+.3f}", flush=True)


if __name__ == "__main__":
    pers = np.repeat(P0[:, None], 1000, axis=1).astype(np.int64)
    res = {"persistence": scores(pers)}
    probs = {}
    for name, bs in VARIANTS.items():
        p2.X = X0 if bs is None else np.column_stack([X0, block(*bs)])
        direct = p2.nested(p2.direct_fit, p2.direct_pred, lambda va, p: p2.logloss(p2.KEEP_MAJ[va], p), [0.01, 0.1, 1.0])
        Q = np.zeros((len(Y), 40)); picks = {}
        for t, (te, pr, g, inner) in direct.items():
            Q[te] = pr; picks[t] = g
        probs[name] = Q
        res[name] = scores(p2.rule_threshold(Q, P0, (0.5, 0.0))); res[name]["C"] = picks
        if name == "final model (now)":
            ref = res[name]; line("persistence", res["persistence"], ref)
        line(name, res[name], ref)
    for name in ("final model (now)", "+ all (A-F)"):
        r = scores(p2.rule_threshold(probs[name], P0, (0.40, 0.0))); res[name + ", threshold 0.40"] = r
        line(name + ", threshold 0.40", r, ref)
    out = ROOT / "outputs" / "phase7"; out.mkdir(parents=True, exist_ok=True)
    (out / "task1_features.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / "task1_probabilities.npz", **{k.replace(" ", "_"): v for k, v in probs.items()})
