"""
[PHASE 9, 13 Dec] Task 1: Elena's 37 football variables ONE AT A TIME (Elena asked to see each one, to choose what to
keep). For each variable: the official model (load | 6 principal components of the 24 | role) + that variable alone as
one more standardised column, no PCA. Penalty C chosen inside the training matches, each match left out once, kit
scoring (same machinery as phase9_task1_football_pca.py).

Controls: 3 FAKE variables (random numbers, fixed seeds). A real variable that does not beat them adds nothing.

Also, descriptive, all 1,839 windows: how often the variable is not at its usual value; its AUC on its own for "the
team on the ball loses it within 5 s" and in how many matches it points the same way; its strongest correlation with
a variable of the official model.
Part 2, the honest test of "keep the best one": in each fold the variable is CHOSEN on the 5 training matches only
(each training match left out in turn, mean single-match F1; added only if it beats the official model there), then
scored on the left-out match. If choosing helps, this beats the official model on the left-out matches.
Run from final_team_tech/ (after harness/build_football_features.py):  python harness/phase9_task1_football_one_by_one.py
Output: outputs/phase9/task1_football_one_by_one.json
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
import phase9_task1_football_pca as fp  # noqa: E402

hs, tt, ts = fp.hs, fp.tt, fp.ts
FAKE = np.column_stack([np.random.default_rng(s).normal(size=len(fp.MATCH)) for s in (1, 2, 3)])
CANDIDATES = fp.NEW_NAMES + ["FAKE_1", "FAKE_2", "FAKE_3"]
X_ALL = np.hstack([fp.NEW, FAKE])
for j, name in enumerate(CANDIDATES):            # top level: the worker processes (spawn) rebuild the same variants
    fp.BLOCKS[f"one_{j}"] = X_ALL[:, [j]]
    fp.VARIANTS[f"+{name}"] = [("load", [None]), ("rest", [6]), (f"one_{j}", [None]), ("role", [None])]
OFFICIAL_NAMES = ts.LOAD + ts.REST + ts.ROLE
OFFICIAL_X = np.hstack([tt.RAW["load"], tt.RAW["rest"], tt.RAW["role"]])


def evaluate(args):
    """Official + one variable, trained without `test` and without `inner`, scored on `inner` (part 2)."""
    name, test, inner = args
    tr, te = (fp.MATCH != test) & (fp.MATCH != inner), fp.MATCH == inner
    (spec, C), _ = fp.choose(tr, name)
    Q = fp.predict_q(*fp.fit_q(tr, spec, C), te)
    wb = tt.fit_part_b(tr, {})
    N = np.array([ts.n_changes(t, wb) for t in tt.TEMPO[te]])
    lab = ts.frame_labels(ts.decode(Q, N), fp.P0[te])
    return name, test, inner, fp.f1(fp.D["task1_target"][te], lab)


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 and a[ok].std() and b[ok].std() else 0.0


if __name__ == "__main__":
    names = ["official"] + [f"+{n}" for n in CANDIDATES]
    with Pool(12) as pool:
        res = pool.map(fp.outer, [(n, m) for n in names for m in hs.MATCHES])
    Y, MATCH = fp.D["task1_target"], fp.MATCH
    single = {}
    for name in names:
        lab = np.zeros((len(MATCH), 1000), np.int64)
        for n_, m, l, *_ in res:
            if n_ == name:
                lab[MATCH == m] = l
        single[name] = {m: fp.f1(Y[MATCH == m], lab[MATCH == m]) for m in hs.MATCHES}
    off = single["official"]; off_mean = float(np.mean(list(off.values())))
    out = {"official": {"single": off, "single_mean": off_mean}, "variables": {}}
    for j, name in enumerate(CANDIDATES):
        x, s = X_ALL[:, j], single[f"+{name}"]
        vals, cnt = np.unique(x, return_counts=True)
        a = fp.auc(fp.LOST5, x)
        per = [fp.auc(fp.LOST5[MATCH == m], x[MATCH == m]) for m in hs.MATCHES]
        cs = [corr(x, OFFICIAL_X[:, k]) for k in range(OFFICIAL_X.shape[1])]
        k = int(np.argmax(np.abs(cs)))
        out["variables"][name] = {
            "active_share": float(1 - cnt.max() / len(x)), "auc_5s": float(a),
            "same_direction": int(sum((p - 0.5) * (a - 0.5) > 0 for p in per)),
            "max_corr_official": [OFFICIAL_NAMES[k], round(cs[k], 2)],
            "single": s, "single_mean": float(np.mean(list(s.values()))),
            "delta": float(np.mean(list(s.values())) - off_mean),
            "better_in": int(sum(s[m] > off[m] for m in hs.MATCHES))}
    # part 2: choose on the training matches, score on the left-out one
    inner_jobs = [(n, t, m) for n in names for t in hs.MATCHES for m in hs.MATCHES if m != t]
    with Pool(12) as pool:
        inner = pool.map(evaluate, inner_jobs)
    nested = {}
    for t in hs.MATCHES:
        score = {n: np.mean([f for n_, t_, m, f in inner if n_ == n and t_ == t]) for n in names}
        best = max(names, key=score.get)
        nested[t] = {"chosen": best, "inner_gain": float(score[best] - score["official"]),
                     "f1": single[best][t], "official": off[t]}
    out["nested"] = nested
    (ROOT / "outputs" / "phase9" / "task1_football_one_by_one.json").write_text(json.dumps(out, indent=1))
    print(f"official: mean single-match F1 {off_mean:.4f}, J03WPY {off['J03WPY']:.3f}")
    print(f"{'variable':24s} {'active':>6s} {'AUC5s':>6s} {'dir':>4s} {'closest official (r)':>32s} "
          f"{'mean F1':>8s} {'delta':>7s} {'better':>6s} {'PY':>6s}")
    for name, v in sorted(out["variables"].items(), key=lambda kv: -kv[1]["delta"]):
        print(f"{name:24s} {v['active_share']:6.2f} {v['auc_5s']:6.3f} {v['same_direction']:3d}/6 "
              f"{v['max_corr_official'][0]:>26s} ({v['max_corr_official'][1]:+.2f}) {v['single_mean']:8.4f} "
              f"{v['delta']:+7.4f} {v['better_in']:4d}/6 {v['single']['J03WPY']:6.3f}")
    print("\nPart 2, chosen on the 5 training matches, scored on the left-out one:")
    for t, v in nested.items():
        print(f"  {t}: chosen {v['chosen']:24s} (gain on training {v['inner_gain']:+.4f})  F1 {v['f1']:.3f} vs official "
              f"{v['official']:.3f}")
    print(f"  mean single-match F1: {np.mean([v['f1'] for v in nested.values()]):.4f} vs official {off_mean:.4f}, "
          f"better in {sum(v['f1'] > v['official'] for v in nested.values())}/6")
    lp = out["variables"]["long_pass_share_P"]["single"]
    print("long_pass_share_P by match (delta):", {m[-2:]: round(lp[m] - off[m], 3) for m in hs.MATCHES})
