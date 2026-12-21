"""
[OVERFITTING CHECK, 11 Dec] Week 10 methods (Sport Analytics/Week 10 - Overfitting) applied to the final models.
No model is changed. NumPy only. Models:
  Task 1  "10 Dec model"      direct logistic, one per second, TT2 variables WITH load + 3 lags, one C (0.01)
          "v2 model"     the same + pass in flight (block B), penalty C per 10-s band (0.03 / 0.003 / 0.003 / 0.001)
  Task 2  "WITHOUT load"      Ridge on the change of the home share per second (TT2 step S4), alpha 100
          "WITH load"         the same + effort_home, effort_away (TT2 step S5, the version on GitHub)
Checks (each match left out once; training = the 5 matches the model was fitted on):
  A1  training vs validation score (validation = all 6 left-out matches pooled, as in every results table) (log-loss, macro F1, switch MAE for Task 1; control MAE for Task 2), mean ± sd
  A2  penalty curve from (almost) no penalty to very strong: training and validation score       (Week 10 ex. 1)
  A3  coefficients: largest |beta|, how many |beta| >= 0.1, same sign in all 6 rounds, related clues that cancel
      (+/-) in the unpenalized fit                                                                   (Week 10 ex. 1)
  A4  spectrum of the standardized clues: variance in the 1st direction, directions for 90 %, rank   (Week 10 ex. 2-3)
Run from the repository root after pipeline/build_task1_extra_features.py:  python experiments/overfitting_check.py
Results: outputs/overfitting/overfit_check.json (graphs: experiments/overfitting_figures.py)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline")); sys.path.insert(0, str(ROOT / "submission"))
import numpy_models as nm  # noqa: E402
import evaluation_harness as hs  # noqa: E402
import task1_initial_ideas as p2  # noqa: E402
from task1_new_features import X0, block  # noqa: E402

Y, P0, MATCH, MATCHES, KEEP, D = p2.Y, p2.P0, p2.MATCH, p2.MATCHES, p2.KEEP_MAJ, p2.D
SEC_BANDS = [range(0, 10), range(10, 20), range(20, 30), range(30, 40)]
LAGS = ["pressure_change_3s", "ball_progress_3s", "control_change_3s"]
T1_NAMES = hs.T1_VARS + LAGS
XB = np.column_stack([X0, block("B")])
XB_NAMES = T1_NAMES + ["ball_in_flight", "reach_margin_path", "flight_margin", "flight_lane_opp", "flight_receiver_dist"]
NO_PEN_C, NO_PEN_ALPHA = 1e4, 1e-6                     # "practically no penalty"
C_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0, NO_PEN_C]
ALPHA_GRID = [NO_PEN_ALPHA, 0.1, 1, 10, 100, 1000, 1e4, 1e5]


# ---------------------------------------------------------------- Task 1 helpers
def fit_t1(X, rows, Cs):
    """40 logistic regressions; Cs = one C per second."""
    p = nm.fit_prepare(X[rows]); Z = nm.prepare(p, X[rows])
    return p, [nm.fit_logistic(Z, KEEP[rows, b], Cs[b]) for b in range(40)]


def pred_t1(model, X, rows):
    p, ms = model
    Z = nm.prepare(p, X[rows])
    return np.column_stack([nm.predict_logistic(m, Z) for m in ms])


def t1_scores(X, rows, model, q=None):
    q = np.clip(pred_t1(model, X, rows) if q is None else q, 1e-9, 1 - 1e-9)
    lab = p2.rule_threshold(q, P0[rows], (0.5, 0.0))
    return {"logloss": float(-np.mean(KEEP[rows] * np.log(q) + (1 - KEEP[rows]) * np.log(1 - q))),
            "f1": p2.f1(Y[rows], lab), "switch_mae": p2.smae(Y[rows], lab)}


def per_second(c_by_band):
    return [c_by_band[k] for k in range(4) for _ in SEC_BANDS[k]]


T1_MODELS = {"10 Dec model": (X0, T1_NAMES, per_second([0.01] * 4)),
             "v2 model": (XB, XB_NAMES, per_second([0.03, 0.003, 0.003, 0.001]))}

# ---------------------------------------------------------------- Task 2 helpers
C_NOW = hs.col(D, "control_home_now")
T2_TARGET = D["task2_target"].reshape(-1, 40, 25).mean(axis=2) - C_NOW[:, None]
T2_BASE = ["control_now", "home_on_ball"] + [f"home_on_ball_x_{f}" for f in hs.SIGNED] + hs.DYNAMICS


def t2_design(train, with_load):
    s = np.where(D["p0"] == 1, 1.0, -1.0)
    cols, names = [], []
    if with_load:
        cols += [hs.col(D, "effort_home"), hs.col(D, "effort_away")]; names += ["effort_home", "effort_away"]
    cols += [C_NOW - 0.5, s]
    for f in hs.SIGNED:
        x = hs.col(D, f); cols.append(s * (x - float(np.nanmean(x[train]))))
    cols += [hs.col(D, f) for f in hs.DYNAMICS]
    return np.column_stack(cols), names + T2_BASE


def t2_err(model, X, rows):                              # absolute error per window, percentage points, 0-40 s
    pred = np.clip(C_NOW[rows][:, None] + nm.predict_ridge(model, X[rows]), 0, 1)
    return 100 * np.mean(np.abs(np.repeat(pred, 25, axis=1) - D["task2_target"][rows]), axis=1)


def t2_mae(model, X, rows):
    return float(np.mean(t2_err(model, X, rows)))


T2_MODELS = {"WITHOUT load": False, "WITH load": True}


def mean_sd(v):
    return {"mean": float(np.mean(v)), "sd": float(np.std(v)), "by_match": [float(x) for x in v]}


def cancelling_pairs(X, beta, names):
    """Related clues (|r| >= 0.7) with opposite-sign coefficients, both non-negligible (|beta| >= 0.1)."""
    Z = nm.prepare(nm.fit_prepare(X), X)
    R = np.corrcoef(Z, rowvar=False)
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if abs(R[i, j]) >= 0.7 and abs(beta[i]) >= 0.1 and abs(beta[j]) >= 0.1 and np.sign(beta[i]) != np.sign(beta[j] * np.sign(R[i, j])):
                out.append({"pair": [names[i], names[j]], "r": float(R[i, j]), "beta": [float(beta[i]), float(beta[j])]})
    return out


def spectrum(X):
    Z = nm.prepare(nm.fit_prepare(X), X)
    s = np.linalg.svd(Z, compute_uv=False)
    frac = s ** 2 / np.sum(s ** 2); cum = np.cumsum(frac)
    R = np.corrcoef(Z, rowvar=False)
    return {"n_clues": int(Z.shape[1]), "rank": int(np.linalg.matrix_rank(Z)), "first_direction": float(frac[0]),
            "directions_for_90pct": int(np.argmax(cum >= 0.90) + 1), "variance_fractions": [float(x) for x in frac],
            "pairs_r_above_0.9": int(((np.abs(R) >= 0.9).sum() - Z.shape[1]) // 2)}


if __name__ == "__main__":
    res = {"task1": {}, "task2": {}}
    # ======================================================= TASK 1
    for name, (X, names, Cs) in T1_MODELS.items():
        r = {}
        # A1 + A3: the model as chosen, fitted on 5 matches, scored on those 5 (training) and on the 6th (validation)
        tr_s, va_s, mean_coef, Q = [], [], [], np.zeros((len(Y), 40))
        for test in MATCHES:
            tr, te = MATCH != test, MATCH == test
            m = fit_t1(X, tr, Cs)
            tr_s.append(t1_scores(X, tr, m)); va_s.append(t1_scores(X, te, m)); Q[te] = pred_t1(m, X, te)
            mean_coef.append(np.mean([b["coef"] for b in m[1]], axis=0))         # average weight over the 40 seconds
        pooled = t1_scores(X, np.ones(len(Y), bool), None, Q)                     # all 6 left-out matches together
        r["A1"] = {k: {"training": mean_sd([s[k] for s in tr_s]), "validation_pooled": pooled[k],
                       "validation_by_match": mean_sd([s[k] for s in va_s])} for k in ("logloss", "f1", "switch_mae")}
        mc = np.array(mean_coef)                                                    # 6 rounds x clues
        full = fit_t1(X, np.ones(len(Y), bool), Cs)
        allc = np.array([b["coef"] for b in full[1]])                               # 40 seconds x clues
        nopen = fit_t1(X, np.ones(len(Y), bool), [NO_PEN_C] * 40)
        nopen_c = np.array([b["coef"] for b in nopen[1]])
        r["A3"] = {"chosen_penalty": {"largest_abs_beta": float(np.abs(allc).max()),
                                      "clues_with_mean_abs_beta_ge_0.1": int((np.abs(allc).mean(axis=0) >= 0.1).sum()),
                                      "clues_same_sign_all_6_rounds": int((np.abs(np.sign(mc).sum(axis=0)) == 6).sum()),
                                      "clues_changing_sign": [names[j] for j in range(len(names)) if abs(np.sign(mc[:, j]).sum()) < 6],
                                      "mean_beta_by_clue": dict(zip(names, map(float, allc.mean(axis=0)))),
                                      "beta_by_round": {n: [float(x) for x in mc[:, j]] for j, n in enumerate(names)}},
                   "no_penalty": {"largest_abs_beta": float(np.abs(nopen_c).max()),
                                  "largest_by_clue": dict(sorted(zip(names, map(float, np.abs(nopen_c).max(axis=0))), key=lambda kv: -kv[1])[:5]),
                                  "cancelling_pairs": cancelling_pairs(X, nopen_c.mean(axis=0), names)},
                   "n_clues": len(names)}
        # A2: one C for all 40 seconds, from (almost) no penalty to very strong
        curve = []
        for C in C_GRID:
            tr_s, Q = [], np.zeros((len(Y), 40))
            for test in MATCHES:
                tr, te = MATCH != test, MATCH == test
                m = fit_t1(X, tr, [C] * 40)
                tr_s.append(t1_scores(X, tr, m)); Q[te] = pred_t1(m, X, te)
            va = t1_scores(X, np.ones(len(Y), bool), None, Q)
            curve.append({"C": C, **{f"training_{k}": float(np.mean([s[k] for s in tr_s])) for k in ("logloss", "f1", "switch_mae")},
                          **{f"validation_{k}": va[k] for k in ("logloss", "f1", "switch_mae")}})
            print(f"task 1 {name} C={C:g}: log-loss train {curve[-1]['training_logloss']:.4f} val {curve[-1]['validation_logloss']:.4f}"
                  f" | F1 val {curve[-1]['validation_f1']:.3f} | MAE val {curve[-1]['validation_switch_mae']:.2f}", flush=True)
        r["A2"] = curve
        r["A4"] = spectrum(X)
        res["task1"][name] = r
        a1 = r["A1"]
        print(f"TASK 1 {name}: A1 log-loss train {a1['logloss']['training']['mean']:.4f} val {a1['logloss']['validation_pooled']:.4f}"
              f" (by match sd ±{a1['logloss']['validation_by_match']['sd']:.4f}); F1 train {a1['f1']['training']['mean']:.3f} val {a1['f1']['validation_pooled']:.3f};"
              f" MAE train {a1['switch_mae']['training']['mean']:.2f} val {a1['switch_mae']['validation_pooled']:.2f}", flush=True)
        print(f"   A3 {json.dumps({k: v for k, v in r['A3']['chosen_penalty'].items() if k not in ('mean_beta_by_clue', 'beta_by_round')})}")
        print(f"   A3 no penalty: largest |beta| {r['A3']['no_penalty']['largest_abs_beta']:.1f}; top {r['A3']['no_penalty']['largest_by_clue']};"
              f" cancelling pairs {r['A3']['no_penalty']['cancelling_pairs']}")
        print(f"   A4 {json.dumps({k: v for k, v in r['A4'].items() if k != 'variance_fractions'})}", flush=True)

    # ======================================================= TASK 2
    for name, with_load in T2_MODELS.items():
        r = {}
        tr_s, va_s, coefs, E = [], [], [], np.zeros(len(Y))
        for test in MATCHES:
            tr, te = MATCH != test, MATCH == test
            X, names = t2_design(tr, with_load)
            m = nm.fit_ridge(X[tr], T2_TARGET[tr], 100)
            tr_s.append(t2_mae(m, X, tr)); E[te] = t2_err(m, X, te); va_s.append(float(E[te].mean()))
            coefs.append(100 * m["coef"].mean(axis=1))                             # pp per sd, average over 40 s
        r["A1"] = {"control_mae_pp": {"training": mean_sd(tr_s), "validation_pooled": float(E.mean()),
                                      "validation_by_match": mean_sd(va_s)}}
        mc = np.array(coefs)
        Xall, names = t2_design(np.ones(len(Y), bool), with_load)
        m_np = nm.fit_ridge(Xall, T2_TARGET, NO_PEN_ALPHA)
        m_ch = nm.fit_ridge(Xall, T2_TARGET, 100)
        r["A3"] = {"chosen_penalty": {"largest_abs_beta_pp": float(100 * np.abs(m_ch["coef"]).max()),
                                      "clues_same_sign_all_6_rounds": int((np.abs(np.sign(mc).sum(axis=0)) == 6).sum()),
                                      "clues_changing_sign": [names[j] for j in range(len(names)) if abs(np.sign(mc[:, j]).sum()) < 6],
                                      "mean_beta_pp_by_clue": dict(zip(names, map(float, 100 * m_ch["coef"].mean(axis=1)))),
                                      "beta_by_round": {n: [float(x) for x in mc[:, j]] for j, n in enumerate(names)}},
                   "no_penalty": {"largest_abs_beta_pp": float(100 * np.abs(m_np["coef"]).max())},
                   "n_clues": len(names)}
        curve = []
        for a in ALPHA_GRID:
            tr_s2, E2 = [], np.zeros(len(Y))
            for test in MATCHES:
                tr, te = MATCH != test, MATCH == test
                X, _ = t2_design(tr, with_load)
                m = nm.fit_ridge(X[tr], T2_TARGET[tr], a)
                tr_s2.append(t2_mae(m, X, tr)); E2[te] = t2_err(m, X, te)
            curve.append({"alpha": a, "training_mae": float(np.mean(tr_s2)), "validation_mae": float(E2.mean())})
        r["A2"] = curve
        r["A4"] = spectrum(Xall)
        res["task2"][name] = r
        print(f"TASK 2 {name}: A1 MAE train {np.mean(tr_s):.2f} val {E.mean():.2f} (by match sd ±{np.std(va_s):.2f})")
        print("   A2 " + " | ".join(f"alpha {c['alpha']:g}: {c['training_mae']:.2f}/{c['validation_mae']:.2f}" for c in curve))
        print(f"   A3 largest |beta| {r['A3']['chosen_penalty']['largest_abs_beta_pp']:.2f} pp (no penalty {r['A3']['no_penalty']['largest_abs_beta_pp']:.2f});"
              f" same sign {r['A3']['chosen_penalty']['clues_same_sign_all_6_rounds']}/{len(names)}; changing {r['A3']['chosen_penalty']['clues_changing_sign']}")
        print(f"   A4 {json.dumps({k: v for k, v in r['A4'].items() if k != 'variance_fractions'})}", flush=True)
    out = ROOT / "outputs" / "overfitting"; out.mkdir(parents=True, exist_ok=True)
    (out / "overfit_check.json").write_text(json.dumps(res, indent=1))
    print("saved", out / "overfit_check.json")
