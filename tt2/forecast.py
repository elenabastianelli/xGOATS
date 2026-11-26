"""
Team Tech 2, possession task, level B: who has the ball in each frame of the next 40 s (Codabench Task 1 format).

Windows: one cutoff every 5 s of play (config). Target: the DFL BallPossession of the 1,000 frames after the cutoff
(1 = Home, 2 = Away; dead-ball frames included, as in the Codabench labels).
Metrics (Codabench): macro F1 over frames (pooled) and the mean absolute error of the number of switches.

Models:
- baselines: persistence (no switch), mean number of switches (the TT2 example), multi-output ridge on 1-s blocks
  (an approximation of the staff baseline, which is in the Codabench starting kit);
- discrete-time hazard: a logistic regression gives, for each 1-s block, the probability of a switch in that
  block from the state at the cutoff; switches are placed where the expected count passes 0.5, 1.5, ...
  Features are added in steps (state -> + ball & pressure -> + control & context -> + load).

Run from the repository root:   python tt2/forecast.py      (or cell by cell in VS Code)
Outputs: CSV tables in outputs/tt2/ and the coefficients of the final model (NumPy .npz).
"""

# %% setup
import sys
from pathlib import Path

try:
    _ROOT = Path(__file__).resolve().parent.parent
except NameError:                                          # cell by cell: the working folder is tt2/ or the root
    _ROOT = Path.cwd() if (Path.cwd() / "tt2").is_dir() else Path.cwd().parent
sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

from tt2 import config as cfg, data, features, models

FOLD = "half" if cfg.QUICK else "match"                    # quick run: one match, train on one half, test on the other
N_BLOCKS = cfg.HORIZON // cfg.BLOCK

# %% windows (cached in cache/tt2_windows_<match>.parquet and .npy)
parts = [features.windows_for(match) for match in cfg.MATCHES_RUN]
W = pd.concat([p[0] for p in parts], ignore_index=True)
Y = np.vstack([p[1] for p in parts])
S = models.block_switches(W["poss0"].to_numpy(), Y)       # (windows, 40): a switch in the block or not
folds = sorted(W[FOLD].unique())
print(f"windows: {len(W)}, mean switches per window: {models.switch_counts(Y).mean():.2f}, "
      f"blocks with a switch: {S.mean():.1%}")

records, pooled = [], {}


def record(name, fold, mask, y_pred, **extra):
    records.append({"model": name, "fold": fold, "windows": int(mask.sum()),
                    "macro_f1": models.macro_f1(Y[mask], y_pred), "switch_mae": models.switch_mae(Y[mask], y_pred),
                    **extra})
    pooled.setdefault(name, []).append((np.flatnonzero(mask), y_pred))


# %% baselines
full_feats = features.ladder_features(features.FORECAST_GROUPS, features.FORECAST_LADDER[-1][1])
for test in folds:
    te = (W[FOLD] == test).to_numpy()
    tr = ~te
    p0 = W.loc[te, "poss0"].to_numpy()
    record("persistence", test, te, models.persistence(p0))
    record("mean switches", test, te, models.mean_switches(p0, models.switch_counts(Y[tr]).mean()))
    ridge = models.ridge_blocks_fit(W[tr], Y[tr], full_feats)
    record("ridge on 1-s blocks (staff-like)", test, te, models.ridge_blocks_predict(ridge, W.loc[te, full_feats]))


# %% discrete-time hazard, nested leave-one-match-out (C chosen on the block log loss)
def fit_hazard(kind, c_value, mask, feats):
    return models.fit(kind, c_value, models.block_design(W.loc[mask], feats), S[mask].ravel())


def hazard_probs(model, mask, feats):
    return models.predict(model, models.block_design(W.loc[mask], feats)).reshape(-1, N_BLOCKS)


final_C = {}
for label, groups in features.FORECAST_LADDER:
    feats = features.ladder_features(features.FORECAST_GROUPS, groups)
    for kind in cfg.FORECAST_MODELS:
        name = f"hazard: {label} | {kind}"
        chosen = []
        for test in folds:
            pool = [f for f in folds if f != test]
            grid = models.c_grid(kind)
            best = grid[len(grid) // 2]
            if len(grid) > 1 and len(pool) >= 2:
                score = {}
                for c_value in grid:
                    losses = []
                    for val in pool:
                        trm = W[FOLD].isin([f for f in pool if f != val]).to_numpy()
                        vam = (W[FOLD] == val).to_numpy()
                        model = fit_hazard(kind, c_value, trm, feats)
                        losses.append(models.log_loss(S[vam].ravel(), hazard_probs(model, vam, feats).ravel()))
                    score[c_value] = np.mean(losses)
                best = min(score, key=score.get)
            trm, tem = W[FOLD].isin(pool).to_numpy(), (W[FOLD] == test).to_numpy()
            model = fit_hazard(kind, best, trm, feats)
            pb = hazard_probs(model, tem, feats)
            record(name, test, tem, models.labels_from_hazard(pb, W.loc[tem, "poss0"].to_numpy()),
                   block_log_loss=models.log_loss(S[tem].ravel(), pb.ravel()), C=best)
            chosen.append(best)
        final_C[(label, kind)] = chosen
        print(f"{name:45s} done")

# %% results: mean ± sd over the test matches, and pooled over all test windows (as Codabench pools frames)
R = pd.DataFrame(records)
data.save_table(R.round(4), "forecastB_results_by_test_match")
rows = []
for name, d in R.groupby("model", sort=False):
    idx = np.concatenate([i for i, _ in pooled[name]])
    yp = np.vstack([y for _, y in pooled[name]])
    rows.append({**models.summarise(d, name), "pooled_macro_f1": models.macro_f1(Y[idx], yp),
                 "pooled_switch_mae": models.switch_mae(Y[idx], yp),
                 **({"block_log_loss_mean": d["block_log_loss"].mean()} if "block_log_loss" in d else {})})
data.save_table(pd.DataFrame(rows).round(4), "forecastB_results")

# %% final model on all matches, exported for NumPy (what a Codabench ForecastModel would load)
label, groups = features.FORECAST_LADDER[-1]
kind = "ridge" if "ridge" in cfg.FORECAST_MODELS else cfg.FORECAST_MODELS[0]
feats = features.ladder_features(features.FORECAST_GROUPS, groups)
c_modes = pd.Series(final_C.get((label, kind), []), dtype=float).dropna().mode()   # most frequent C over the folds
c_final = float(c_modes.iloc[0]) if len(c_modes) else None
model = fit_hazard(kind, c_final, np.ones(len(W), dtype=bool), feats)
imputer, scaler, clf = model[0], model[1], model[2]
design_names = list(models.block_design(W.iloc[:1], feats).columns)
np.savez(cfg.OUT_DIR / "forecastB_final_model.npz", features=np.array(feats), design=np.array(design_names),
         median=imputer.statistics_, mean=scaler.mean_, scale=scaler.scale_, coef=clf.coef_[0],
         intercept=clf.intercept_, threshold=cfg.SWITCH_THRESHOLD)
print(f"saved {cfg.OUT_DIR / 'forecastB_final_model.npz'} ({label} | {kind}, C = {c_final})")
# Prediction with NumPy only: x -> fill NaN with `median` -> (x − mean) / scale -> p = 1 / (1 + exp(−(x·coef + b)))
# for each of the 40 blocks, then models.labels_from_hazard. The features must be computed from the Codabench
# dictionary: see NEXT_STEPS.md.
