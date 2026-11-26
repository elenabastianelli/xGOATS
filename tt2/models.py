"""
Team Tech 2: models, validation and metrics.

Models (all linear, so a trained model is a vector of coefficients that NumPy alone can apply on Codabench):
- "constant": the training rate (baseline);
- "none":       logistic regression practically without penalty (the logistic counterpart of OLS);
- "ridge":      L2 penalty (shrinks all coefficients towards 0);
- "lasso":      L1 penalty (sets some coefficients exactly to 0: feature selection);
- "elasticnet": L1 + L2 mix (L1_RATIO in config).
Missing values are replaced by the training median and every feature is standardised before the fit, so the
penalty does not depend on the units.

Validation: nested leave-one-match-out. Each match is the test match once. Within the other five, the
regularisation strength is chosen by rotating the validation match (four for training, one for validation),
then the model is refitted on the five and evaluated once on the test match.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as cfg

# ============================================================== metrics

def log_loss(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p):
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def auc(y, p):
    # Probability that a random positive gets a higher score than a random negative (Mann–Whitney)
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def calibration_table(y, p, bins=10):
    q = pd.qcut(pd.Series(p), bins, duplicates="drop")
    return pd.DataFrame({"p": p, "y": y}).groupby(q.to_numpy(), observed=True).agg(
        mean_predicted=("p", "mean"), observed_rate=("y", "mean"), n=("y", "size")).reset_index(drop=True)


def macro_f1(y_true, y_pred):
    # Codabench Task 1: F1 of Home (1) and Away (2) from counts pooled over all frames, then their mean
    y_true, y_pred = np.ravel(y_true), np.ravel(y_pred)
    scores = []
    for c in (1, 2):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        scores.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
    return float(np.mean(scores))


def switch_counts(labels):
    # Codabench Task 1: label changes inside each 1,000-frame sequence (not counting the change at the cutoff)
    labels = np.atleast_2d(labels)
    return (labels[:, 1:] != labels[:, :-1]).sum(axis=1)


def switch_mae(y_true, y_pred):
    return float(np.mean(np.abs(switch_counts(y_pred) - switch_counts(y_true))))


# ============================================================== models

class ConstantModel:
    def fit(self, X, y):
        self.rate_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        p = np.full(len(X), self.rate_)
        return np.column_stack([1 - p, p])


def make_model(kind, c_value=1.0):
    if kind == "constant":
        return ConstantModel()
    if kind == "none":
        clf = LogisticRegression(C=1e6, max_iter=5000)
    elif kind == "ridge":
        clf = LogisticRegression(C=c_value, max_iter=5000)
    elif kind == "lasso":
        clf = LogisticRegression(penalty="l1", solver="saga", C=c_value, max_iter=5000, random_state=cfg.SEED)
    elif kind == "elasticnet":
        clf = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=cfg.L1_RATIO, C=c_value,
                                 max_iter=5000, random_state=cfg.SEED)
    else:
        raise ValueError(kind)
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), clf)


def fit(kind, c_value, X, y):
    model = make_model(kind, c_value)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)       # newer scikit-learn versions rename `penalty`
        model.fit(X, np.asarray(y))
    return model


def predict(model, X):
    return model.predict_proba(X)[:, 1]


def coefficients(model, names):
    # Standardised coefficients (one standard deviation of the feature), comparable across features
    if isinstance(model, ConstantModel):
        return {}
    return dict(zip(names, model[-1].coef_[0]))


def c_grid(kind):
    return cfg.C_GRID if kind in ("ridge", "lasso", "elasticnet") else [None]


# ============================================================== nested leave-one-group-out

def nested_lomo(df, features, kind, target, fold_col="match"):
    """
    Returns (predictions, chosen C per test fold, coefficients per test fold).
    With only two folds (quick run, folds = halves) there is no inner rotation: the middle C of the grid is used.
    """
    folds = sorted(df[fold_col].unique())
    preds, chosen, coefs = [], [], []
    for test in folds:
        pool = [f for f in folds if f != test]
        grid = c_grid(kind)
        best = grid[len(grid) // 2]
        if len(grid) > 1 and len(pool) >= 2:
            score = {}
            for c_value in grid:
                losses = []
                for val in pool:
                    tr = df[df[fold_col].isin([f for f in pool if f != val])]
                    va = df[df[fold_col] == val]
                    model = fit(kind, c_value, tr[features], tr[target])
                    losses.append(log_loss(va[target], predict(model, va[features])))
                score[c_value] = np.mean(losses)
            best = min(score, key=score.get)
        tr, te = df[df[fold_col].isin(pool)], df[df[fold_col] == test]
        model = fit(kind, best, tr[features], tr[target])
        preds.append(pd.DataFrame({"fold": test, "y": te[target].to_numpy(), "p": predict(model, te[features])},
                                  index=te.index))
        chosen.append({"fold": test, "C": best})
        coefs.append({"fold": test, **coefficients(model, features)})
    return pd.concat(preds), pd.DataFrame(chosen), pd.DataFrame(coefs)


def fold_scores(pred, base_pred):
    # Per test fold: log loss, Brier, Brier skill score against the constant baseline, AUC
    rows = []
    for fold, d in pred.groupby("fold"):
        b = base_pred[base_pred["fold"] == fold]
        rows.append({"fold": fold, "n": len(d), "log_loss": log_loss(d["y"], d["p"]), "brier": brier(d["y"], d["p"]),
                     "bss": 1 - brier(d["y"], d["p"]) / brier(b["y"], b["p"]), "auc": auc(d["y"], d["p"])})
    return pd.DataFrame(rows)


def summarise(scores, label):
    # mean ± standard deviation over the test folds
    out = {"model": label}
    for c in ("log_loss", "brier", "bss", "auc", "macro_f1", "switch_mae"):
        if c in scores:
            out[f"{c}_mean"] = scores[c].mean()
            out[f"{c}_sd"] = scores[c].std(ddof=1) if len(scores) > 1 else np.nan
    return out


# ============================================================== level B helpers

BANDS = [(1, 2), (3, 5), (6, 10), (11, 20), (21, 40)]               # seconds after the cutoff


def block_design(windows, features):
    # One row per window and 1-s block: the cutoff features, the same features × "first EARLY_BLOCKS seconds"
    # (their effect may fade with the horizon), and indicators of the horizon band
    n_blocks = cfg.HORIZON // cfg.BLOCK
    k = np.tile(np.arange(1, n_blocks + 1), len(windows))
    X = pd.DataFrame(np.repeat(windows[features].to_numpy(dtype=float), n_blocks, axis=0), columns=features)
    early = (k <= cfg.EARLY_BLOCKS).astype(float)
    for f in features:
        X[f"{f}_x_early"] = X[f] * early
    for lo, hi in BANDS[1:]:
        X[f"band_{lo}_{hi}s"] = ((k >= lo) & (k <= hi)).astype(float)
    return X


def block_switches(poss0, labels):
    # 1 if possession changes at least once in a block (including the change from the cutoff to the first frame)
    prev = np.column_stack([poss0, labels[:, :-1]])
    change = labels != prev
    return change.reshape(len(labels), -1, cfg.BLOCK).any(axis=2).astype(int)


def labels_from_hazard(p_blocks, poss0, threshold=cfg.SWITCH_THRESHOLD):
    # Expected switches up to block k = cumulative sum of the block probabilities. A switch is placed in the middle
    # of the block where the expected count passes threshold, threshold + 1, ...
    out = np.empty((len(p_blocks), cfg.HORIZON), dtype=np.int8)
    expected = np.cumsum(p_blocks, axis=1)
    for i in range(len(p_blocks)):
        y = np.full(cfg.HORIZON, poss0[i], dtype=np.int8)
        n_switch = int(np.floor(expected[i, -1] - threshold)) + 1 if expected[i, -1] >= threshold else 0
        last = -1
        for s in range(n_switch):
            b = int(np.argmax(expected[i] >= threshold + s))
            frame = max(b * cfg.BLOCK + cfg.BLOCK // 2, last + 1)
            if frame >= cfg.HORIZON:
                break
            y[frame:] = 3 - y[frame:]                                   # 1 <-> 2
            last = frame
        out[i] = y
    return out


def persistence(poss0):
    # Baseline: the team on the ball at the cutoff keeps it for 40 s
    return np.repeat(np.asarray(poss0, dtype=np.int8)[:, None], cfg.HORIZON, axis=1)


def mean_switches(poss0, n_switches):
    # Baseline of the TT2 text ("average switches in a window"): the training mean, rounded, spread evenly
    out = persistence(poss0)
    n = int(round(n_switches))
    for s in range(1, n + 1):
        frame = int(cfg.HORIZON * s / (n + 1))
        out[:, frame:] = 3 - out[:, frame:]
    return out


def ridge_blocks_fit(windows, labels, features, alpha=1.0):
    # Approximation of the staff baseline (the real one is in the Codabench starting kit): multi-output ridge that
    # predicts the Home fraction of each 1-s block, thresholded at 0.5
    target = (labels == 1).reshape(len(labels), -1, cfg.BLOCK).mean(axis=2)
    model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                          Ridge(alpha=alpha))
    return model.fit(windows[features], target)


def ridge_blocks_predict(model, windows):
    home = model.predict(windows) >= 0.5
    return np.repeat(np.where(home, 1, 2).astype(np.int8), cfg.BLOCK, axis=1)
