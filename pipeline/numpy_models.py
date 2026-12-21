"""
Project plan, phase 1.4b: the models in NumPy only (no scikit-learn), for training AND prediction.

Same maths as the team's scikit-learn pipeline (SimpleImputer(median) -> StandardScaler -> model):
  prepare  : blanks filled with the median of the training rows, then (x - mean) / sd of the training rows
             (sd = 0 -> 1, as scikit-learn)
  ridge    : minimise ||Y - b0 - X B||^2 + alpha ||B||^2 (intercept not penalised), solved exactly
  logistic : minimise C * sum(log-loss) + 0.5 ||w||^2 (intercept not penalised) = scikit-learn's
             LogisticRegression(C=C) objective, solved with Newton's method
Every fitted number is kept in a plain dict of NumPy arrays, so it can be saved in the .npz weights and used by the
Codabench files with exactly the same code.
"""
import numpy as np


def fit_prepare(X):
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)            # a column with no values at all -> 0
    Xf = np.where(np.isnan(X), med, X)
    mean, sd = Xf.mean(axis=0), Xf.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return {"median": med, "mean": mean, "scale": sd}


def prepare(p, X):
    return (np.where(np.isnan(X), p["median"], X) - p["mean"]) / p["scale"]


def fit_ridge(X, Y, alpha):
    p = fit_prepare(X)
    Z = prepare(p, X)
    Y = np.asarray(Y, dtype=float)
    y_mean = Y.mean(axis=0)
    B = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (Y - y_mean))
    return {**p, "coef": B, "intercept": y_mean}


def predict_ridge(m, X):
    return prepare(m, X) @ m["coef"] + m["intercept"]


def fit_logistic(Z, y, C, iters=50, tol=1e-10):
    # Z already prepared; returns weights and intercept
    n, k = Z.shape
    A = np.column_stack([np.ones(n), Z])
    w = np.zeros(k + 1)
    pen = np.r_[0.0, np.ones(k)]                           # the intercept is not penalised
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(A @ w)))
        grad = C * A.T @ (p - y) + pen * w
        H = C * (A * (p * (1 - p))[:, None]).T @ A + np.diag(pen)
        step = np.linalg.solve(H, grad)
        w -= step
        if np.abs(step).max() < tol:
            break
    return {"coef": w[1:], "intercept": w[0]}


def predict_logistic(m, Z):
    return 1 / (1 + np.exp(-(Z @ m["coef"] + m["intercept"])))
