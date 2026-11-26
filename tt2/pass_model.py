"""
Team Tech 2, possession task, level A: probability that a pass is unsuccessful (it does not reach a teammate).

Unit: every DFL Play (Pass or Cross), set pieces included. Target: Evaluation == "unsuccessful".
Comparison on two axes, with nested leave-one-match-out (see models.py):
- features, added in steps: constant -> events + location -> + tracking -> + history -> + load
  (the last step answers the TT2 question "does physical load add anything?");
- model: no penalty (logistic counterpart of OLS), Ridge (L2), Lasso (L1), Elastic Net.

Run from the repository root:   python tt2/pass_model.py      (or cell by cell in VS Code)
The first run builds the pass features of each match (a few minutes per match) and caches them in cache/.
Outputs: CSV tables and figures in outputs/tt2/.
"""

# %% setup
import sys
from pathlib import Path

try:
    _ROOT = Path(__file__).resolve().parent.parent
except NameError:                                          # cell by cell: the working folder is tt2/ or the root
    _ROOT = Path.cwd() if (Path.cwd() / "tt2").is_dir() else Path.cwd().parent
sys.path.insert(0, str(_ROOT))

import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")                                  # run as a script: figures are only saved
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tt2 import config as cfg, data, features, models

RUN_GROUP_IMPORTANCE = True                                # drop-one-group comparison (7 more model runs)
FOLD = "half" if cfg.QUICK else "match"                    # quick run: one match, train on one half, test on the other

# %% pass features (cached in cache/tt2_pass_features_<match>.parquet)
P = pd.concat([features.passes_for(match) for match in cfg.MATCHES_RUN], ignore_index=True)
print(f"passes with features: {len(P)}, unsuccessful: {P['failed'].mean():.1%}")
missing = P[features.ALL_PASS_FEATURES].isna().mean().sort_values(ascending=False)
data.save_table(missing[missing > 0].rename("share missing").to_frame().round(3), "passA_missing_features", index=True)

# %% intended receiver vs the DFL recipient (successful passes only: there the DFL recipient is the true receiver)
ok = P["receiver_matches_dfl"].notna()
acc = P[ok].groupby("restart")["receiver_matches_dfl"].agg(passes="size", accuracy="mean")
acc.loc["all passes"] = [int(ok.sum()), P.loc[ok, "receiver_matches_dfl"].mean()]
data.save_table(acc.round(3), "passA_receiver_accuracy", index=True)
# Anzer & Bauer report 93% on successful passes with their full model.

# %% features x regularisation, nested leave-one-match-out
base_pred, _, _ = models.nested_lomo(P, [], "constant", "failed", FOLD)
summary = [models.summarise(models.fold_scores(base_pred, base_pred), "constant")]
fold_tables, coefs, preds = [models.fold_scores(base_pred, base_pred).assign(features="constant", model="constant")], {}, {}
for label, groups in features.PASS_LADDER[1:]:
    feats = features.ladder_features(features.PASS_GROUPS, groups)
    for kind in cfg.PASS_MODELS:
        pred, chosen, coef = models.nested_lomo(P, feats, kind, "failed", FOLD)
        scores = models.fold_scores(pred, base_pred)
        summary.append({**models.summarise(scores, f"{label} | {kind}"),
                        "C chosen": ", ".join(str(c) for c in chosen["C"])})
        fold_tables.append(scores.assign(features=label, model=kind))
        coefs[(label, kind)], preds[(label, kind)] = coef, pred
        print(f"{label:22s} {kind:11s} log loss {scores['log_loss'].mean():.4f}  AUC {scores['auc'].mean():.3f}")
data.save_table(pd.DataFrame(summary).round(4), "passA_results")
data.save_table(pd.concat(fold_tables, ignore_index=True).round(4), "passA_results_by_test_match")
# The rows of J03WMX (Köln–Bayern) in the second table are the out-of-distribution check.

# %% calibration of the full model (ridge)
full = features.PASS_LADDER[-1][0]
pred = preds[(full, "ridge")]
cal = models.calibration_table(pred["y"].to_numpy(), pred["p"].to_numpy())
data.save_table(cal.round(3), "passA_calibration_full_ridge")
fig, ax = plt.subplots(figsize=(4.5, 4.5))
ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--")
ax.plot(cal["mean_predicted"], cal["observed_rate"], marker="o")
ax.set(xlabel="predicted probability of an unsuccessful pass", ylabel="observed rate",
       title="Calibration, test matches (full model, ridge)")
fig.tight_layout()
fig.savefig(cfg.OUT_DIR / "passA_calibration.png", dpi=150)
plt.close(fig)

# %% which features Lasso keeps (share of test folds with a non-zero coefficient) and Ridge coefficients
if "lasso" in cfg.PASS_MODELS:
    c = coefs[(full, "lasso")].set_index("fold")
    keep = (c.abs() > 1e-8).mean().rename("share of folds kept")
    data.save_table(keep.sort_values(ascending=False).to_frame().round(2), "passA_lasso_selection", index=True)
c = coefs[(full, "ridge")].set_index("fold")
data.save_table(pd.DataFrame({"mean": c.mean(), "sd": c.std(ddof=1)}).sort_values("mean").round(3),
                "passA_ridge_coefficients", index=True)
# Coefficients are per standard deviation of the feature; positive = more likely to be unsuccessful.

# %% importance of each feature group: remove the whole group, refit (ridge), compare the test log loss
if RUN_GROUP_IMPORTANCE:
    full_groups = features.PASS_LADDER[-1][1]
    ref = models.fold_scores(preds[(full, "ridge")], base_pred).set_index("fold")["log_loss"]
    rows = []
    for g in full_groups:
        feats = features.ladder_features(features.PASS_GROUPS, [x for x in full_groups if x != g])
        pred_g, _, _ = models.nested_lomo(P, feats, "ridge", "failed", FOLD)
        loss = models.fold_scores(pred_g, base_pred).set_index("fold")["log_loss"]
        rows.append({"group removed": g, "log loss increase (mean)": (loss - ref).mean(),
                     "sd": (loss - ref).std(ddof=1), "folds where it helps": int(((loss - ref) > 0).sum())})
    data.save_table(pd.DataFrame(rows).sort_values("log loss increase (mean)", ascending=False).round(4),
                    "passA_group_importance")
