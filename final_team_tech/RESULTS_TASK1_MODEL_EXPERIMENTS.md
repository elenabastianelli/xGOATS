# Task 1 model and athletic-load experiments

These are exploratory tests of possession forecasting on the six official matches. They are **not** the Codabench submission. The comparison model in the scripts is the 10 December, 21-feature, one-logistic-regression-per-second model. The current repository's later **two-step** submission uses a different decoder and additional features; see [START_HERE.md](./START_HERE.md) and [RESULTS_TWO_STEP.md](./RESULTS_TWO_STEP.md).

## Scripts added

| Script | Purpose |
| --- | --- |
| [check_task1_nonlinearity.py](./harness/check_task1_nonlinearity.py) | Compare the 10 December logistic model with a fixed set of squared terms and football interactions. Also provides the common 21-feature loader and scoring function. |
| [check_task1_trees.py](./harness/check_task1_trees.py) | Initial, fixed-setting comparison with a multioutput random forest and scikit-learn histogram gradient boosting. The latter is **not XGBoost**. |
| [audit_task1_models.py](./harness/audit_task1_models.py) | Diagnose the 21-feature design; tune logistic, forest, and XGBoost configurations with nested match-level validation; test a spline logistic variant; tune forest and XGBoost output thresholds. |
| [check_task1_load_periods.py](./harness/check_task1_load_periods.py) | Recompute `effort_P` and `effort_D` from the last 5, 10, 15, 20, 30, or 40 seconds and compare logistic results. Checks that the recalculated 40-second values equal the original features. |
| [check_task1_tree_load_periods.py](./harness/check_task1_tree_load_periods.py) | Repeat the load-lookback comparison for forest and XGBoost, keeping each fold's previously selected 40-second tree settings fixed. |

## Evaluation and preprocessing

There are 1,839 official windows from six matches. Each outer fold trains on five **whole matches** and tests on the sixth. Within the five training matches, each candidate is fitted on four and validated on the fifth in turn. The mean of the five match-level binary log losses selects the model configuration. Median imputation, logistic standardization, and spline knots are fitted only on training rows. No windows from the outer test match are used for tuning.

The target for each of the 40 forecast seconds is whether the cutoff team holds possession for a majority of that second. A predicted label for each second is repeated for its 25 frames to form the 1,000-frame output. Macro F1 pools all forecast frames; switch-count MAE compares the number of adjacent-label changes within each window. Because output is constant within each second, these scripts cannot predict switches *inside* a second.

The logistic model median-fills and standardizes the 21 inputs using training-fold statistics, then fits 40 separate L2 logistic regressions. The forest median-fills the same inputs and fits a 40-output `RandomForestRegressor`; it does not scale or expand them. XGBoost likewise uses median-filled, unscaled inputs, repeats each window 40 times, and adds a known `horizon` value from 0 to 39 to fit one pooled binary classifier. There is no additional logarithmic, polynomial, or spline transform in either tree test. The 21 inputs are already engineered football features, not raw tracking coordinates. On these six matches, none of the selected inputs was missing, so imputation had no numerical effect.

The forest grid had three 150-tree settings: depth 6/minimum leaf 15, depth 10/leaf 10, and unlimited depth/leaf 25; `max_features=0.8` throughout. The XGBoost grid had 100 or 200 depth-2 trees with learning rate 0.05 and minimum child weight 20, or 150 depth-3 trees with learning rate 0.05 and minimum child weight 40. Its row and column sampling were both 0.8, and L2 regularization was 1.0. These small grids are exploratory rather than exhaustive.

After selecting the forest and XGBoost configuration by inner log loss, a separate threshold search used only inner held-out predictions. Thresholds ranged from 0.20 to 0.80 in steps of 0.02 and maximized the sum of *relative* F1 improvement and *relative* switch-MAE improvement over persistence. Each chosen threshold was then applied to the untouched outer test match. Threshold selection changes the decision rule, not the input features or fitted tree.

## Results on whole held-out matches

All rows below pool the six outer test folds. Higher Macro F1 and lower switch-count MAE are better. The first six numerical rows are from the model audit; the later two-step row is the current repository's reported result on the same six-match evaluation setup.

| Model / decision rule | Macro F1 | Switch-count MAE | Predicted switches per window |
| --- | ---: | ---: | ---: |
| Persistence | 0.685 | 2.84 | 0.00 |
| 10 Dec logistic, 40-second load, threshold 0.5 | 0.686 | 2.46 | 0.90 |
| Spline logistic, 40-second load, threshold 0.5 | 0.682 | 2.43 | 1.12 |
| Tuned forest, 40-second load, threshold 0.5 | 0.674 | 2.37 | 0.74 |
| Same forest, inner-tuned threshold | 0.659 | 2.36 | 0.88 |
| Tuned XGBoost, 40-second load, threshold 0.5 | 0.687 | 2.70 | 0.16 |
| Same XGBoost, inner-tuned threshold | 0.667 | 2.63 | 0.27 |
| Current two-step submission, as reported in [START_HERE.md](./START_HERE.md) | 0.695 | 1.86 | — |

The actual windows averaged **2.84 switches**. XGBoost's small F1 gain over the 10 December logistic model came with substantially worse switch counts. The forest improved switch MAE but lost F1. The spline logistic variant modestly improved switch MAE but lost F1. Tuning the tree thresholds did not produce a better balance on outer test matches. None of these one-step alternatives improved both metrics over the current two-step submission. This does **not** isolate whether the difference is caused by model family: the current submission changes the feature set and explicitly adjusts how many switches to predict.

## Athletic-load lookback

Only `effort_P` and `effort_D` change in these experiments; all other inputs and the 0.5 decision threshold stay fixed. The 40-second recomputation reproduced the original values exactly. The tree experiment reused tree hyperparameters selected with 40-second load, so its period comparisons are sensitivity checks, **not** a joint hyperparameter/period search. A separate nested result chooses the period using only inner match-level log loss. The following table compares the original 40-second period with selected exploratory alternatives:

| Model | Load period | Macro F1 | Switch-count MAE |
| --- | --- | ---: | ---: |
| 10 Dec logistic | 40 s | 0.686 | 2.46 |
| 10 Dec logistic | Nested-selected period | 0.685 | 2.50 |
| Forest | 40 s | 0.674 | 2.37 |
| Forest | Fixed 15 s, selected after inspecting period results | 0.678 | 2.34 |
| Forest | Nested-selected period | 0.672 | 2.34 |
| XGBoost | 40 s | 0.687 | 2.70 |
| XGBoost | Fixed 30 s, selected after inspecting period results | 0.692 | 2.69 |
| XGBoost | Nested-selected period | 0.685 | 2.71 |

The fixed 15-second and 30-second rows were identified from the same held-out results shown here, so they are optimistic as model-selection evidence. The nested-selected rows give a more defensible estimate of choosing the period on new matches. Shorter athletic-load lookbacks did not establish a robust improvement over the 40-second setting. Five of the six matches have the same home team, which further limits generalization.

## Reproduce locally

From the repository root, provide the official converted match data and kit described in [START_HERE.md](./START_HERE.md), then generate the six `outputs/windows/<match>.npz` files with [build_windows.py](./harness/build_windows.py). Use a project environment with NumPy, scikit-learn, and XGBoost; on macOS, XGBoost also needs `libomp`. The scripts run in this order:

```sh
python final_team_tech/harness/check_task1_nonlinearity.py
python final_team_tech/harness/check_task1_trees.py
python final_team_tech/harness/audit_task1_models.py
python final_team_tech/harness/check_task1_load_periods.py
python final_team_tech/harness/check_task1_tree_load_periods.py
```

The last three scripts write JSON summaries and temporary feature caches under `final_team_tech/outputs/`. Those generated files and the match data are ignored by Git and are **not** part of this branch. The rounded results above were transcribed from the locally generated summaries; running the scripts recreates the detailed fold-level results.
