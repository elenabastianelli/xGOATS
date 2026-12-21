# `pipeline/`: windows, features, training and checks

Run from the repository root, in this order (details and timings in
[docs/reproducibility.md](../docs/reproducibility.md)). The raw data are first converted by
[`converter/`](../converter/README.md).

| Script | Purpose | Output |
|---|---|---|
| `build_windows.py` | Cuts each converted match at every official cutoff, exactly as the competition's ingestion does, and stores the features and targets of every window | `outputs/windows/` |
| `evaluation_harness.py` | Leave-one-match-out harness shared by all later scripts; run on its own, it scores the baselines and the Team Tech 2 starting model | results table |
| `numpy_models.py` | NumPy implementations of median imputation, standardisation, ridge and L2-logistic regression | – |
| `build_task1_extra_features.py` | Task 1 features of `submission/t1_extra_features.py` for every window | `outputs/windows_t1extra/` |
| `build_two_step_features.py` | Tempo, ball-carrier role and match momentum for every window | `outputs/windows_twostep/` |
| `build_football_features.py` | Football features of `submission/t1_football_features.py` for every window | `outputs/windows_football/` |
| `train_two_step.py` | The two-step Task 1 model of 12–14 December: variants, leave-one-match-out evaluation (`--evaluate`) and weights | `outputs/two_step/` |
| `train_final_task1.py` | **Training of the final Task 1 model** (tempo-weighted). Reproduces `submission/task1_two_step.npz` | `task1_two_step.npz` |
| `train_v4_models.py` | Training of the version-4 Task 2 model (and of the earlier direct Task 1 model) | `outputs/v4/final_weights.npz` |
| `train_task2_ridge.py` | Training of the 18 December Task 2 model (two ridge sets); writes only with `--out` | `final_weights.npz` |
| `check_submission.py` | Acceptance checks of `submission/`: no look-ahead (data after the cutoff scrambled, match truncated), output formats, repeatability, no state carried between calls | `CHECK PASSED` |

All forecasts are evaluated with the official scoring code of the course's starting kit, located through
[`paths.py`](../paths.py).
