# `submission/`: the final competition package

These 15 files are the package uploaded to the Codabench competition on 19 December 2026 (final evaluation phase).
The code and the weights are byte-for-byte those of the upload; only the explanatory headers (docstrings and
comments) were rewritten for this repository. The package runs with Python 3.11, NumPy and PyYAML only.

The competition's ingestion program imports three classes, one per task, and calls them once per forecasting window
with the match data truncated at the cutoff.

| File | Role | Documentation |
|---|---|---|
| `forecast_model.py` | **Task 1 entry point** (`ForecastModel`): features, 40 probabilities, smoothing, count, decoding | [chapter 3](../docs/03-task1-possession.md) |
| `two_step.py` | Task 1 core: model design, principal components, tempo, ball-carrier role, exact and hybrid decoding | [§3.2–3.7](../docs/03-task1-possession.md#32-a-three-stage-model) |
| `control_model.py` | **Task 2 entry point** (`ControlModel`): three ridge sets, movement blend, interpolation, shrinkage, mean reversion | [chapter 4](../docs/04-task2-pitch-control.md) |
| `t2_extra.py` | Task 2 features: constant-velocity projections, control history, movement-model features | [§4.2–4.3](../docs/04-task2-pitch-control.md#42-ridge-regressions) |
| `event_model.py` | **Task 3 entry point**: the official baseline (no shot, no foul) | [chapter 6](../docs/06-task3-shots-and-fouls.md) |
| `tt2_features.py` | Game-state features (NumPy rewrite of the Team Tech 2 feature code), physical load with Savitzky–Golay filtering, Task 2 design row | [§3.3](../docs/03-task1-possession.md#33-features), [chapter 5](../docs/05-physical-load.md) |
| `t1_extra_features.py` | Task 1 features: who reaches the ball first, ball in flight, passing options, players behind/ahead of the ball | [§3.3](../docs/03-task1-possession.md#33-features) |
| `t1_football_features.py` | Task 1 features from the event log: long- and short-pass shares, and further football features | [§3.3](../docs/03-task1-possession.md#33-features) |
| `newfeat.py` | Optional Task 1 features (16 December), switched off in the submitted model | – |
| `phase8_features.py` | Experimental features of 12 December; not imported by the submitted models, kept because it was part of the uploaded package | – |
| `task1_two_step.npz` | Task 1 weights: standardisation, principal components, 40 logistic regressions, count multiplier | |
| `final_weights.npz` | Task 2 weights: the three ridge sets (`task2_*`, `task2b_*`, `task2c_*`) and shared settings | |
| `motion2_coef.npz` | Coefficients of the player-movement model, one set per horizon | [§4.3](../docs/04-task2-pitch-control.md#43-the-player-movement-model) |
| `task1_extra4.npz`, `task1_twopart.npz` | Weights of two optional Task 1 components, loaded but switched off | – |

## Running the package

```bash
python run_public_match.py      # from the repository root; see docs/reproducibility.md
```

## Retraining

- Task 1: `python pipeline/train_final_task1.py --out DIR` reproduces every model parameter of `task1_two_step.npz`
  (differences below 10⁻¹³).
- Task 2: the training of the final ridge sets is reconstructed in `evaluation/reconstruct_final_task2.py`
  ([§4.6](../docs/04-task2-pitch-control.md#46-reproducibility-note)).
