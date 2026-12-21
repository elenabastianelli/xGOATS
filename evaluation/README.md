# `evaluation/`: evaluation of the final models and figures

These scripts produce the leave-one-match-out results of the final models and every figure of the documentation.
Run them from the repository root after the pipeline ([docs/reproducibility.md](../docs/reproducibility.md), step 3).
Results are written to `outputs/evaluation/` (or to the folder given as the first argument).

| Script | What it does | Result file (copy in `results/`) |
|---|---|---|
| `evaluate_final_task1.py` | Task 1 final model and variants, leave-one-match-out; checks that training on all six matches reproduces the submitted weights | `t1_final.json`, `task1_lomo_final.npz`, `pca_sv2_all6.npy` |
| `reconstruct_final_task2.py` | Rebuilds the training of the final Task 2 model, checks its forecasting pipeline against `submission/control_model.py`, and evaluates it leave-one-match-out | `t2_final.json` |
| `task2_weighting_checks.py` | Task 2 with and without the tempo⁴ sample weights, and the version-4 recipe | `t2_checks.json` |
| `extract_figure_data.py` | Descriptive numbers and examples used by the figures (sample-weight shares, movement-model errors, example windows) | `extract_final.json` |
| `make_figures.py` | All figures of `docs/figures/` | `outputs/figures/*.png` |

`results/` also contains the per-match scores of the staff baseline (`two_step_evaluation.json`, from
`pipeline/train_two_step.py --evaluate`), the results of the version-4 evaluation (`v4.json`, reproduced by
`experiments/v4_evaluation.py`) and descriptive tables of the earlier models (`task1.json`, `descriptive_v4.json`,
`task2_examples.json`), which some figures use for comparison.

Hidden-match scores are not computable from this repository: they were read from the competition leaderboard and are
typed into `make_figures.py` with their dates.
