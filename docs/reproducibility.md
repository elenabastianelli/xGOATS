# Reproducibility

[← Documentation index](README.md)

Every number in this documentation can be reproduced from the raw match data with the scripts of this repository.
The full sequence below was run from a fresh copy of the repository; timings are for a recent laptop.

## Requirements

- **Python 3.11** with **NumPy 2.2.6** and **PyYAML 6.0.3**, the environment of the competition server
  (`python -m pip install -r requirements.txt`). Figures also need matplotlib; the archived Team Tech 2 scripts need
  pandas, SciPy, scikit-learn and pyarrow.
- **The six DFL matches** (folder `Bundesliga-6games-full-project-data`, raw XML files; see
  [§1.1](01-data-and-tasks.md#dataset)).
- **The course's starting kit** (`starting_kit_v2`) and the **public match** in competition format (`public_data`),
  distributed to course participants. They provide the official ingestion and scoring code and are not redistributed
  here.

By default the scripts look for these three folders next to the repository folder. Other locations can be set with
environment variables:

```bash
export XGOATS_DATA_DIR="/path/to/Bundesliga-6games-full-project-data"
export XGOATS_KIT_DIR="/path/to/starting_kit_v2"
export XGOATS_PUBLIC_DIR="/path/to/public_data"
python paths.py            # prints the folders in use and whether they exist
```

All commands are run from the repository root. Generated data go to `data_codabench/` and `outputs/`, which are
ignored by git.

> NumPy 2.2.6 on Apple silicon prints spurious `RuntimeWarning: divide by zero encountered in matmul` messages during
> some matrix products. They are a known issue of that NumPy build and do not affect the results.

## 1. Run the submitted models on the public match (about 2 minutes)

```bash
python run_public_match.py
```

Expected output (the public match is one of the training matches, so these scores are in-sample and only show that
the package runs):

```
  Task 1, possession
    Macro F1 ................................ 0.697   (higher is better)
    Switch-count MAE ........................ 2.44    (lower is better)
  Task 2, pitch control: mean absolute error in percentage points (lower is better)
    0-10 s 3.79 | 10-20 s 7.60 | 20-30 s 8.30 | 30-40 s 9.46
```

## 2. Rebuild the data and retrain (about 3 minutes)

| Step | Command | Output |
|---|---|---|
| Convert the six matches to the competition format | `python converter/convert_to_codabench.py` | `data_codabench/` |
| Validate the conversion against the official public match | `python converter/check_against_public.py` | "CHECK PASSED" |
| Build the forecasting windows and their features | `python pipeline/build_windows.py` | `outputs/windows/` |
| Baselines and the Team Tech 2 starting model | `python pipeline/evaluation_harness.py` | results table |
| Task 1 additional features | `python pipeline/build_task1_extra_features.py`<br>`python pipeline/build_two_step_features.py`<br>`python pipeline/build_football_features.py` | `outputs/windows_*` |
| Retrain the final Task 1 model | `python pipeline/train_final_task1.py --out outputs/retrained` | `task1_two_step.npz`: every model parameter equals the submitted one (differences below 10⁻¹³) |
| Acceptance checks of the package (no look-ahead, formats, repeatability, no state between calls) | `python pipeline/check_submission.py` | "CHECK PASSED" |

Without `--out`, `train_final_task1.py` overwrites `submission/task1_two_step.npz`. The only stored value that differs
from the submitted file is a descriptive summary that the forecast does not use (the share of variance explained by
the six components: 0.646 against 0.643).
`pipeline/train_task2_ridge.py` trains the 18 December Task 2 model and refuses to write into `submission/`; the
training of the final Task 2 model is reconstructed in `evaluation/` (step 3).

## 3. Reproduce the evaluation numbers and the figures (about 5 minutes)

| Step | Command | Output |
|---|---|---|
| Task 1, leave-one-match-out, final model and variants ([chapter 3](03-task1-possession.md)) | `python evaluation/evaluate_final_task1.py` | `outputs/evaluation/t1_final.json` |
| Task 2, reconstructed training and leave-one-match-out ([chapter 4](04-task2-pitch-control.md)) | `python evaluation/reconstruct_final_task2.py` | `outputs/evaluation/t2_final.json` |
| Task 2, effect of the sample weights | `python evaluation/task2_weighting_checks.py` | `outputs/evaluation/t2_checks.json` |
| Descriptive numbers for the figures | `python evaluation/extract_figure_data.py` | `outputs/evaluation/extract_final.json` |
| All figures of the documentation | `python evaluation/make_figures.py` | `outputs/figures/*.png` |

The results of the first three steps agree with the files in `evaluation/results/` to within 10⁻¹⁴. The figures read
their numbers from `evaluation/results/` and from the window tables of step 2; the hidden-match scores, which come
from the competition leaderboard, are typed into `evaluation/make_figures.py` with their dates. The per-match scores
of the staff baseline (`evaluation/results/two_step_evaluation.json`) come from `pipeline/train_two_step.py
--evaluate`, which first needs `experiments/build_staff_baseline_features.py` and
`experiments/task1_staff_baseline_mixes.py`.

## 4. Experiments

Each script in [`experiments/`](../experiments/README.md) documents its question, inputs and outputs in its header.
Most need the outputs of step 2.

## What cannot be reproduced from this repository

- **Hidden-match scores.** The seventh match is held by the organisers; its scores were read from the competition
  leaderboard.
- **The exact final Task 2 weights.** Their training was reconstructed, with differences of at most 0.03 in
  standardised units ([§4.6](04-task2-pitch-control.md#46-reproducibility-note)).
- **The movement model** (`submission/motion2_coef.npz`) was trained once on all six matches during the final days; it
  is used as submitted.
