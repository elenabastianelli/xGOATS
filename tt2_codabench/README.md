# tt2_codabench: Team Tech 2 on Codabench, with load first

**The Team Tech 2 reference, on Codabench.** This folder holds our Team Tech 2 model (`team_tech2.py`), ported to
Codabench by Mila on 8 Dec, with one change asked by the staff at a lab session: **physical load is the first
variable**, so its effect on the model is seen directly.

- Features, models, penalty grids and final models are the TT2 ones, trained on the TT2 windows. The final models
  have the same features as TT2, so the predictions are the same as Mila's 8 Dec upload. Only the order of the
  columns changed.
- **The final project continues in [`../final_team_tech/`](../final_team_tech/START_HERE.md)**: the same TT2 models
  on the official Codabench windows, the final models (load first in both) and their tests. New work starts there.

## Contents

| File / folder | What it is |
|---|---|
| `team_tech2_codabench.py` | The TT2 analysis and training script (needs pandas, scipy and scikit-learn). Changes from `team_tech2.py` are marked `[CODABENCH]` (Mila) and `[LOAD FIRST]` |
| `submission/` | **What we upload to Codabench** (NumPy only) |
| `submission/forecast_model.py` | Task 1: TT2 Ridge → share kept by the team on the ball in each of the 40 seconds → ≥ 0.5 keeps it → 1,000 labels |
| `submission/control_model.py` | Task 2: TT2 Ridge → change of the home share in each second, added to the current share → 1,000 × [Home, Away] |
| `submission/event_model.py` | Task 3 (optional): the official baseline, always [0, 0] |
| `submission/tt2_features.py` | The TT2 feature code rewritten in NumPy only |
| `submission/tt2_weights.npz` | The final models, written by `team_tech2_codabench.py` |
| `check_port.py` | Local check, not uploaded: the NumPy features against the script's features, window by window |
| `results/` | Tables and figures of the run of 10 Dec (the full output goes to `outputs/tt2_codabench/`, which git ignores) |

## Load first: what changed and what we found

TT2 added the feature groups in this order: state → zone & control → proximity & pressing → support area → ball
movement → **load last**. Now the ladder starts from load alone:

| Step | Features |
|---|---|
| S0 | **load**: effort40 of the two teams (task 1: team on the ball and defending team; task 2: home and away) |
| S1 | + state: possession history |
| S2 | + zone & control: ball position, current pitch control |
| S3 | + proximity & pressing |
| S4 | + support area |
| S5 | + ball movement (task 2: also control trend and players projected ahead) = **the full TT2 model** |
| full without load | S5 minus load (= TT2's S4): the effect of load once everything else is known |

Results of the run of 10 Dec: TT2 windows (one cutoff every 5 s, 3,842 windows), Ridge, nested leave-one-match-out,
6 test matches pooled. These are the TT2 numbers, now with load first.

**Task 1, possession**

| Model | Macro F1 ↑ | Switch-count MAE ↓ | AUC "ball lost within 5 s" ↑ |
|---|---|---|---|
| Persistence (baseline) | 0.585 | 3.15 | – |
| Mean switches (baseline) | 0.541 | 1.67 | – |
| S0 load alone | 0.583 | 2.96 | 0.515 |
| S1 + state | 0.588 | 2.82 | 0.562 |
| S2 + zone & control | 0.608 | 2.75 | 0.783 |
| S3 + proximity & pressing | 0.605 | 2.69 | 0.798 |
| S4 + support area | 0.608 | 2.73 | 0.802 |
| **S5 + ball movement (full)** | **0.608** | **2.66** | **0.806** |
| Full without load | 0.608 | 2.68 | 0.806 |

**Task 2, home pitch control** (error in percentage points, lower is better)

| Model | 0–10 s | 10–20 s | 20–30 s | 30–40 s | 0–40 s |
|---|---|---|---|---|---|
| Persistence (baseline) | 7.21 | 13.90 | 16.60 | 18.27 | 14.00 |
| Mean home share (baseline) | 14.50 | 15.18 | 15.85 | 16.33 | 15.46 |
| S0 load alone | 7.21 | 13.90 | 16.60 | 18.28 | 14.00 |
| S1 + state | 6.42 | 11.85 | 14.08 | 15.40 | 11.94 |
| S2 + zone & control | 5.93 | 11.77 | 14.08 | 15.40 | 11.80 |
| S3 + proximity & pressing | 5.85 | 11.67 | 14.04 | 15.35 | 11.73 |
| S4 + support area | 5.84 | 11.64 | 14.01 | 15.34 | 11.71 |
| **S5 + ball movement (full)** | **4.89** | **11.20** | **13.79** | **15.20** | **11.27** |
| Full without load | 4.88 | 11.18 | 13.78 | 15.19 | 11.26 |

In short:

- **Load alone predicts almost nothing.**
  - Task 1: F1 about equal to persistence, and the AUC of a loss within 5 s is 0.515, about a coin flip.
  - Task 2: load alone gives the same error as persistence.
- **Added to everything else, load changes very little.**
  - Task 1: F1 is the same and the switch-count error is slightly lower (2.68 → 2.66). Adding load helps in 4 of the 6 test matches.
  - Task 2: the error is slightly higher (11.26 → 11.27). Adding load helps in 3 of the 6 test matches.
- **Load correlates weakly with the other features.**
  - The strongest link is with recent possession changes: |r| up to 0.23 with time since the last switch and switches in the last 40 s.
  - See `results/task1_load_correlation.csv` and `results/task2_load_correlation.csv`.
- This is prediction, not causation: it does not say that effort does not matter.

All the steps and models (OLS, Ridge, Lasso, Elastic Net, hazard) are in `results/task1_results.csv` and
`results/task2_results.csv`. Match-by-match results are in `results/task*_results_by_test_match.csv`, and the
summary is in `results/load_effect.csv`.

## How to run

### 1. Check that the submission works (2 minutes, NumPy only)

This needs the course's `starting_kit_v2` and `public_data` from the Codabench page, and Python 3.11 with the kit's
`requirements.txt` (numpy 2.2.6, PyYAML 6.0.3).

```bash
cd PATH/TO/starting_kit_v2
python student.py evaluate --data PATH/TO/public_data --submission PATH/TO/xGOATS/tt2_codabench/submission
```

Expected result (10 Dec, Python 3.11.18 + numpy 2.2.6):

| Macro F1 | Switch-count MAE | Control MAE 0–10 s | 10–20 s | 20–30 s | 30–40 s | Shot points | Foul points |
|---|---|---|---|---|---|---|---|
| 0.639 | 2.75 | 4.08 | 7.85 | 8.63 | 9.60 | 123 | 147 |

The public match J03WMX is one of our six training matches, so this result only shows that the pipeline runs. It
is not a fair score.

### 2. Package for upload

```bash
python student.py package --submission PATH/TO/xGOATS/tt2_codabench/submission --out ../submission_tt2_codabench.zip
```

The zip holds the 5 files of `submission/`, about 40 KB in total.

### 3. Re-run the analysis and refit the weights (optional, about 2 minutes with the cache)

This needs the root `requirements.txt` (pandas, scipy, scikit-learn and others) and the six DFL matches (XML) in
`../Bundesliga-6games-full-project-data`, next to the repository folder. Run from the repository root:

```bash
python tt2_codabench/team_tech2_codabench.py     # tables and figures -> outputs/tt2_codabench/, weights -> submission/
python tt2_codabench/check_port.py               # NumPy features vs the script's features (about 3 minutes)
```

The first run reads the XML files, which takes a few minutes per match. Later runs read the cache in `cache/`.

You can change the folders with environment variables:

| Variable | Folder |
|---|---|
| `TT2_DATA_DIR` | the six DFL matches (XML) |
| `TT2_CACHE_DIR` | the cache, e.g. an existing TT2 cache |
| `TT2_OUT_DIR` | tables and figures |

## Changes compared with `team_tech2.py`

| # | Change | Why |
|---|---|---|
| 1 | Paths: `cache/` and `outputs/tt2_codabench/` at the repository root, data next to the repository | Repository layout |
| 2 | The export also saves the centring values of the task 2 features, and writes `submission/tt2_weights.npz` | Without them the task 2 model cannot predict |
| 3 | Feature code rewritten in NumPy (`submission/tt2_features.py`): grid Voronoi without `cKDTree`, exact Voronoi cell by polygon clipping | The server has only NumPy and PyYAML |
| 4 | The ball is cleaned with past frames only | The server never gives future frames (TT2's cleaning looked up to 1 s ahead) |
| 5 | Attacking direction from the kickoff positions (first second of the half) instead of the goalkeeper's mean x over the whole half | No roster and no future on the server. Same answer in all 24 team-halves |
| 6 | effort40 computed from positions, as in TT2, not the kit's `effort40` arrays | The kit's arrays skip dead-ball frames: not what the model was trained on |
| 7 | Possession 0 ("unavailable") at the cutoff → the last known team | TT2 skipped those windows; the server may send them |
| 8 | **[LOAD FIRST]** Ladder S0 load → S5 full; extra model "full without load"; load features are the first columns of the final models; new tables `load_effect.csv`, `task1_load_correlation.csv` and `task2_load_correlation.csv` | Staff feedback: see the effect of load directly |

Changes 1–7 are Mila's (8 Dec). Mila's checks: `task1_results.csv` and `task2_results.csv` are identical to TT2. On
the 3,842 windows, no task 1 label changes, and task 2 differs by at most 0.09 percentage points.

## Checks done on 10 Dec

- `team_tech2_codabench.py` reproduces the TT2 results (e.g. Ridge full model: task 1 F1 0.608, task 2 0–40 s 11.3 pp).
- `check_port.py` with the new paths: the NumPy features equal the script's on all 3,842 windows.
  - Attacking direction: identical in 100 % of the windows.
  - Task 1: no label changes, 0 of 153,680 seconds.
  - Task 2: at most 0.09 percentage points, from ties in the 1 m grid.
- The final weights equal Mila's 8 Dec weights up to the order of the columns: max difference 1e-6.
  - On all six matches converted to the Codabench format, both versions give the same scores to 4 decimals.
- With Python 3.11.18 + numpy 2.2.6 (the kit's environment):
  - `student.py evaluate` gives the result in the table above, in about 20 seconds for 884 windows.
  - The same window gives the same output before and after another window (no memory between calls).
  - Scrambling all data after the cutoff changes nothing.
  - The output formats are the ones the kit expects.

## Good to know about Codabench

These facts come from the competition pages and the public data, read on 10 Dec.

- **Windows.** Codabench uses every in-play spell of at least 80 s. Inside each spell there is one cutoff per second,
  so the ball is in play for the 40 s before and the 40 s after every cutoff. The model in this folder is trained on
  the TT2 windows: one cutoff every 5 s, ball in play at the cutoff, and the next 40 s may include stoppages.
- **Leaderboard.** The Model Testing phase scores a match that is one of our six released games. The phase page says
  to train on the other five, so a model trained on all six gets an in-sample leaderboard score.
- **Final Evaluation.** It runs on a seventh, hidden match, from 14 Dec 06:00 UTC to 31 Dec. The limits are 100
  submissions in total and about 20 minutes of running time per submission.
- **Rules for `predict()`.**
  - Use only the observations at or before the cutoff.
  - Keep nothing between calls.
  - Upload only code and weights.
