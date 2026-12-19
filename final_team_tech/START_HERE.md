# xGOATs final Team Tech: start here

> **19 Dec: `submission/` now holds the final package: Flavio's last Final Evaluation Day 3 upload**, file for file
> (`../flavio_submission/`, Codabench Day 3: Task 1 0.6311 / 1.71, Task 2 4.04 / 8.56 / 9.87 / 9.96, first row of the
> Day 3 board). It replaces his first Day 3 upload (0.6291, `flavio_submission/T1_G4__T2combo_day3`).
> What it is and how to rebuild it: the top of `README.md` and its "How to run" section. The rest of this page
> describes the 10–14 Dec models (v4 and before).
>
> **18–19 Dec: what we tried on top of Day 3 and did not work** (14 Task 1 variants, all lower on Codabench):
> `RESULTS_DAY3_TESTS.md`.

**You don't need to open any Python file.** This page explains what we did, the results, and how to run the final
models with **one command**.

> **Good to know before you start**
> - **The run is a check, not a score.** `run_final.py` uses the public match, which is one of our 6 training
>   matches. Its scores only show that everything runs; they aren't a fair score. The fair results are in section 2.
> - **Anyone can retrain.** The scripts find the files that are not in git (match data, starting kit, public data)
>   through `paths.py`: put the folders next to the repository folder, or set environment variables. Run
>   `python paths.py` to see what is found. Details in section 5, "Where is the match data?".
> - **The Codabench test leaderboard is not a fair test of these weights.** It scores J03WPY, one of our 6 training
>   matches. For a fair upload there, use the zips trained without it: `outputs/packages/*_without_J03WPY.zip`
>   (`python harness/make_two_step_packages.py`; see `RESULTS_TWO_STEP.md`).
> - **Task 3 (shots and fouls, optional): official baseline.** We always answer "no shot, no foul". We tested our
>   own models (`RESULTS_TASK3.md`); none beat the baseline consistently, so we keep it.

## 1. What we did, in 5 lines

1. We took our **Team Tech 2 models** and moved them to the **Codabench rules**: only NumPy, the official data
   format, and the official forecast windows (40 s with the ball in play before and after each cutoff).
2. We checked that our data is **identical** to the official public data and that our models **never use the future**.
3. **Task 1 (possession):** we tested the ideas from our plan (tuning, other models, lagged variables, new variables).
   Final model (12 Dec): **two steps. WHERE: logistic regression, one per second (load first, then 6 principal
   components of the other variables, then the ball carrier's role). HOW MANY: the tempo of the last 10 minutes.**
   It beats the staff recipe retrained on our matches in 6 of 6 matches on both measures. Against the staff baseline
   as shipped in the kit (trained on half of J03WMX), on the 5 matches it did not see: F1 better in 4, switch error
   better in 5. The exception is J03WPY, the Model Testing match: F1 0.611 vs 0.656 (`RESULTS_TWO_STEP.md`, 2b).
4. **Task 2 (pitch control):** final model: **the TT2 Ridge WITH load** (load first; step S5 of the TT2 table), with a
   smooth line between the 40 one-second forecasts. Since 13 Dec the forecast starts from the kit's **exact** control at
   the cutoff (the same Voronoi as the target) instead of our 1-m grid version.
5. **Task 3 (shots and fouls, optional):** we use the official baseline (always "no shot, no foul"). We tested small
   logistic regressions (54 configurations, each match left out once), then football ideas such as momentum,
   unmarked attackers, duels and local load, plus two fixed rules. None beat the baseline overall and in at least
   4 of 6 matches. Details in `RESULTS_TASK3.md`.

**Load first (staff feedback):** both final models list the physical load as their first variables, and section 2
shows what load does alone and what each other group adds after it.

## 2. Results

All numbers come from the **6 matches, each one left out once** (train on 5, test on the 6th), on the official
windows. That's the fair test.

### Task 1, possession

![Task 1 results](figures/task1_results.png)

| Model | Macro F1 ↑ | Switch-count error ↓ |
|---|---|---|
| Persistence (baseline: "the ball stays with the same team") | 0.685 | 2.84 |
| Mean switches (baseline: always predict the average number of changes) | 0.542 | **1.96** |
| Staff baseline (from the starting kit) | 0.599 | 2.33 |
| TT2 model (Ridge, WITH load) | **0.686** | 2.60 |
| 10 Dec model (logistic + 3 lagged variables, WITH load) | 0.686 | 2.46 |
| **FINAL model, 12 Dec** (two steps: where + how many, WITH load first) | **0.695** | **1.86** |

**In words:** the 10 Dec model kept the best F1 and counted changes better than TT2 (2.46 vs 2.60), but it still
predicted about 1 change per window (real: 2.84). The final model adds a second step: the tempo of the last 10
minutes says how many changes to expect, and the logistic regressions say where. Best F1 and best switch error, both
better than the staff baseline in 6 of 6 matches. Details, the 4 variants (with/without load, PCA or not) and the
checks: `RESULTS_TWO_STEP.md`. The graph and the tables below this one describe the 10 Dec model.

**Candidate, 13 Dec (`_plus` zips, not yet the model in `submission/task1_two_step.npz`):** the same model with 4 more
football variables in the "where" step: the share of long and of short passes of the team on the ball in this half,
and the players behind / ahead of the ball. Mean single-match F1 0.647 → 0.662, better in 5 of 6 matches; J03WPY
0.611 → 0.626; switch error unchanged. Zips: `outputs/packages/pca_role_load_plus.zip` (Final Evaluation) and
`outputs/packages/pca_role_load_plus_without_J03WPY.zip` (Model Testing). Details: `RESULTS_TWO_STEP.md`, section 7.

**Final package, 14 Dec (v4, the model in `submission/`):** the `_plus` model above, with three changes:
- the first change of possession goes where the model first finds losing the ball more likely than keeping it
  (`two_step.decode_hybrid`);
- the load comes from smoothed positions (see "Physical load" below);
- two more variables in the "where" step: the **momentum** of the match, i.e. where the ball has been over the last
  10 minutes, seen by the team on the ball now (`two_step.momentum`).

Each match left out once, mean single-match F1: 0.661 without the momentum → **0.669** with it, better in 5 of 6
matches; switch error 1.86 in both (`harness/phase17_v4.py`). After a long spell in the opponents' half, the team on
the ball is a little less likely to keep it 20–40 s later: attacks often end with a shot, a cross or a lost ball.

### Task 2, pitch control (error in percentage points, lower = better)

![Task 2 results](figures/task2_results.png)

| Model | 0–10 s | 10–20 s | 20–30 s | 30–40 s |
|---|---|---|---|---|
| Persistence (baseline: control stays as now) | 5.13 | 9.69 | 11.56 | 13.30 |
| Staff baseline (from the starting kit) | 5.14 | 9.98 | 12.39 | 13.18 |
| TT2 model (Ridge, WITH load) | 3.96 | 8.32 | 10.14 | 11.72 |
| FINAL model until 12 Dec (TT2 Ridge WITH load, smooth output) | 3.94 | 8.32 | 10.14 | 11.72 |
| FINAL model, 13 Dec (same, starting from the kit's exact control) | 3.87 | 8.32 | 10.15 | 11.73 |
| 14 Dec, v3 (same, load from smoothed positions) | 3.84 | 8.23 | 9.84 | 11.59 |
| **FINAL model, 14 Dec, v4** (v3 + the tempo of the last 5 minutes) | **3.75** | **7.91** | **9.53** | **11.46** |
| Check only: final model WITHOUT load | 3.92 | 8.24 | 9.87 | 11.53 |

**In words:** the final model beats both baselines in every time band. It is the TT2 model with a smooth output
(0–10 s: 3.96 → 3.94). On 13 Dec it starts from the kit's exact control at the cutoff instead of our grid version:
0–10 s 3.94 → 3.87, better in 6 of 6 matches; the later bands do not change (±0.01; `harness/phase9_task2_control_level.py`,
`RESULTS_TASK2.md`). Without load it would be a little better (0–40 s: 8.39 vs 8.53); we keep load because the
course asks what effort buys (see "Physical load" below). 14 Dec: with the load from smoothed positions, load no longer
costs anything (0–40 s 8.37, without load 8.38). The v4 model adds the **tempo of the last 5 minutes** (possession
changes per minute of play), an idea from Flavio's branch: 0–40 s 8.37 → 8.16, better in 4 of 6 matches, 0–10 s
better in 6 of 6 (`harness/phase17_v4.py`).

### Load first: load alone, then the other groups one at a time

![Load first](figures/load_first.png)

Same final models, same windows and tests; each step adds one group of variables
(`python harness/load_first.py`).

| Step | Task 1: macro F1 ↑ | Task 1: switch error ↓ | Task 2: error 0–40 s ↓ |
|---|---|---|---|
| Persistence (baseline) | 0.685 | 2.84 | 9.92 |
| **S0 load only** | 0.682 | 2.81 | 10.15 |
| S1 + state (possession history; Task 2 also current control) | 0.685 | 2.60 | 8.76 |
| S2 + zone & control | 0.689 | 2.56 | 8.71 |
| S3 + proximity & pressing | 0.687 | 2.52 | 8.69 |
| S4 + support area | 0.687 | 2.50 | 8.70 |
| S5 + ball movement (= **final Task 2 model**) | 0.685 | 2.48 | **8.53** |
| S6 + lagged variables (= **final Task 1 model**; Task 1 only) | **0.686** | **2.46** | – |
| Check only: final model WITHOUT load | 0.683 | 2.53 | 8.39 |

**In words:** load alone predicts about as well as "nothing changes" (persistence): it does not say on its own who
will have the ball or the space. Once the game state is known, load adds a little in Task 1 (switch error 2.53 →
2.46, better in 6 of 6 matches) and costs a little in Task 2 (8.39 → 8.53, better in 1 of 6 matches).

### Physical load (the TA's feedback)

![Load with and without](figures/load_with_without.png)

- **Task 1:** load helps a little (switch error 2.46 WITH vs 2.53 WITHOUT, better in 6 of 6 matches) → **kept**.
  In the final two-step model (12 Dec) the switch error no longer depends on load (the count comes from the tempo),
  and load changes F1 by −0.003 (0.695 WITH vs 0.698 WITHOUT; WITH is better in 2 of 6 matches): noise level → **kept
  first** (team decision). The defending team's load lowers the chance of keeping the ball in the first 10 s.
- **Task 2:** load makes it slightly worse (8.53 WITH vs 8.39 WITHOUT, over 0–40 s; WITH is better in 1 of 6
  matches) → **kept anyway** (team decision, 10 Dec evening). The course's Task 2 question is how much future control
  effort "buys", so the submitted model must contain load to answer it; the cost is 0.14 percentage points.
- Load is only weakly related to the other variables. This is **prediction, not cause and effect**: "load doesn't
  help predict" doesn't mean "effort doesn't matter".

## 3. Problems and limitations (please read)

| # | Problem |
|---|---|
| 1 | **Task 1: no model clearly beats persistence on F1** (0.686 vs 0.685). Possession changes are very hard to foresee |
| 2 | **Task 1: the best switch count is still a baseline** (mean switches 1.96). No model wins both measures |
| 3 | **Task 1: the models predict too few changes** ("no change" in 74 % of windows for TT2; real: 18 %) |
| 4 | **Task 2: after about 20 s, the extra variables barely help**; forecasts get close to a simple model |
| 5 | **Only 6 matches, 5 with the same home team.** Results may not transfer fully to the hidden Codabench match |
| 6 | **Task 1: the penalty C is chosen by log-loss, not by the Codabench metrics.** C = 0.01 (the strongest penalty in the grid) wins. A wider grid (0.0003 to 1) does not help: log-loss is flat between 0.003 and 0.01, and choosing from the wider grid makes the scores worse (F1 0.686 → 0.683, switch error 2.46 → 2.56), so C stays 0.01. A strong penalty makes the model predict few changes (0.9 per window; real 2.8). Less penalty lowers the switch error (2.37 with C = 1) but also F1 (0.681): no C wins both |
| 7 | **Task 2 keeps load although it costs 0.14 points** (see "Physical load") |
| 8 | **The Codabench test leaderboard scores J03WPY, a training match.** With `final_weights.npz` its score there is in-sample. Trained without J03WPY, the final models (13 Dec) score on J03WPY: F1 0.611, switch error 2.04, control 4.25 / 8.82 / 9.92 / 11.51 (persistence there: 0.642 / 3.28 / 5.59 / 9.53 / 10.63 / 13.66) |

## 4. Run it yourself (one command, about 2 minutes)

You need:
- **Python 3.11** with **numpy 2.2.6** and **PyYAML 6.0.3**: the starting kit's `requirements.txt`, the same setup
  as the course video;
- the course's **`starting_kit_v2`** folder and the **`public_data`** folder, both from the Codabench page.

Then, from this folder:

```bash
python run_final.py --kit PATH/TO/starting_kit_v2 --data PATH/TO/public_data
```

(If both folders sit next to the repository folder, or you set the variables in `paths.py`, `python run_final.py`
is enough.)

**What it does:** it runs our final models on the public match with the starting kit, exactly as Codabench does, and
prints the scores. It trains nothing and changes no file.

**What you should see** (the end of the output):

```
  Task 1, possession
    Macro F1 ................................ 0.686   (higher = better)
    Switch-count error ...................... 2.28    (lower = better)
  Task 2, pitch control: error in percentage points (lower = better)
    0-10 s 3.87 | 10-20 s 7.70 | 20-30 s 8.33 | 30-40 s 8.62
```

**Why these numbers differ from the tables above:** the public match is one of our 6 training matches, so this run
only shows that **everything works**. It isn't a fair score. The tables above are the fair results.

### If something goes wrong

| Message | What to do |
|---|---|
| `a library is missing` | Install the starting kit's requirements: `python -m pip install -r PATH/TO/starting_kit_v2/requirements.txt` |
| `the starting kit was not found` / `the public data was not found` | Check the paths after `--kit` and `--data` |
| Scores slightly different from the ones above | Check you have Python 3.11 and numpy 2.2.6 |

## 5. Questions you may have

**Why are there so many Python files, if I only run one?**
Codabench requires separate files for each task (`forecast_model.py` for Task 1, `control_model.py` for Task 2,
`event_model.py` for Task 3). The other files are the steps that prepared, trained and tested the models.
`run_final.py` is the only one you need.

**Why are the numbers different from our TT2 report?**
TT2 tested on our own windows, which included stoppages. Codabench only uses windows with the ball in play for 40 s
before and after. Those are easier (persistence at 30–40 s: 18.3 → 13.3), so every model's numbers changed,
including the baselines.

**Why not just use the Codabench leaderboard to choose the model?**
The leaderboard uses one hidden match. Choosing by it would fit that one match (overfitting). We choose with the 6
matches, each left out once, and use Codabench only to check that the upload works.

**Where is the match data?**
Not in git: each match file is 350–420 MB, above GitHub's 100 MB limit, and it is course data. `run_final.py` only
needs the public match from the Codabench page. To retrain, use the folder `Bundesliga-6games-full-project-data` from
our team Drive, in one of two ways:
- put it (with `starting_kit_v2/` and `public_data/`) **next to the repository folder**, with these exact names; or
- leave it where it is (for example in Google Drive for desktop) and set `XGOATS_DATA_DIR` (and `XGOATS_KIT_DIR`,
  `XGOATS_PUBLIC_DIR`) in the terminal before running.

`python paths.py` prints the folders the scripts will use and whether they exist.

**Is this the TT2 code?**
The TT2 code as the team wrote it is in `reference_tt2/`. It's kept **only as a record** to compare before and
after. It was written before the starting kit came out (it uses scikit-learn and pandas). Don't run it.

**What is "load"?**
Physical effort: how much the players accelerated and decelerated in the last 40 s. Since 14 Dec it is computed
from positions smoothed with Savitzky-Golay (course, Week 2), as `submission/tt2_features.py` explains; before,
it was the `effort40` formula on raw positions, which measured mostly tracking noise.

## 6. Map of the folder (only if you're curious)

| Folder / file | What it is |
|---|---|
| `START_HERE.md` | This page |
| `run_final.py` | **The one file to run** |
| `paths.py` | Where the files outside git are (match data, starting kit, public data) |
| `figures/` | The graphs on this page |
| `submission/` | **What we upload to Codabench**: the final models (Task 1, Task 2, Task 3 baseline) and their weights |
| `RESULTS_TWO_STEP.md` | The final Task 1 model (two steps), its 4 variants, the zips and the checks |
| `RESULTS_TASK1.md`, `RESULTS_TASK2.md` | Every test and number, with the problems found |
| `RESULTS_PHASE1.md` | The Codabench setup checks (data identical, no future used) |
| `converter/` | Turns the 6 DFL matches into the Codabench format and checks them against the official data |
| `harness/` | Training, tests and experiments (`train_final.py` trains the final models; `check_final.py` tests them; `load_first.py` makes the load-first table) |
| `reference_tt2/` | The TT2 code and results, frozen as a record |
| `README.md`, `CHANGELOG.md` | For developers: full run steps, every change with its numbers |
