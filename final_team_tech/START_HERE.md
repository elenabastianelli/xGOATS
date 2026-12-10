# xGOATs final Team Tech: start here

**You don't need to open any Python file.** This page explains what we did, the results, and how to run the final
models with **one command**.

> **Good to know before you start**
> - **The run is a check, not a score.** `run_final.py` uses the public match, which is one of our 6 training
>   matches. Its scores only show that everything runs; they aren't a fair score. The fair results are in section 2.
> - **You can run the models, but retraining them only works on Mila's computer.** The training scripts look for the
>   match data in Mila's folders. You don't need to retrain anything to check our work; if you want to, ask Mila.
> - **Task 3 (shots and fouls, optional): official baseline, not developed.** We always answer "no shot, no foul".

## 1. What we did, in 5 lines

1. We took our **Team Tech 2 models** and moved them to the **Codabench rules**: only NumPy, the official data
   format, and the official forecast windows (40 s with the ball in play before and after each cutoff).
2. We checked that our data is **identical** to the official public data and that our models **never use the future**.
3. **Task 1 (possession):** we tested the ideas from our plan (tuning, other models, lagged variables). Final model:
   **logistic regression, one per second, the TT2 variables WITH load + 3 lagged variables**.
4. **Task 2 (pitch control):** final model: **the TT2 Ridge WITHOUT load** (step S4 of the TT2 table), with a smooth
   line between the 40 one-second forecasts.
5. **Task 3 (shots and fouls, optional):** we use the official baseline (always "no shot, no foul"). Not developed.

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
| **FINAL model** (logistic + 3 lagged variables, WITH load) | **0.686** | 2.46 |

**In words:** the final model keeps the best F1 and counts possession changes better than TT2 (2.46 vs 2.60).

### Task 2, pitch control (error in percentage points, lower = better)

![Task 2 results](figures/task2_results.png)

| Model | 0–10 s | 10–20 s | 20–30 s | 30–40 s |
|---|---|---|---|---|
| Persistence (baseline: control stays as now) | 5.13 | 9.69 | 11.56 | 13.30 |
| Staff baseline (from the starting kit) | 5.14 | 9.98 | 12.39 | 13.18 |
| TT2 model (Ridge, WITH load) | 3.96 | 8.32 | 10.14 | 11.72 |
| **FINAL model** (Ridge, WITHOUT load, smooth output) | **3.92** | **8.24** | **9.87** | **11.53** |

**In words:** the final model beats both baselines and TT2 in every time band.

### Physical load (the TA's feedback)

![Load with and without](figures/load_with_without.png)

- **Task 1:** load helps a little (switch error 2.46 WITH vs 2.54 WITHOUT, better in 6 of 6 matches) → **kept**.
- **Task 2:** load makes it slightly worse (8.53 WITH vs 8.39 WITHOUT, over 0–40 s) → **removed**.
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
| 6 | The Task 1 penalty setting was chosen at the edge of the tested range (C = 0.01) |

## 4. Run it yourself (one command, about 2 minutes)

You need:
- **Python 3.11** with **numpy 2.2.6** and **PyYAML 6.0.3**: the starting kit's `requirements.txt`, the same setup
  as the course video;
- the course's **`starting_kit_v2`** folder and the **`public_data`** folder, both from the Codabench page.

Then, from this folder:

```bash
python run_final.py --kit PATH/TO/starting_kit_v2 --data PATH/TO/public_data
```

(If both folders sit next to this folder, `python run_final.py` is enough.)

**What it does:** it runs our final models on the public match with the starting kit, exactly as Codabench does, and
prints the scores. It trains nothing and changes no file.

**What you should see** (the end of the output):

```
  Task 1, possession
    Macro F1 ................................ 0.678   (higher = better)
    Switch-count error ...................... 2.88    (lower = better)
  Task 2, pitch control: error in percentage points (lower = better)
    0-10 s 3.92 | 10-20 s 7.66 | 20-30 s 8.31 | 30-40 s 8.63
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
Not here: the files are too big for GitHub (and it's course data). `run_final.py` only needs the public match from
the Codabench page.

**Is this the TT2 code?**
The TT2 code as the team wrote it is in `reference_tt2/`. It's kept **only as a record** to compare before and
after. It was written before the starting kit came out (it uses scikit-learn and pandas). Don't run it.

**What is "load"?**
Physical effort: how much the players accelerated and decelerated in the last 40 s (the official `effort40`).

## 6. Map of the folder (only if you're curious)

| Folder / file | What it is |
|---|---|
| `START_HERE.md` | This page |
| `run_final.py` | **The one file to run** |
| `figures/` | The graphs on this page |
| `submission/` | **What we upload to Codabench**: the final models (Task 1, Task 2, Task 3 baseline) and their weights |
| `RESULTS_TASK1.md`, `RESULTS_TASK2.md` | Every test and number, with the problems found |
| `RESULTS_PHASE1.md` | The Codabench setup checks (data identical, no future used) |
| `converter/` | Turns the 6 DFL matches into the Codabench format and checks them against the official data |
| `harness/` | Training, tests and experiments (`train_final.py` trains the final models; `check_final.py` tests them) |
| `reference_tt2/` | The TT2 code and results, frozen as a record |
| `README.md`, `CHANGELOG.md` | For developers: full run steps, every change with its numbers |
