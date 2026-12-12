# Tests of 12 December (branch `elena-final-tests-2026-12-12`)

These are tests only. The submitted models in `submission/` are unchanged: the Task 1 model is from 10 Dec and the Task 2 model is S5 with load.

**Method.** The official Codabench windows are used: 6 DFL matches, 1,839 windows. Each match is left out once. Every setting is chosen inside the 5 training matches. The scores come from the kit's own scoring. "n/6" is the number of matches where the change is better.

**Reference.** All Task 1 tests start from **M1 = the 10 Dec model + pass in flight** (block B), with one penalty and threshold 0.50. M1 scores F1 0.688 and switch MAE 2.49.

**Lines on the charts:**
- staff baseline (starting kit): 0.599 / 2.33; Task 2: 10.17;
- persistence: 0.685 / 2.84; Task 2: 9.92.

## How to run

Run from `final_team_tech/`, with `XGOATS_KIT_DIR` set and the converted matches in `data_codabench/`.

```
python harness/build_phase8_features.py      # new variables -> outputs/windows_phase8/
python harness/build_load_measures.py        # Mila's L1-L3 -> outputs/windows/<m>_load.npz
python harness/phase8_task1_tests.py         # E1-E7
python harness/phase8_task1_tests2.py        # N1-N5, two-part model
python harness/phase8_task2_tests.py         # Task 2 load variants, control with offside
python harness/phase8_group_worth.py         # each group removed / load last -> outputs/phase8/groups.json
python harness/phase8_fair_group_selection.py   # -> outputs/phase8/fair_groups.json
python harness/make_phase8_figures.py        # figures/phase8_1_load_first.png, figures/phase8_3_other_tests.png
```

## Task 1, recipes (E1–E7, `harness/phase8_task1_tests.py`)

The predicted switches column is the mean number of possession changes the model predicts per window. The real mean is 2.84.

| Test | F1 | Switch MAE | Predicted switches |
|---|---|---|---|
| E1 M1 | 0.688 | 2.49 | 0.96 |
| E2 M1 without game state | 0.693 | 2.51 | 0.96 |
| E2 M1 + penalty per 10-s band | 0.691 | 2.59 | 0.83 |
| E2 without game state + penalty per band | 0.694 | 2.55 | 0.69 |
| E3 + projection (Task 2 variables) | 0.687 | 2.49 | — |
| E4 + free passing lanes (block D) | 0.687 | 2.50 | — |
| E5 fractional target | 0.689 | 2.47 | 0.92 |
| E6 threshold by horizon | 0.690 | 2.51 | 1.13 |
| E7 fractional target + threshold by horizon | 0.685 | 2.46 | 1.04 |

## Task 1, new variables (`submission/phase8_features.py`, `harness/phase8_task1_tests2.py`)

| Test | F1 | Switch MAE |
|---|---|---|
| N1 load of the last 10 s instead of 40 s | 0.688 | 2.55 |
| N1b the same from the kit's acceleration (Mila's L1) | 0.687 | 2.54 |
| N2 load 40 s + 10 s | 0.687 | 2.51 |
| N3 load of the pressing duel instead of team load | 0.689 | 2.56 |
| N3b team load + pressing duel | 0.689 | 2.51 |
| N4 + ball carrier's own space (Voronoi cell) | 0.689 | 2.51 |
| N5 control with offside instead of `control_P` | 0.688 | 2.50 |
| N5b `control_P` + control with offside | 0.688 | 2.51 |

**What N3 measures.** The pressing duel is the defenders inside the ball carrier's Andrienko pressure zone, plus the carrier. Their effort is taken over 40 s and over 10 s. This is NaN when nobody presses (43–51 % of windows).

**How the offside cut works.** An attacker in an offside position is left out of the Voronoi before the home share is computed. The attacker must be in the opponents' half and nearer the goal line than both the ball and the second-last opponent.

**Result.** No new variable changes F1 by more than 0.001, and every switch MAE is worse than M1's 2.49.

## Task 1, two-part model (`harness/phase8_task1_tests2.py`)

The model has two parts:
1. It predicts how many possession changes the window will have.
2. It places exactly that many changes in the 40 s, at the points where the M1 probabilities make them most likely. An exact search (dynamic programming) does this, so that the most seconds are right.

| Number of changes | F1 | Switch MAE |
|---|---|---|
| Ridge count model (mean) | 0.682 | 2.03 |
| Median regression (LAD) | 0.684 | 2.02 |
| Median of the training matches, no variables (2; 3 for J03WR9) | 0.684 | 2.02 |
| Constant 2 (not fair: chosen on all data) | 0.685 | 1.88 |

**The variables do not predict the number of changes.** The LAD count has correlation −0.15 with the real count in the left-out matches. The gain in switch MAE comes from predicting a typical number of changes (the median, 2) instead of about 1. The staff baseline (2.33) works the same way.

## Task 2 (`harness/phase8_task2_tests.py`)

Control MAE in pp for each 10-s band and over 0–40 s:

| Model | 0–10 | 10–20 | 20–30 | 30–40 | 0–40 | Better than no load |
|---|---|---|---|---|---|---|
| No load | 3.92 | 8.24 | 9.87 | 11.53 | 8.39 | — |
| Load of the last 40 s (current final) | 3.94 | 8.32 | 10.14 | 11.72 | 8.53 | 1/6 |
| Load of the last 10 s, from positions | 3.89 | 8.20 | 9.99 | 11.66 | 8.43 | 3/6 |
| Load of the last 10 s, ball in play (kit acceleration = Mila's L1) | 3.89 | 8.13 | 9.92 | 11.55 | **8.37** | 3/6 |
| Load 40 s + 10 s (ball in play) | 3.92 | 8.18 | 10.17 | 11.65 | 8.48 | 2/6 |
| No load + control with offside | 3.93 | 8.26 | 9.89 | 11.54 | 8.40 | 1/6 |
| Load 10 s + control with offside | 3.89 | 8.21 | 10.01 | 11.68 | 8.45 | 3/6 |

The last-10-s load (ball in play) is the best measure, but the gain over no load is small: 0.02 pp, better in 3 of 6 matches.
