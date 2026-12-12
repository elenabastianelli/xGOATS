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

> **Correction (12 Dec, late evening; `RESULTS_TWO_STEP.md`, section 5).** The −0.15 is an artifact of leaving each match out: a constant count (the training median) gets −0.16 too, because the median moves with the left-out match (3 when J03WR9 is left out, 2 otherwise). The LAD on many variables does not beat the median, but one variable does: the tempo of the last 10 minutes (count = k × changes per minute of play), switch MAE 1.86 vs 2.02. This is the count of the final Task 1 model.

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

## Evening of 12 Dec: possession target, contact, offside, fewer groups

### How the possession target is assigned (`harness/phase8_possession_check.py`)

The check covers 458 possession changes inside the long in-play spells.

- **The flag changes at the touch.** At the change frame, the nearest player of the team that wins the ball is 0.6 m from it (median). The nearest player of the team that loses it is 2.4 m away.
- **The delay is small.** In 89 % of changes, a player of the new team was already nearest to the ball (within 2 m) just before the flag. That lead is 0.2 s at the median and 0.7 s at the 90th percentile. This is negligible at the 1-s scale of the forecast, so there is nothing to add for it.
- **Most changes happen on a moving ball.** In 64 % of changes the ball moves faster than 5 m/s: an interception or a loose pass, not a duel with the ball at the feet.
- **Window rule.** Windows are cut so that the ball stays in play for the 40 s after the cutoff (and the 40 s before). So the target never contains a throw-in, foul, offside or goal. The ball variables `near_touchline`, `near_goalline` and `out_soon` describe a ball about to go out, which never happens inside a window.

### Contact with the ball, in football terms (`harness/phase8_task1_tests3.py`, football check)

| At the cutoff | Share of windows | A change within 2 s | Within 10 s | Other team on the ball at 40 s |
|---|---|---|---|---|
| All windows | 100 % | 11 % | 37 % | 41 % |
| Opponent nearest to the ball (< 2 m) | 3 % | 63 % | 90 % | 42 % |
| An opponent within 2 m of the carrier | 12 % | 32 % | 67 % | 39 % |
| Nearest opponent 2–5 m from the carrier | 27 % | 20 % | 51 % | 40 % |
| Nearest opponent > 5 m from the carrier | 61 % | 3 % | 26 % | 41 % |

Contact strongly predicts a change in the next seconds. By 40 s it predicts nothing: the other team has the ball in about 41 % of windows whatever the situation at the cutoff.

### Task 1 tests (reference M1 = 0.688 / 2.49)

| Test | F1 (better than M1 in n/6) | Switch MAE (n/6) | Predicted switches |
|---|---|---|---|
| R1 without proximity & pressing, support area, ball movement | **0.694** (5/6) | 2.50 (2/6) | 0.79 |
| R2 without the 3 out-of-play ball variables only | 0.691 (3/6) | 2.45 (5/6) | 0.95 |
| K1 + contact with the ball | 0.688 (3/6) | 2.48 (5/6) | 1.02 |
| K2 load of the 3 opponents nearest the carrier, last 10 s, instead of team load | 0.689 (4/6) | 2.56 (1/6) | 1.01 |
| K2b team load + the same | 0.688 (4/6) | 2.50 (3/6) | 1.00 |
| K2c 3 nearest opponents, 40 s, instead of team load | 0.692 (4/6) | 2.54 (3/6) | 1.03 |
| K3 + offside position of teammates | 0.687 (1/6) | 2.45 (6/6) | 0.99 |
| K4 K1 + K2b + K3 | 0.686 (1/6) | 2.48 (3/6) | 1.09 |
| R2 + K3 | 0.688 (3/6) | **2.44** (6/6) | 1.01 |
| R2 + K1 + K3 | 0.689 (4/6) | 2.46 (3/6) | 1.07 |
| R1 + K3 | 0.692 (6/6) | 2.49 (2/6) | 0.88 |

**About R1.** The three groups were removed after seeing these results on all 6 matches, so 0.694 is a little optimistic. Group selection done inside the training matches only gave 0.669–0.673.

**About R2.** R2 follows from the window rule, not from the results.

**About K3.** Teammates are in an offside position in 21 % of windows. Within 30 m of the ball the share is 4 %, and among the free passing options it is 1.5 %.

### Correction: the two "last 10 s" load measures (Task 2)

Ours (`effort10_*`) and Mila's L1 are the same sum of |acceleration|. The 40 s before every cutoff are always in play, so dead-ball frames play no part. The two measures differ in only 20 windows: 10 in J03WMX and 10 in J03WQQ, both for the away team. There the tracking has a position jump of one player. Ours drops the jump; the kit's acceleration keeps it, which adds 2 to 14 to the load.

Those 20 windows alone move the Task 2 MAE from 8.43 (ours) to 8.37 (kit). So "last 10 s" is no better than "no load" (8.39). The robust result is that the 40-s load is worse than no load (8.53, worse in 5/6).

### Merckx et al. 2021 (`../State-of-the-art/merckx-mlsa21-pressing.pdf`)

- **Lane width.** The paper gives d/4 under 10 m and 5 m above (App. A, note 3, p. 14). Our code matches, including the jump at 10 m.
- **Our own choices.** The 40 m radius, the 3 m "free" distance and "blocked = at least one opponent in the lane" are not in the paper. The paper treats every teammate as an option and counts the defenders in the lane. Its only 3 m feature is the number of defenders within 3 m of the ball.
- **Pressing thresholds in the paper (§3.1).** A pressing frame needs all of these:
  - the nearest defender within 4 m of the ball;
  - the nearest attacker within 1.5 m, and closer to the ball than any defender;
  - Andrienko pressing intensity above 35;
  - pitch control near the ball of at least 0.5;
  - the nearest defender's speed above 1 m/s.

## Mixes with the staff baseline (`harness/build_staff_features.py`, `harness/phase8_hybrid.py`)

The staff baseline is the starting kit's model: 44 summaries of the last 40 s in 4 blocks of 10 s, Ridge with α = 10, Home if ≥ 0.5. "Near 0.5" is the share of seconds whose forecast is within 0.1 of the threshold.

| Model | F1 | Switch MAE | Predicted switches | Near 0.5 |
|---|---|---|---|---|
| S0 staff baseline, kit recipe (α = 10) | 0.599 | 2.33 | 1.22 | 0.22 |
| S0b the same, α chosen inside the training matches | 0.539 | 2.45 | 0.55 | 0.58 |
| H1 staff + our variables (linear, Home view) | 0.618 | 2.35 | 0.84 | 0.40 |
| H1o staff recipe, our variables only | 0.664 | 2.44 | 1.00 | 0.24 |
| L1 our variables, linear on the kept share | 0.690 | 2.51 | 0.67 | 0.27 |
| O our model, R2 + offside (logistic) | 0.688 | 2.44 | 1.01 | 0.24 |
| O+S our model + the staff variables | 0.629 | 2.29 | 1.53 | 0.19 |

**The staff's switch counts carry no information about the window.**
- Shuffling the staff's predicted counts across windows gives the same MAE: 2.333 against 2.334.
- The correlation between predicted and real counts is +0.07 for the staff model and +0.13 for ours.
- The staff's lower MAE comes from predicting more changes (1.22 against 1.01) and fewer windows with none (34 % against 59 %). That follows from a weak penalty: with α chosen inside the training matches, the same model gives 2.45.

**O+S beats the staff baseline on both metrics** (F1 in 5/6 matches, MAE in 4/6). It does so by the same mechanism, more changes from noisier forecasts, and it loses 0.06 F1 against our model. The two-part model (0.684 / 2.02) is better than O+S on both metrics.
