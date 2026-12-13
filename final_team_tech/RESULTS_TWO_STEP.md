# Task 1 final model: the two-step model (12 Dec, branch `elena-two-step-variants-2026-12-12`)

The final Task 1 model replaces the 10 Dec model (logistic regression, one per second, threshold 0.5). Task 2 and
Task 3 do not change. All numbers come from the 6 matches, each one left out once, with every choice made inside the 5
training matches, scored with the kit's metrics.

## 1. The model in three parts

**ŷ = decode(q(x), N(x))**

| Part | Question | How |
|---|---|---|
| A, "where" | Which seconds is the team on the ball at the cutoff likely to lose? | 40 logistic regressions, one per second. q_b = probability that this team has the ball for most of second b |
| B, "how many" | How many possession changes will the next 40 s have? | N = round(k × tempo). Tempo = possession changes per minute of play over the last 10 minutes before the cutoff. k is fitted on the training windows (median regression through the origin, k = 0.442 on all 6 matches) |
| C, decoding | Which keep/lose sequence? | Of all 40-second sequences with exactly N changes, the one that is right on the most seconds on average according to q (exact search, dynamic programming). Each second → 25 frames |

**Why two parts:** the 10 Dec model, and M1 (10 Dec + pass in flight), predict about 1 change per window, while the real
average is 2.84. Their switch-count error is about 2.5. Part A is good at "where" and poor at "how many". Part B, with
one variable, is good at "how many": the pace of the match carries over to the next 40 s.

**Code.** `submission/two_step.py` holds every step: tempo, carrier role, design matrix, probabilities, decoding.
Training (`harness/train_two_step.py`) and Codabench (`submission/forecast_model.py`) call the same functions.

### Part A, the variables, in this order

1. **Load first:** `effort_P`, `effort_D` (effort40 of the team on the ball and of the defending team; staff feedback).
2. **The other 24 variables, summed up in 6 principal components** (64 % of their variance). The components are
   computed on the training windows only. Their main loadings in the final weights:

   | Component | Main variables | In words |
   |---|---|---|
   | PC1 | flight_margin, ball_free, ball_in_flight, reach_margin_path, flight_receiver_dist | ball in flight or free, and who reaches it first |
   | PC2 | ball_speed, ball_in_flight, ball_x, proximity_ratio (−) | fast ball high up the pitch, few players near it |
   | PC3 | time_since_switch, poss_share_60s, switches_40s (−), poss_share_300s | stable possession |
   | PC4 | near_touchline (−), ball_y_abs (−), out_soon (−) | ball central vs near the touchline |
   | PC5 | switches_120s (−), control_P (−), switches_40s (−) | few recent changes, little pitch control |
   | PC6 | pressure_change_3s, pressure_carrier, flight_lane_opp (−) | pressure on the carrier rising |

   The 24 variables: game state (5), zone and control (3), proximity and pressing (2), support area, ball movement (5),
   change over the last 3 s (3), pass in flight (5).
3. **The ball carrier's role**, from the mean positions of the last 5 minutes:
   - `carrier_depth`: rank among the outfield team-mates towards the goal attacked (0 = deepest, 1 = most advanced);
   - `carrier_is_gk`: the goalkeeper is the player farthest from his team's median x;
   - `carrier_width`: |mean y| / 34 m.

   Check against the DFL PlayingPosition of the 6 matches: goalkeeper right in 100 % of cases. Mean depth is 0.16 for
   defenders, 0.56 for midfielders and 0.95 for forwards; correlation with the DFL order is 0.82.

**What the official weights say** (standardised coefficients, mean of seconds 1–10 → seconds 31–40):
- The more advanced the carrier, the lower the chance of keeping the ball (−0.34 → −0.07). This matches the
  descriptive table: forwards keep the ball 5 s later in 60 % of cases, defenders in 93 %.
- A higher load of the defending team lowers the chance of keeping it in the first 10 s (−0.20 → +0.08).
- Stable possession (PC3) raises it over the whole 40 s (+0.28 → +0.20).
- Ball in flight or free, when the team on the ball reaches it first (PC1), raises it at first (+0.37 → 0.00).

### Part B, the tempo

Only frames with the ball in play and known possession (1 or 2) count. A change is counted only between two consecutive
counted frames, so "possession unavailable" (0) never creates a change. None of our 6 matches has 0. With less than
half a minute of play in the last 10 minutes, the training median of the tempo is used (4.89 changes per minute).

## 2. Results: the 4 variants

Penalty C of part A: chosen inside the training matches by log-loss (grid 0.01 / 0.1 / 1, as in `train_final.py`).
PCA: 6 components, the number chosen inside the training matches in 5 of 6 folds on 12 Dec.

| Model | F1 ↑ | switch error ↓ | changes predicted | F1 better than staff | error better than staff |
|---|---|---|---|---|---|
| Staff baseline | 0.599 | 2.33 | 1.2 | – | – |
| Persistence | 0.685 | 2.84 | 0 | – | – |
| M1 = 10 Dec + pass in flight | 0.688 | 2.49 | 0.96 | – | – |
| Two steps, count = training median (12 Dec) | 0.684 | 2.02 | 2 or 3 | 6/6 | 5/6 |
| **pca_role_load (official)** | **0.695** | **1.86** | 2.37 | 6/6 | 6/6 |
| pca_role_noload | 0.698 | 1.86 | 2.37 | 5/6 | 6/6 |
| full_role_load | 0.688 | 1.86 | 2.37 | 6/6 | 6/6 |
| full_role_noload | 0.687 | 1.86 | 2.37 | 6/6 | 6/6 |

By match (F1 / switch error):

| | J03WMX | J03WOH | J03WOY | J03WPY | J03WQQ | J03WR9 |
|---|---|---|---|---|---|---|
| Staff baseline | 0.586 / 2.43 | 0.577 / 3.59 | 0.523 / 2.58 | 0.600 / 2.71 | 0.565 / 2.11 | 0.578 / 1.62 |
| **pca_role_load** | 0.652 / 2.39 | 0.645 / 2.69 | 0.670 / 1.69 | 0.611 / 2.04 | 0.676 / 1.64 | 0.630 / 1.18 |
| pca_role_noload | 0.654 / 2.39 | 0.651 / 2.69 | 0.665 / 1.69 | 0.599 / 2.04 | 0.681 / 1.64 | 0.635 / 1.18 |
| full_role_load | 0.612 / 2.39 | 0.663 / 2.69 | 0.640 / 1.69 | 0.620 / 2.04 | 0.685 / 1.64 | 0.632 / 1.18 |
| full_role_noload | 0.613 / 2.39 | 0.651 / 2.69 | 0.642 / 1.69 | 0.611 / 2.04 | 0.689 / 1.64 | 0.633 / 1.18 |

**How to read it**

- **The switch error is the same for all 4 variants.** Part B does not depend on part A, and the decoding always gives
  exactly N changes. The variants differ only in where the changes are placed.
- **PCA vs 26 variables:** +0.008 F1 overall, but better in only 2 of 6 matches: J03WMX (+0.040) and J03WOY (+0.030).
  It is worse in the other 4 (by 0.005–0.018).
- **Load:** with PCA, −0.003 F1 (better in 2 of 6 matches); with the 26 variables, +0.0005 (2 of 6). Load is kept in the
  official model by team decision, as the first columns: the course asks what effort buys. Its effect on Task 1 is at
  the level of match-to-match noise.
- **Role:** +0.0013 to +0.0015 F1 on 12 Dec (3 or 4 of 6 matches); noise level. It stays in the model because it is
  readable in football terms (see the coefficients above).
- The macro F1 is computed on all windows together, so the large matches (J03WMX 442 windows, J03WQQ 428) weigh more.

## 2b. The staff baseline AS SHIPPED, and single-match F1 (added 12 Dec, late evening)

**Two staff baselines.** "Staff baseline" in section 2 is the kit's recipe (`starting_kit_v2/train.py`, Ridge,
alpha 10) **retrained by us** on the 5 training matches of each fold. The baseline on the leaderboard is the kit's
`submission/` **as shipped**: the same recipe trained on the first half of J03WMX only. The two models are not the
same. The shipped one scores 0.6556 / 2.19 on J03WPY, exactly the `ericjliu` row of the Model Testing leaderboard; the
retrained recipe scores 0.600 / 2.71 there.

The shipped baseline, run with the kit's ingestion on every match, against our official model (each match left out
once) and persistence:

| Match | Shipped baseline F1 / error | Official two-step F1 / error | Persistence F1 |
|---|---|---|---|
| J03WMX | 0.817 / 2.41 (its training match) | 0.652 / 2.39 | 0.687 |
| J03WOH | 0.511 / 3.46 | **0.645 / 2.69** | 0.621 |
| J03WOY | 0.393 / 3.18 | **0.670 / 1.69** | 0.647 |
| J03WPY (Model Testing) | **0.656** / 2.19 | 0.611 / **2.04** | 0.642 |
| J03WQQ | 0.637 / 1.77 | **0.676 / 1.64** | 0.663 |
| J03WR9 | 0.412 / 2.39 | **0.630 / 1.18** | 0.594 |
| Mean of the 5 matches it did not see | 0.522 | 0.646 | 0.633 |

- On the 5 matches it did not see, the shipped baseline is very uneven: F1 from 0.39 to 0.66. Ours goes from 0.61 to
  0.68. We beat it on F1 in 4 of 5 matches and on the switch error in 5 of 5.
- J03WPY is its best unseen match. There it beats our F1 (0.656 vs 0.611) but not our switch error (2.19 vs 2.04).
- The Final Evaluation scores a seventh, hidden match, not J03WPY. The mean over matches the model has not seen is the
  best guide for that match. The spread is large for any model.

**Pooled F1 vs single-match F1.** The leaderboard computes the macro F1 on one match. The 0.695 in section 2 is
computed on the windows of all 6 matches pooled, and it is higher than the F1 of every single match: 0.611–0.676 for
our model, 0.523–0.600 for the retrained recipe. Compare leaderboard numbers with the single-match column, not with
0.695.

**How many changes to place (check, official variant, each match left out once).** N = round(λ × k × tempo):

| λ | 0 (no change) | 0.25 | 0.5 | 0.75 | 1 (official) | 1.25 |
|---|---|---|---|---|---|---|
| Switch error | 2.84 | 2.45 | 2.11 | 1.94 | **1.86** | 1.92 |
| F1, mean of the 6 matches | 0.649 | 0.644 | 0.649 | 0.648 | 0.647 | 0.646 |
| F1 on J03WPY | 0.644 | 0.613 | 0.609 | 0.622 | 0.611 | 0.610 |

The single-match F1 hardly depends on how many changes are placed. Placing them costs nothing on average and divides
the switch error by 1.5. On a single match, F1 stays close to persistence (mean +0.005).

## 3. The packages and the checks (all local)

`harness/make_two_step_packages.py` builds one zip per variant in `outputs/packages/` (not in git). Every zip has the
same code; `task1_two_step.npz` says which variant it is. The zips trained without J03WPY are trained without it for
**both** tasks: their Task 2 weights come from `python harness/train_final.py --exclude J03WPY`. Each zip was run with
the kit's own ingestion program on the public match, and the zips trained without J03WPY also on J03WPY.

Task 2 is the same in the 4 zips of each group:
- on J03WMX: 3.93 / 7.71 / 8.32 / 8.61 for the 6-match zips, and 3.93 / 7.66 / 8.17 / 8.51 for the zips without J03WPY;
- on J03WPY, zips without J03WPY: 4.28 / 8.79 / 9.90 / 11.50, as on 10 Dec.

**13 Dec:** Task 2 now starts from the kit's exact control (`RESULTS_TASK2.md`, last section); zips rebuilt, Task 1
unchanged. Task 2 on J03WMX: 3.87 / 7.70 / 8.33 / 8.62 (6-match zips), 3.87 / 7.65 / 8.18 / 8.52 (without J03WPY); on
J03WPY (without J03WPY): 4.25 / 8.82 / 9.92 / 11.51, equal to the left-out score of the test.

| Zip | For | J03WMX (public, in-sample*) F1 / error | J03WPY (Model Testing match) F1 / error |
|---|---|---|---|
| `pca_role_load.zip` (official) | Final Evaluation | 0.686 / 2.28 | in-sample |
| `pca_role_noload.zip` | Final Evaluation | 0.683 / 2.28 | in-sample |
| `full_role_load.zip` | Final Evaluation | 0.685 / 2.28 | in-sample |
| `full_role_noload.zip` | Final Evaluation | 0.683 / 2.28 | in-sample |
| `pca_role_load_without_J03WPY.zip` | Model Testing | 0.684 / 2.26 | **0.611 / 2.04** |
| `pca_role_noload_without_J03WPY.zip` | Model Testing | 0.680 / 2.26 | 0.599 / 2.04 |
| `full_role_load_without_J03WPY.zip` | Model Testing | 0.692 / 2.26 | 0.620 / 2.04 |
| `full_role_noload_without_J03WPY.zip` | Model Testing | 0.689 / 2.26 | 0.611 / 2.04 |

\* J03WMX is a training match of all 8 zips: these numbers only show that the zips run.

The J03WPY scores of the zips trained without J03WPY are equal to the left-out scores in section 2. So the package
does exactly what was measured. J03WPY is our hardest match: all 4 variants are below their average there.

**Acceptance checks** (`harness/check_final.py`, official weights): PASS.
- Training = Codabench: 0 of 870,000 Task 1 labels differ (J03WMX and J03WQQ, the kit's ingestion vs the window table).
- At 41 tricky cutoffs, every variable (including pass in flight, role and tempo) and every output stays the same when
  the future is scrambled or the match is cut.
- Formats are right, calls are repeatable, and nothing is kept between calls.

`run_final.py` (public match): Task 1 0.686 / 2.28 (was 0.678 / 2.88 with the 10 Dec model); Task 2 unchanged.

**Numpy warnings on a Mac.** On Apple-chip Macs, numpy 2.2 prints "overflow / divide by zero encountered in matmul"
during training. The warnings are false: all numbers are finite, coefficients are below 2, and the same product
computed another way differs by 2e-15. Codabench runs on Linux.

## 4. Choosing among the variants on the leaderboard: a warning

The Codabench leaderboard keeps one row per account: always the **last** submission. A submission scores one match.
Between our variants the differences are 0.003–0.01 F1, and they change sign from match to match (table above). One
match cannot tell them apart. Picking the variant with the best leaderboard score would be choosing on the test match.
The official variant was chosen beforehand, on the 6 matches. The other variants are for comparison (for example the
effect of load), and any leaderboard result is reported apart from the numbers above.

## 5. Correction to `RESULTS_PHASE8.md`

The 12 Dec page says the LAD count "has correlation −0.15 with the real count in the left-out matches", so "the
variables do not predict the number of changes". The −0.15 is an artifact of leaving each match out:
- a **constant** count, the training median, also gets −0.16;
- the training median moves with the left-out match: it is 3 when J03WR9, the slowest match, is left out, and 2
  otherwise.

What holds: the LAD on many variables does not beat the median (2.02). The tempo of the last 10 minutes does overall: 1.86 vs
2.02, with large gains in J03WOY (2.13 → 1.69) and J03WR9 (2.00 → 1.18). By match it is better than the median in 3
of 6 matches; the median is better in J03WMX (2.09 vs 2.39), J03WPY (1.98 vs 2.04) and J03WQQ (1.57 vs 1.64).

## 6. How to run (from `final_team_tech/`, Python 3.11 + numpy 2.2.6)

```bash
python harness/build_t1_extra.py                 # pass in flight (already in outputs/ if built before)
python harness/build_two_step_features.py        # tempo + carrier role for every window (a few minutes)
python harness/train_two_step.py --evaluate      # section 2 (a few minutes)
python harness/train_two_step.py                 # weights on all 6 matches -> submission/task1_two_step.npz
python harness/train_two_step.py --exclude J03WPY
python harness/make_two_step_packages.py         # the 8 zips + local kit runs (about 5 minutes)
python harness/check_final.py                    # acceptance checks (about 1.5 minutes)
python run_final.py                              # the one-command check on the public match
```

## 7. Test, 13 Dec: more football information in part A, with PCA (not adopted)

Elena's list: 37 new variables (`submission/t1_football_features.py`, built by `harness/build_football_features.py`
on the kit's own `prefix()`). "Half" means what `predict()` receives: the history holds the current half only.
- duels: age of the last duel, share of the duels of the half won by each team, duels in the last 10 / 20 / 30 s,
  duels of the last 30 s that changed possession;
- age of the last clearance; the last ball claim (age, team);
- per team, in the half: share of high passes, of long passes and of short passes; shots; possession share;
- the last cross (age, team), the last goalkeeper throw-out or punt (age, team), the last dribble (age, team,
  successful or not). Codabench's events do not say "cross": a Play with `Rotation` or `FlatCross = true`; on the raw
  DFL files this finds all 123 crosses plus 34 other passes;
- per team: corners, and free kicks taken beyond the attacking three-quarter line (ball position from tracking);
- shape: length, width and orientation of the main axis of each team (already built for blocks E / E2), and the area
  of the convex hull of the outfield players.

Parts B and C do not change, so the switch error stays 1.86. Each match left out once, kit scoring:

| Part A | Pooled F1 | Mean single-match F1 | J03WMX | J03WOH | J03WOY | J03WPY | J03WQQ | J03WR9 | Better than official |
|---|---|---|---|---|---|---|---|---|---|
| Persistence | 0.685 | 0.642 | 0.687 | 0.621 | 0.647 | 0.642 | 0.663 | 0.594 | |
| **Official** (PCA of the 24, 6 components) | 0.695 | 0.647 | 0.652 | 0.645 | 0.670 | 0.611 | 0.676 | 0.630 | |
| PCA of the 24 + 37, 6 components (43 % of the variance) | 0.691 | 0.646 | 0.641 | 0.657 | 0.659 | 0.619 | 0.675 | 0.624 | 2 / 6 |
| Same, components chosen inside the training matches | (chose 6 in every fold: same row) | | | | | | | | |
| Official + separate PCA of the 37 (2 components chosen) | 0.694 | 0.644 | 0.659 | 0.641 | 0.661 | 0.601 | 0.677 | 0.625 | 2 / 6 |
| Official + screened new variables, no PCA | 0.698 | 0.652 | 0.684 | 0.649 | 0.666 | 0.621 | 0.673 | 0.621 | 3 / 6 |
| Screened new variables inside the PCA of the 24 | 0.693 | 0.646 | 0.655 | 0.645 | 0.664 | 0.605 | 0.684 | 0.623 | 3 / 6 |

"Screened" = the new variables that, on their own, rank "the team on the ball loses it within 5 s" with
|AUC − 0.5| ≥ 0.10 in the training windows, in the same direction in every training match (chosen again in each
fold). They are almost always `width_P`, `hull_area_P`, `duels_10s`, `duels_20s`. The 0.10 was fixed before running;
with 0.05 / 0.08 / 0.12 / 0.15 the mean single-match F1 is 0.653 / 0.651 / 0.651 / 0.645, better than the official
model in 3 / 2 / 2 / 1 matches. No robust gain.

Why:
- Each variable alone (AUC, all 1,839 windows, 0.5 = no information): the strongest new ones are `width_P` 0.27 and
  `hull_area_P` 0.29 (a spread-out team on the ball loses it less), then `duels_10s` 0.62 and `length_D` 0.62. The
  official variables are stronger (`reach_margin_path` 0.15, `proximity_ratio` 0.23, `ball_x` 0.71), and
  `width_P` / `hull_area_P` overlap with them (correlation 0.49 / 0.45 with `time_since_switch`, 0.41 / 0.43 with
  `support_area`).
- The rare events (a cross in the last 30 s in 11 % of the windows, a goalkeeper distribution in 13 %, a clearance or
  a dribble in 4 %) and the totals of the half (shots, corners, free kicks, pass shares) have AUC 0.48–0.52, with a
  direction that changes from match to match.
- PCA keeps the directions in which the variables vary most; it does not look at the target. With 61 variables the
  first 6 components keep 43 % of the variance (64 % with the 24) and are taken by the new variables that vary
  together, not by the risk of losing the ball.

How to run (from `final_team_tech/`): `python harness/build_football_features.py` (seconds), then
`python harness/phase9_task1_football_pca.py` (about 30 s) → `outputs/phase9/task1_football_pca.json`.

### 7b. The 37 variables one at a time (13 Dec, Elena)

`harness/phase9_task1_football_one_by_one.py`: the official model + ONE new variable as an extra standardised column
(no PCA), each match left out once, C chosen inside the training matches. Three FAKE variables (random numbers) are
the control. Official: mean single-match F1 0.6473.

- **`long_pass_share_P`** (share of long passes among the passes of the team on the ball, in the half so far):
  0.6613 (+0.014), better in 5 of 6 matches (J03WMX +0.035, J03WOH +0.029, J03WOY −0.012, J03WPY +0.015,
  J03WQQ +0.001, J03WR9 +0.017); J03WPY 0.626. Gains at 20–30 s (0.642 → 0.653) and 30–40 s (0.569 → 0.598).
  Raw rates: the team on the ball loses it within 5 s in 16 % / 23 % / 31 % of the windows when its long-pass share is
  below 5 % / 5–12 % / above 12 %. Its coefficient says the same at every horizon (more long passes, less keeping).
- Next: `gk_dist_team` +0.005 (3/6), `short_pass_share_P` +0.004 (5/6), `gk_dist_age` +0.004 (4/6); all the
  others between +0.002 and −0.015 (`poss_share_half_P`, the worst). The fake variables: −0.001 to 0.000.
- **Choosing on the training matches only** (part 2: in each fold, the variable with the best mean F1 over the 5
  training matches, each left out in turn, then scored on the left-out match): `long_pass_share_P` is chosen in 5 of 6
  folds (`gk_dist_team` when J03WMX is left out). Mean single-match F1 0.6544 vs 0.6473, better in 4 of 6 matches.
  This is the honest estimate of "keep the best variable": +0.007.

### 7c. The 4 variants with Elena's new variables (13 Dec)

`harness/phase9_task1_four_models_plus.py`. New columns next to part A (no PCA unless said):
- `plus_all` (8): long and short pass shares of both teams, `clearances_5min` (clearances of the last 5 minutes,
  new), `d_behind_ball` and `p_ahead_ball` (players behind / ahead of the ball line, block E), `goal_diff_P` (goal
  difference of the current half for the team on the ball, new; goals found in the tracking from the restarts at the
  centre spot: 14 of the 16 goals, the other 2 have no restart after them; first-half goals are not known in the
  second half, because `predict()` receives one half);
- `plus_P` (6): the same without the two shares of the team without the ball;
- `plus_pass_P` (2): long and short pass share of the team on the ball;
- `plus_long` (1): `long_pass_share_P` only.

Mean single-match F1, each match left out once (better than its base, of 6; J03WPY):

| Base | Base | + plus_all | + plus_P | + plus_pass_P | + plus_long |
|---|---|---|---|---|---|
| pca_role_load (official) | 0.6473 (PY 0.611) | 0.6455 (4; 0.589) | 0.6554 (4; 0.603) | 0.6595 (4; 0.625) | **0.6613 (5; 0.626)** |
| pca_role_noload | 0.6474 (0.599) | 0.6466 (3; 0.602) | 0.6514 (4; 0.615) | 0.6587 (5; 0.622) | **0.6604 (5; 0.623)** |
| full_role_load | 0.6419 (0.620) | 0.6498 (4; 0.604) | 0.6532 (4; 0.619) | 0.6538 (5; 0.623) | 0.6536 (5; 0.623) |
| full_role_noload | 0.6397 (0.611) | 0.6467 (3; 0.610) | 0.6471 (5; 0.620) | 0.6535 (4; 0.625) | 0.6520 (4; 0.626) |

`plus_all` inside the PCA of the 24 (6 / 8 / 10 components chosen inside the training matches): 0.6537 (5; 0.622).
The never-tried variables alone on the official model: `clearances_5min` 0.6408 (2/6; 12 to 38 clearances per
match), `goal_diff_P` 0.6427 (2/6), `d_behind_ball` 0.6491 (4/6), `p_ahead_ball` 0.6476 (3/6). `d_behind_ball` and
`p_ahead_ball` are strong on their own (AUC 0.13 and 0.17) but say where the ball is, which `ball_x` already says.

Reading: the long-pass share of the team on the ball helps all 4 variants (+0.012 to +0.014, 4–5 of 6 matches, J03WPY
better in all 4). Every other addition dilutes it. The honest estimate of choosing it is +0.007 (7b, part 2).

**Added (13 Dec evening, Elena):** pass shares of the team on the ball + players behind / ahead of the ball
(`plus_pass_behind_P`, 4 columns), and the same with the pass shares of both teams (`plus_pass_behind_both`, 6).
"Players of the team on the ball behind the ball" = its outfield players minus `p_ahead_ball`: the same information.

| Base | + long only | + `plus_pass_behind_P` | + `plus_pass_behind_both` |
|---|---|---|---|
| pca_role_load (official) | 0.6613 (5; 0.626) | **0.6619 (5; 0.626)** | 0.6527 (3; 0.600) |
| pca_role_noload | 0.6604 (5; 0.623) | 0.6612 (4; 0.626) | 0.6565 (4; 0.613) |
| full_role_load | 0.6536 (5; 0.623) | 0.6577 (5; 0.625) | 0.6527 (4; 0.605) |
| full_role_noload | 0.6520 (4; 0.626) | 0.6560 (4; 0.626) | 0.6527 (4; 0.615) |

Official + `plus_pass_behind_P` by match: J03WMX +0.034, J03WOH +0.033, J03WOY −0.005, J03WPY +0.015, J03WQQ +0.001,
J03WR9 +0.010. With PCA, the players behind the ball add nothing to the long-pass share (+0.0006); without PCA they add
+0.004. The shares of the team without the ball make every variant worse.

### 7d. The `_plus` variants as Codabench packages (13 Dec, Elena)

The 4 variants + `plus_pass_behind_P` of 7c are now real variants: `two_step.PLUS` (long and short pass share of the
team on the ball, `d_behind_ball`, `p_ahead_ball`), a "plus" block in `two_step.design` (after the PCA / the 24, before
the role; files without `use_plus` work as before), `t1_football_features.pass_shares` called by `forecast_model.py`.
- `python harness/train_two_step.py --evaluate`: the same numbers as 7c (e.g. `pca_role_load_plus` 0.686 / 0.678 /
  0.665 / 0.626 / 0.677 / 0.640). Retraining leaves the 8 weight files of 12 Dec bit-identical, and
  `submission/task1_two_step.npz` is still `pca_role_load`.
- `pass_shares` at the cutoff = the training values in all 1,839 windows (0 differences).
- `python harness/check_final.py --task1 outputs/two_step/pca_role_load_plus.npz`: PASS (0 of 870,000 Task 1 labels
  differ between training and the kit's ingestion; 41 cutoffs with the future scrambled or the match cut, the pass
  shares included). `check_final.py` on the official weights: PASS.
- `python harness/make_two_step_packages.py pca_role_load_plus pca_role_noload_plus full_role_load_plus full_role_noload_plus`:

| Zip | J03WMX (public, in-sample) F1 / error | J03WPY (Model Testing) F1 / error |
|---|---|---|
| `pca_role_load_plus.zip` | 0.709 / 2.28 | in-sample |
| `pca_role_load_plus_without_J03WPY.zip` | 0.704 / 2.26 | **0.626 / 2.04** |
| `pca_role_noload_plus_without_J03WPY.zip` | 0.706 / 2.26 | 0.626 / 2.04 |
| `full_role_load_plus_without_J03WPY.zip` | 0.734 / 2.26 | 0.625 / 2.04 |
| `full_role_noload_plus_without_J03WPY.zip` | 0.726 / 2.26 | 0.626 / 2.04 |

Task 2 in every zip as in section 3 (J03WPY: 4.25 / 8.82 / 9.92 / 11.51); Task 3 baseline. The J03WPY scores equal
the left-out scores of the test, as for the 12 Dec zips.
