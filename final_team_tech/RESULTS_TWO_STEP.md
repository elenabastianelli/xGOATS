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
