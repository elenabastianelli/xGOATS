# Tests on top of the Day 3 model (18–19 Dec): what we tried and what did not work

**Short version:** nothing here beat Flavio's first Day 3 model (Codabench Final Evaluation Day 3: Task 1 F1
0.6291, switch MAE 1.71). Every change we uploaded scored lower on the hidden match.

**Update 19 Dec:** later that night Flavio's second Day 3 session did beat it: Task 1 0.6311 (first-change threshold
by second) and a better Task 2 (player-movement model). That upload is now `submission/` (see `CHANGELOG.md` and
`../flavio_submission/README.md`). The tables below compare against the first Day 3 model (0.6291).

If you want to try something new on Task 1, read sections 2 and 3 first. They save you from repeating these tests.

## 1. Results

All the tests change **Task 1 only**. In every package, Task 2 and Task 3 gave the same predictions as Day 3.

- **LOMO** = our 6 matches, each one left out once (train on 5, test on the 6th), with the Day 3 weights and decoding.
  Mean single-match macro F1, and in how many of the 6 matches the variant beats Day 3. Day 3 itself: **0.6476**.
- **Codabench** = Final Evaluation Day 3, Task 1 macro F1 on the hidden match.
- Every uploaded package was checked first. The kit ingestion gave the same predictions as our harness (0 of 1,839
  windows differ), and `harness/check_v5.py` passed (no use of the future, formats, repeatable, no memory).

| Test | What changed (Task 1) | LOMO F1 (better than Day 3 in) | Codabench F1 |
|---|---|---|---|
| **Day 3** | final model, `submission/` | **0.6476** | **0.6291** |
| v5 | Day 3 + Mila's decoder that always places exactly N changes | not run (in-sample 0.6592 → 0.6590) | slightly lower |
| A | PCA weights tempo³ × (1 + changes) instead of tempo² | 0.6469 (2/6) | 0.6267 |
| B | PCA change weight 1.5 instead of 1.0 | 0.6475 (1/6) | 0.6284 |
| C | regression change weight 0.25 instead of 0.3 | 0.6477 (2/6) | 0.6274 |
| D | PCA on 16 variables instead of 24: without `proximity_ratio`, `pressure_carrier`, `support_area`, `ball_speed`, `ball_free`, `near_touchline`, `near_goalline`, `out_soon` | 0.6465 (0/6) | 0.6204 |
| E | tempo² weights replaced by 5 models at tempo 3 / 4.5 / 6 / 7.5 / 9 changes per minute (Gaussian similarity weights, h = 1.5); the keep probabilities of the two nearest models are interpolated at the window's tempo | 0.6419 (2/6) | 0.5869 |
| F | players' speeds at the cutoff (SG-filtered, as the load), 6 separate columns: forward speed of each team, mean speed of each team, ball carrier, 3 nearest opponents | 0.6483 (3/6) | below 0.60 |
| G | the same 6 speeds inside the main PCA (30 variables, 6 components) | 0.6469 (2/6) | not uploaded |
| H | the 6 speeds in their own PCA (3 components), as separate columns | 0.6492 (3/6) | 0.6238 |
| I | block PCA: one PCA per group of the 24 variables (possession history, ball, players around the ball, ball in flight; 2 / 3 / 3 / 2 components) | 0.6460 (2/6); with speeds 0.6474 (2/6) | not uploaded |
| V1 | block PCA with **all** variables inside the PCA, the 4 "plus" and the carrier role too: possession history + pass shares (7 → 2), ball + ball in flight (13 → 4), players around the ball + behind/ahead + carrier role (11 → 4) | 0.6400 (1/6) | lower |
| V2 | V1 + the 6 speeds as their own group (6 → 2) | 0.6411 (1/6) | lower |
| V3 | V1 + pass direction in the ball group (15 → 5): `pass_forward` (+1 towards the goal attacked, −1 back), `pass_across` (0 straight, 1 sideways), both 0 when the ball is not in flight | 0.6410 (1/6) | lower |
| T | team identity: one column per team (8 teams), +1 when it has the ball at the cutoff, −1 when it defends, 0 when it does not play; teams recognised by the players' codes | 0.6460 (2/6) | lower |

"Slightly lower" and "lower": the upload scored below 0.6291, exact score not recorded here.

Checked in LOMO only, not uploaded: regression change weight 0.35 → 0.6470; PCA change weight 2.0 → 0.6474;
Day 2 weights (0.5 / 0.5) → 0.6443; no weights at all → 0.6458; E with h = 1.0 / 2.5 → 0.6419 / 0.6417;
Düsseldorf column only → 0.6451; "home team on the ball" column → 0.6453.

Per match (LOMO F1, J03WMX J03WOH J03WOY J03WPY J03WQQ J03WR9), Day 3: 0.6805 0.6365 0.6513 0.6205 0.6755 0.6214.

## 2. What we learned

1. **LOMO works as a veto, not as a selector.** When LOMO was clearly negative, the hidden match was negative too,
   and by more: D −0.001 → −0.009 on Codabench, E −0.006 → −0.042. When LOMO was positive (F +0.001, H +0.002),
   the hidden match was still lower. A LOMO gain of one or two thousandths is noise.
2. **Winner's curse.** Day 3's 0.6291 is the best of many uploads scored on the same hidden match, and it was chosen
   by that score. Any change is expected to score a bit lower even when it is not worse in general. To expect a real
   gain you need a clear LOMO improvement, in most of the 6 matches, well above +0.002.
3. **The Day 3 gain comes from the training weights, and our 6 matches cannot see it.** Weighting the training windows
   towards high-tempo moments, together with the Poisson count and the 0.55 threshold, is what moved the hidden-match
   score (Flavio's Day 1 → Day 2 uploads: 0.5745 → 0.6222), but in LOMO "no weights" (0.6458) is almost the same as
   Day 3 (0.6476). Our matches are calmer than the hidden one: persistence scored 0.506 on the Final Evaluation match
   (Day 1, 3.45 changes per window), against 0.642 on average on ours (2.84 changes).
   So fine-tuning the weights (A, B, C, E) cannot be judged locally.
4. **The "plus" variables and the carrier role work better as direct columns than inside a PCA.** Putting them inside
   the block PCA (V1) cost 0.006 compared with the block PCA without them (I). Inside a PCA they get mixed with other
   variables and their signal is diluted.
5. **More variables did not help, fewer did not help either.** Removing variables (D) and adding speeds (F, G, H),
   pass direction (V3) or team identity (T) all scored lower on the hidden match. In the 12–14 Dec tests, the
   additions that clearly helped were the ball in flight and the 4 "plus" variables, and both are already in Day 3.
6. **The model cannot learn team style from these data.** Our 6 matches are Köln–Bayern (Bundesliga) plus 5 home
   matches of Fortuna Düsseldorf (2. Bundesliga, against Regensburg, Rostock, Nürnberg, St. Pauli, Kaiserslautern).
   Only Düsseldorf appears more than once. The hidden match is not one of ours, so its teams are probably unknown to
   the model (all team columns 0). Even in the Düsseldorf matches, where the team is known from the other 4, the team
   columns made things worse in 3 of 5. The possession shares of the last 60 and 300 seconds, already in the model,
   tell who dominates in *this* match and work for any team.
7. **Forcing exactly N changes (v5) does not help.** When the predicted changes do not all fit after the first one,
   placing fewer is better.

## 3. Ideas not tried

- **Pitch control with time to arrival** (players' speeds, not only distance) **and offside**, for Task 1 only, as a
  separate column outside the PCA. `control_P` in Task 1 is a plain grid Voronoi. An offside-only Voronoi was tested on
  12 Dec without gain. Task 2's target is the official Voronoi, so a different pitch control cannot be its target.
- If you try anything, use LOMO as a veto first (section 2, point 1) and expect the hidden match to amplify losses.

## 4. Earlier Final Evaluation uploads from Elena's account (16 Dec, Day 1, Task 1 only)

| Upload | F1 | Switch MAE |
|---|---|---|
| v4 (`submission_final_v4.zip`, load + momentum, 14 Dec) | 0.531 | 1.82 |
| Persistence (the team at the cutoff keeps the ball for 40 s, as a diagnostic) | 0.5057 | 3.454 |
| v4b = v4 with the first change at P(keep) < 0.6 instead of 0.5 | 0.5057 | 2.03 |

Lesson: the hidden match is busy (many changes), but an earlier first change (v4b) did not help there.

## 5. Files

- Scripts: `harness/day3_tests/` (how to run them: `harness/day3_tests/README.md`).
- Zips (local, `outputs/packages/`, not in git): `day3_A_tempo3_pca.zip`, `day3_B_pca15.zip`, `day3_C_reg025.zip`,
  `day3_D_pca16.zip`, `day3_E_tempo_sim.zip`, `day3_F_speed_cols.zip`, `day3_H_speed_pca.zip`, `day3_V1_group_pca.zip`,
  `day3_V2_group_pca_speed.zip`, `day3_V3_group_pca_passdir.zip`, `day3_T_teams.zip`; `day3_final.zip` = Day 3 again
  (the 14 files of `submission/`, byte-identical to `flavio_submission/T1_G4__T2combo_day3`).
- Correlation matrix of the PCA variables and the speeds: `outputs/correlazioni_variabili_pca.csv` (local, `;`-separated).
