# Task 1 (possession): results

xGOATs Final Team Tech · 10 December 2026 · team plan, Phase 2 (ideas from Mila's
`xGOATs_forecasting_discussion_v2.html`)

All numbers: official-format windows (1,839 windows, 6 matches), each match left out once, every setting chosen on
the 5 training matches only (team criterion: equal weight to the % gain over persistence in macro F1 and in switch
MAE), scored with the kit's own code, NumPy only (environment `xgoats-codabench`). Script: `harness/phase2_task1.py`;
details: `outputs/phase2/task1.json`.

## Summary

| Idea | Macro F1 ↑ | Switch MAE ↓ | vs starting model, per match | Verdict |
|---|---|---|---|---|
| Persistence (baseline) | 0.685 | 2.84 | — | — |
| Mean switches (baseline) | 0.542 | **1.96** | — | — |
| Starting model (TT2 Ridge, 0.5) | **0.686** | 2.60 | — | — |
| A. Tune Ridge (threshold 0.58–0.62) | 0.667 | 2.31 | F1 −0.011 (worse in 3 of 6); MAE −0.36 (better in 6 of 6) | Trade-off: better count, F1 falls **below persistence** |
| B. Tune logistic hazard | 0.613 | 2.19 | F1 −0.042 (worse in 6 of 6); MAE −0.43 (better in 5 of 6) | Trade-off: F1 well below persistence |
| C. Direct logistic regression, 0.5 | 0.685 | 2.48 | F1 −0.0004 (equal); MAE −0.12 (better in **6 of 6**) | Small gain: same F1, better count |
| C. Direct logistic regression, tuned | 0.665 | 2.39 | F1 −0.011; MAE −0.25 | Same trade-off as A |
| E. Combine Ridge + hazard | 0.686 | 2.60 | identical | Negative: the decoder chose "no hazard" in 6 of 6 |

**Verdict: tuning does not give the result we wanted.** No idea beats persistence clearly on F1. The tuned rules
(A, B) only trade F1 for a better switch count, and E adds nothing. The only clean gain is **C at 0.5**: the same F1
as the starting model with a better switch count in all 6 matches (2.60 → 2.48), but it is small. Following the plan,
the next option is **D, lagged features**.

## Diagnosis

| Switches in a 40-s window | 0 | 1 | 2 | 3 | 4 | 5+ | Average |
|---|---|---|---|---|---|---|---|
| Real | 18 % | 17 % | 19 % | 10 % | 15 % | 21 % | 2.84 |
| Starting model | **74 %** | 13 % | 6 % | 3 % | 3 % | 2 % | 0.55 |

- The starting model predicts "no switch" in 74 % of windows (real: 18 %): from the situation at the cutoff it rarely
  sees a change coming, so it stays close to persistence.
- Real switches are spread evenly over the 40 s (11–13 % in every 5-s slice).
- Settings chosen were stable across the 6 matches (A: threshold 0.58–0.62, no margin; B: penalty 0.01, first switch at
  1.5–2.0; E: balance 0 in all 6).

## What it means

With only the snapshot at the cutoff, the models cannot tell when possession will change: they either predict
almost no switches (good F1, bad count) or place switches at the wrong times (better count, lower F1). This is the
reason for idea D in Mila's plan: variables that describe **how the situation is changing** before the cutoff.

---

## Idea D and the feature-engineering block

Two blocks of 3 variables, defined before testing, each added to three models and compared with the same model
without the block, match by match (script `harness/phase2_task1_blocks.py`, details `outputs/phase2/task1_blocks.json`).

| Block | Variables | Why |
|---|---|---|
| **D. Lagged variables** (Mila's HTML) | Pressure change, ball progress, control change: value now minus 3 s ago | A turnover builds up over the seconds before; a snapshot cannot see the build-up |
| **FE. Feature engineering** (Mila's `FeatureEngineering_Ideas.docx`, "first experiment", High priority) | Pressure change (3 s), opponent closing speed (1 s), numerical superiority within 10 m of the ball | How fast defenders arrive, and who outnumbers whom near the ball |

| Block | Model | Macro F1 ↑ | Switch MAE ↓ | F1 vs same model without block | Switch MAE vs without block |
|---|---|---|---|---|---|
| — | Ridge, 0.5 (starting model) | 0.686 | 2.60 | — | — |
| **D** | Ridge, 0.5 | **0.688** | 2.57 | +0.002, better in **6 of 6** (worst +0.0001) | −0.02, better in 4 of 6 |
| **D** | C. direct logistic, 0.5 | 0.686 | **2.46** | +0.001, better in 5 of 6 | −0.04, better in 3 of 6 |
| D | A. tuned Ridge | 0.665 | 2.29 | +0.001, better in 3 of 6 | −0.02, better in 3 of 6 |
| FE | Ridge, 0.5 | 0.686 | 2.58 | −0.001, better in 2 of 6 | −0.02, better in 3 of 6 |
| FE | C. direct logistic, 0.5 | 0.683 | 2.48 | −0.001, better in 1 of 6 | −0.01, better in 4 of 6 |
| FE | A. tuned Ridge | 0.671 | 2.33 | +0.003, better in 5 of 6 | +0.01 (worse in 4 of 6) |

**Verdict D: small but consistent gain.** With the Ridge, F1 improves in all 6 matches and the switch count does not
get worse; with the direct logistic, F1 improves in 5 of 6. The size is very small (+0.001 to +0.002 F1).
**Verdict FE: negative.** F1 gets slightly worse in most matches with the Ridge and the direct logistic. (Re-run on
10 Dec after the code review corrected opponent closing speed, which now uses where the ball carrier was 1 s earlier;
the verdict did not change.)

## Task 1 conclusion

| Candidate (all on official windows) | Macro F1 ↑ | Switch MAE ↓ | When to choose it |
|---|---|---|---|
| **Ridge + D, 0.5** | **0.688** | 2.57 | If macro F1 counts most (the leaderboard sorts by it) |
| **C. Direct logistic + D, 0.5** | 0.686 | 2.46 | Same F1 as the starting model, better switch count: the best balance without losing F1 |
| A. Tuned Ridge | 0.667 | 2.31 | If the switch count counts more (F1 falls below persistence) |

With the information available at the cutoff, the timing of possession changes cannot be forecast much beyond the
first seconds: every option stays close to persistence on F1 or trades F1 for the switch count. The remaining ideas
(research variables such as who reaches the ball first, and F semi-Markov) are last resorts. The final choice among
the candidates waits for the staff's answer on how the metrics are combined.

---

## Physical load (TA feedback)

Same method as Task 2 (hierarchical comparison + ablation; Ridge, threshold 0.5; load = effort40 of the team on the
ball and of the defending team). Script: `harness/phase4_load.py`; details: `outputs/phase4/load.json`.

| Variables | Macro F1 ↑ | Switch MAE ↓ | AUC "ball lost within 5 s" ↑ (extra) |
|---|---|---|---|
| 1. Load only | 0.685 | 2.82 | 0.538 (≈ coin flip) |
| 2. State only | 0.683 | 2.71 | 0.596 |
| 3. State + load | 0.683 | 2.71 | 0.609 |
| 4. All variables without load | 0.685 | 2.66 | 0.832 |
| 5. All variables with load (starting model) | **0.686** | **2.60** | **0.834** |
| 6. All, with the kit's effort40 instead of ours | 0.682 | 2.62 | 0.825 |

- Load on its own forecasts nothing (AUC 0.54).
- Added **first**, it helps a little on "ball lost within 5 s" (AUC +0.04 on average, better in 5 of 6 matches),
  not on F1 or the switch count.
- Added **last**, it helps a little on the switch count (−0.06, better in 5 of 6 matches); F1 about equal.
- The kit's effort40 works worse than ours (our version removes tracking jumps).
- Correlations with the other variables are weak (at most |r| = 0.26).
- **For the report:** recent effort adds a little information about short-term possession, but very little. These
  tests use the Ridge; whether load helps the **proposed** model (direct logistic + lagged variables) is tested
  separately (code review, 10 Dec).

### Alternative load measures

| Load measure | Macro F1 ↑ | Switch MAE ↓ | vs no load: F1 (better in) | Switch MAE (better in) |
|---|---|---|---|---|
| No load | 0.685 | 2.66 | — | — |
| **Current load (effort40)** | **0.686** | **2.60** | +0.005 (3 of 6) | −0.08 (5 of 6) |
| L1. Last 10 s | 0.683 | 2.64 | +0.001 (4 of 6) | −0.04 (4 of 6) |
| L2. 3 players nearest the ball | 0.681 | 2.65 | −0.007 (1 of 6) | −0.03 (3 of 6) |
| L3. 3 most advanced players | 0.685 | 2.65 | +0.001 (3 of 6) | −0.02 (3 of 6) |
| L4. Team on the ball minus defending team | 0.685 | 2.63 | −0.000 (3 of 6) | −0.03 (4 of 6) |
| L5. Load × control change | 0.686 | 2.60 | +0.005 (3 of 6) | −0.08 (6 of 6) |

**Verdict:** no alternative is better than the current load; the current effort40 stays in the Task 1 model (small
gain on the switch count).

---

## Problems and limitations

| # | Problem | Why it matters |
|---|---|---|
| 1 | **No model clearly beats persistence on F1** (best 0.688 vs 0.685) | On Codabench's windows, "nobody loses the ball" is a strong answer; our gains are within a few thousandths |
| 2 | **The models predict too few changes**: "no change" in 74 % of windows (real: 18 %) | They cannot see when possession will change; a better switch count always costs F1 (trade-off) |
| 3 | **Gains from new variables are tiny** (lagged block +0.002 F1) and one block made things worse (feature-engineering block) | Information at the cutoff limits Task 1, not the model type |
| 4 | **The best switch count still comes from a baseline** (mean switches 1.96; best model 2.19) | No model is good at both metrics |
| 5 | **Results differ by match**: in J03WMX (the only Bundesliga match) the starting model was worse than persistence after about 21 s (TT2 windows check) | The private Codabench match may behave like J03WMX rather than the five Düsseldorf matches |
| 6 | **The model uploaded on 8 Dec scored below persistence on Codabench** (0.598 vs 0.656 for two teams with identical scores, probably persistence) | It was trained on the TT2 windows; the new models are trained on Codabench's windows |
| 7 | **Pressure change compares different players after a change of possession**: ball progress and control change are turned to the team on the ball now, but pressure 3 s ago may refer to the other team's carrier | A limitation of the variable's meaning, not a leak (code review) |

---

## Load on the proposed model (code review, 10 Dec)

The load tests above use the Ridge. The proposed model (direct logistic + 3 lagged variables, threshold 0.5) was
fitted with and without load (effort of the team on the ball and of the defending team), same windows and folds.
Decision rule fixed before running: keep load only if it helps in most of the 6 matches without clearly worsening the
other metric. Script: `harness/phase2_task1_load_final.py`; details: `outputs/phase2/task1_load_final.json`.

| Proposed model | Macro F1 ↑ | Switch MAE ↓ |
|---|---|---|
| **WITH load** | **0.686** | **2.46** |
| WITHOUT load | 0.683 | 2.53 |

Match by match (with minus without): switch MAE better in **6 of 6** (−0.03 to −0.23); macro F1 better in 4 of 6
(−0.004 to +0.032).

**Decision: keep load in the Task 1 model.**

Problems: the effect is small (F1 +0.003 pooled, switch MAE −0.09); much of the F1 gain comes from one match
(J03WOH, +0.032); prediction, not causation.

**Final Task 1 model:** direct logistic regression with the TT2 variables WITH load + 3 lagged variables, threshold 0.5.

---

## Task 1 v2 (11 Dec, Elena): new variables, penalty per 10-s band, threshold 0.40

**Status: tested candidate, not in the Codabench submission yet** (`submission/forecast_model.py` and
`final_weights.npz` are unchanged). Same method as above: official windows, each match left out once, every
setting chosen on the 5 training matches, kit scoring, load kept (first columns). Macro F1 is now also reported in
the four 10-s bands.

Code:
- `submission/t1_extra_features.py`: the new variables, NumPy only, from the history up to the cutoff;
- `harness/build_t1_extra.py`: builds them for the 1,839 windows with the kit's `prefix()`;
- `harness/phase7_task1_features.py`: each block added to the final model;
- `harness/phase7_task1_bandC.py`: the penalty chosen per 10-s band.

Run the three harness scripts in this order. Results go to `outputs/phase7/`.

### Where the current model loses

| | 0–10 s | 10–20 s | 20–30 s | 30–40 s | Total |
|---|---|---|---|---|---|
| Persistence | 0.836 | 0.688 | 0.625 | 0.592 | 0.685 |
| Final model (10 Dec) | 0.852 | 0.703 | 0.622 | **0.563** | 0.686 |

The model is better than persistence in the first 20 s and worse at 30–40 s.

### New variables (blocks), each added to the final model (one penalty for all 40 s)

| Block | Variables | Sources |
|---|---|---|
| A. Who reaches the ball first | Time margin (s) between the first defender and the first attacker able to reach the ball | Spearman 2018; TT1 motion model (5 m/s, 7 m/s²) |
| B. Pass in flight | Ball moving faster than 5 m/s with no player within 1.5 m. Its path is simulated with constant deceleration (5.5 m/s², measured on our tracking). Variables: first team able to reach the ball along the path (time margin), opponents in the lane to the first possible receiver, distance to that receiver | Anzer & Bauer 2022 (receiver idea); Merckx et al. 2021 (lane) |
| C. Counter-pressing | Defenders within 5 m and 10 m of the ball; closing speed of the 3 nearest; the same weighted by how recently the ball was won (exp(−t/3 s)) | Bauer & Anzer 2021 |
| D. Free teammates | Teammates within 40 m whose passing lane has no opponent and who have no opponent within 3 m; how many are forward; distance to the nearest | Lane width: Merckx et al. 2021 (App. A); 40 m and 3 m: our choices |
| E. Shape | Length, width and height of both teams (outfield), the defenders' back-four height, defenders behind the ball, attackers ahead of the ball | Team idea; Ghezzi & Sotudeh (match phases) |
| E2. PCA (Elena's idea) | Per team, outfield positions: spread along the 1st and 2nd axis (m) and alignment of the 1st axis with the pitch length. In 2D the two axes always explain 100 % of the variance, so the spreads are used, not the share | — |
| F. Events | Recent duels and who won them, duels changing possession in the last 10 s, ball claims, clearances, last pass (age, team, long and high), passes per team in the last 10 s. **Not used:** pass `Evaluation` and `Recipient` (Codabench gives them at the kick, but they describe the end of the pass, which can come after the cutoff) | DFL events |

| Model | 0–10 s | 10–20 s | 20–30 s | 30–40 s | Total | Better than final model in |
|---|---|---|---|---|---|---|
| Final model | 0.852 | 0.703 | 0.622 | 0.563 | 0.686 | – |
| + A | 0.854 | 0.702 | 0.623 | 0.561 | 0.686 | 4/6 |
| **+ B** | **0.862** | **0.706** | 0.619 | 0.561 | **0.688** | 4/6 |
| + C | 0.852 | 0.700 | 0.617 | 0.558 | 0.683 | 2/6 |
| + D | 0.850 | 0.701 | 0.623 | 0.561 | 0.685 | 4/6 |
| + E | 0.856 | 0.700 | 0.613 | 0.545 | 0.680 | 3/6 |
| + E2 | 0.854 | 0.697 | 0.608 | 0.559 | 0.681 | 3/6 |
| + F | 0.856 | 0.699 | 0.624 | 0.556 | 0.685 | 1/6 |
| + all | **0.866** | 0.699 | 0.610 | 0.541 | 0.680 | 2/6 |

Most blocks help a little in the first 10 s and hurt at 20–40 s. With many variables and one penalty for all 40
seconds, the late seconds overfit. PCA overlaps with length and width (correlation 0.67–0.88).

### Penalty per 10-s band and threshold 0.40

- **Penalty per band.** C is chosen separately for 0–10, 10–20, 20–30 and 30–40 s (log-loss, inside the training
  matches; grid 0.001–1). The choice was the same in all 6 folds: a weak penalty early (0.03) and a strong one late
  (0.003, 0.001). The late-second regressions then stay close to "no change" unless the data say otherwise.
- **Threshold 0.40.** This is a calibration argument. Where the model said 0.38 for "keep", the team actually kept
  the ball 48 % of the time, so predicted changes near 0.5 are coin flips. With 0.40 a change is predicted only when
  the model is clearly below 0.5.

| Model | 0–10 s | 10–20 s | 20–30 s | 30–40 s | Total | Switch MAE |
|---|---|---|---|---|---|---|
| Persistence | 0.836 | 0.688 | 0.625 | 0.592 | 0.685 | 2.84 |
| Final model (10 Dec) | 0.852 | 0.703 | 0.622 | 0.563 | 0.686 | 2.46 |
| Final model, C per band | 0.853 | 0.696 | 0.625 | 0.577 | 0.688 | 2.60 |
| + B, C per band | 0.863 | 0.702 | 0.622 | 0.576 | 0.691 | 2.59 |
| **v2 = + B, C per band, threshold 0.40** | **0.860** | 0.694 | 0.624 | **0.601** | **0.695** | 2.64 |
| + all, C per band, threshold 0.40 | 0.864 | 0.696 | 0.621 | 0.587 | 0.692 | 2.61 |

Match by match (total macro F1):

| | J03WMX | J03WOH | J03WOY | J03WPY | J03WQQ | J03WR9 | Better than persistence in |
|---|---|---|---|---|---|---|---|
| Persistence | 0.687 | 0.621 | 0.647 | 0.642 | 0.663 | 0.594 | – |
| Final model (10 Dec) | 0.591 | 0.669 | 0.631 | 0.613 | 0.685 | 0.638 | 3/6 |
| **v2** | **0.690** | 0.624 | **0.659** | **0.650** | 0.672 | 0.602 | **6/6** |

**Verdict:** v2 is the first Task 1 model that beats persistence in every match. It also fixes J03WMX, the only
non-Düsseldorf match (0.591 → 0.690).

### Open points

1. **The threshold of 0.40 was fixed from the calibration of all 6 matches.** It must still be chosen inside the
   training matches. On 10 Dec, the inside choice for the old model was 0.40–0.46.
2. **Switch MAE gets worse** (2.46 → 2.64), because v2 predicts fewer changes.
3. **v2 is worse than the 10-Dec model in J03WOH and J03WR9**, but still better than persistence there.
4. **Blocks C–F could be used in the 0–10 s band only**, where they help (all blocks: 0.866). Not tested yet.
5. **The Codabench files still need updating**: `forecast_model.py` with the extra variables, a penalty per band and
   threshold 0.40; then `train_final.py`, `check_final.py` and `student.py evaluate`.

### Review of v2: threshold chosen fairly (11 Dec, Mila; Elena's open point 1)

`harness/phase7_task1_threshold_fair.py`. Same v2 (+ B, C per 10-s band chosen inside the training matches). The
threshold is now also chosen inside the training matches: in each round the 5 training matches (each predicted by a
model fitted on the other 4) try 0.30–0.50 and the best is applied, unchanged, to the left-out match. "Best" by F1
only, or by the team rule (relative F1 gain + relative switch-MAE gain over persistence; Codabench grades both).
The script reproduces Elena's numbers exactly (10 Dec model 0.686 / 2.46; v2 at 0.40 0.695 / 2.64).

| Model | 0–10 s | 10–20 s | 20–30 s | 30–40 s | Total F1 ↑ | Switch MAE ↓ | Team rule ↑ | F1 better than 10 Dec model in | than persistence in |
|---|---|---|---|---|---|---|---|---|---|
| Persistence | 0.836 | 0.688 | 0.625 | 0.592 | 0.685 | 2.84 | 0 | – | – |
| **10 Dec model** (threshold 0.50) | 0.852 | **0.703** | 0.622 | 0.563 | 0.686 | **2.46** | **+0.132** | – | 3/6 |
| v2, threshold 0.40 fixed from all 6 matches (Elena; not fair) | 0.860 | 0.694 | 0.624 | **0.601** | **0.695** | 2.64 | +0.083 | 3/6 | 6/6 |
| v2, threshold 0.50 (no threshold tuning) | **0.863** | 0.702 | 0.622 | 0.576 | 0.691 | 2.59 | +0.096 | 4/6 | 4/6 |
| v2, threshold chosen fairly, by F1 only | 0.861 | 0.696 | 0.612 | 0.584 | 0.689 | 2.64 | +0.074 | 3/6 | 5/6 |
| v2, threshold chosen fairly, by team rule | 0.861 | 0.699 | 0.620 | 0.573 | 0.688 | 2.64 | +0.074 | 3/6 | 5/6 |

Thresholds chosen fairly: 0.42–0.50 (by F1), 0.44–0.50 (team rule); **0.40 was never chosen**.

**Verdict:**
- With a fair threshold, v2's F1 gain shrinks from +0.009 to +0.002/+0.003, and v2 is better than the 10 Dec
  model in only 3 of 6 matches.
- The J03WMX jump (0.591 → 0.690) depends on 0.40: with a fair threshold it is 0.613–0.633.
- The switch MAE is worse in every v2 version (2.59–2.64 vs 2.46).
- By the team rule, **the 10 Dec model stays best (+0.132 vs at most +0.096)**.
- If the team decides F1 counts most, the fair v2 option is **v2 at threshold 0.50**: F1 0.691 (+0.005, better in
  4/6), switch MAE 2.59.

### Elena's ideas one at a time on the 10 Dec model, and a fair threshold for every model (11 Dec, Mila; reviewer's E1 + E2)

`harness/phase7_task1_ablation.py`. Step 1: pass in flight (B) and the penalty per 10-s band added one at a time to the
10 Dec model, threshold 0.50. Step 2: every model also gets a fair threshold (chosen inside the training matches from
0.20–0.80, by F1 only or by the team rule). E3 (threshold per band) and E4 (model early, persistence late) were not
tested: Mila and the review agreed they are largely covered by the penalty per band and risk overfitting.

**Step 1: threshold 0.50 (no tuning)**

| Model | 0–10 s | 10–20 s | 20–30 s | 30–40 s | Total F1 ↑ | Switch MAE ↓ | Team rule ↑ | F1 better than 10 Dec in | Switch MAE better in |
|---|---|---|---|---|---|---|---|---|---|
| Persistence | 0.836 | 0.688 | 0.625 | 0.592 | 0.685 | 2.84 | 0 | – | – |
| **10 Dec model** | 0.852 | 0.703 | 0.622 | 0.563 | 0.686 | **2.46** | **+0.132** | – | – |
| + pass in flight only | 0.862 | **0.706** | 0.619 | 0.561 | 0.688 | 2.49 | +0.125 | 4/6 | 2/6 |
| + penalty per 10-s band only | 0.853 | 0.696 | **0.625** | 0.577 | 0.688 | 2.60 | +0.087 | 4/6 | 0/6 |
| + both | **0.863** | 0.702 | 0.622 | **0.576** | **0.691** | 2.59 | +0.096 | 4/6 | 0/6 |

**Step 2: fair threshold (0.20–0.80)**

| Model | Chosen by | Thresholds chosen | Total F1 ↑ | Switch MAE ↓ | Team rule ↑ |
|---|---|---|---|---|---|
| 10 Dec model | F1 | 0.28–0.46 | 0.682 | 2.73 | +0.032 |
| 10 Dec model | team rule | 0.56–0.60 | 0.669 | 2.32 | +0.157 |
| + pass in flight | F1 | 0.28–0.46 | 0.686 | 2.70 | +0.048 |
| + pass in flight | team rule | 0.54–0.60 | 0.673 | 2.34 | +0.157 |
| + penalty per band | F1 | 0.42–0.52 | 0.685 | 2.64 | +0.067 |
| + penalty per band | team rule | 0.56–0.64 | 0.664 | 2.32 | +0.151 |
| + both | F1 | 0.42–0.52 | 0.688 | 2.64 | +0.074 |
| + both | team rule | 0.58–0.62 | 0.669 | 2.32 | +0.158 |

**Verdict:**
- **Pass in flight** adds a little F1 (+0.002, 4/6 matches) for a small switch cost (2.46 → 2.49).
- **The penalty per band** adds a little F1 (+0.002) for a larger switch cost (2.46 → 2.60, worse in 6/6 matches).
- **No version wins both scores.**
- **A fair threshold does not help F1 for any model.** Chosen by F1, it is unstable (0.28–0.52 across rounds) and
  F1 is lower than at 0.50.
- **Chosen by the team rule, the threshold moves ABOVE 0.50 (0.54–0.64)**, so E1's wider range mattered. This
  improves the switch MAE (2.32–2.34, better in 4/6) but pushes F1 below persistence (0.664–0.673). It is the same
  trade-off as idea A on 10 Dec.
- **Threshold 0.50 stays the balanced choice.**
- **Proposal: keep the 10 Dec model.** If the team decides F1 counts most: 10 Dec + both at 0.50 (0.691 / 2.59).
  If the switch count counts most: 10 Dec model with a fair team-rule threshold (0.669 / 2.32; F1 below persistence).
