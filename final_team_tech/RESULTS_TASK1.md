# Task 1 (possession): results

xGOATs Final Team Tech · 10 December 2026 · `FINAL_PLAN.md`, Phase 2 (ideas from Mila's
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
| WITHOUT load | 0.683 | 2.54 |

Match by match (with minus without): switch MAE better in **6 of 6** (−0.03 to −0.23); macro F1 better in 4 of 6
(−0.004 to +0.032).

**Decision: keep load in the Task 1 model.**

Problems: the effect is small (F1 +0.003 pooled, switch MAE −0.09); much of the F1 gain comes from one match
(J03WOH, +0.032); prediction, not causation.

**Final Task 1 model:** direct logistic regression with the TT2 variables WITH load + 3 lagged variables, threshold 0.5.
