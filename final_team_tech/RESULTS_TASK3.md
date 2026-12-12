# Task 3 (shots and fouls in the next 30 s, optional): results (11 Dec, Mila; revised after the review)

**Inputs:**
- the plan: `xGOATs_Task3_Enhancement_Plan.md`;
- Mila's corrections 1–3 and the training-density experiment;
- the review of 11 Dec: feature and input checks, reporting, metrics, wording.

**Method:** all six matches, each left out once. Scored with the kit's points on the **official Task 3 windows**: +3 if
right, −1 if wrong.

**Code (NumPy only):**
- `harness/task3_build.py`: windows, labels, clues, direction and prefix checks;
- `harness/task3_check_inputs.py`: are the supplied inputs past-only?;
- `harness/task3_phaseB.py`: single clues;
- `harness/task3_models.py`: models, load, diagnostics;
- `harness/make_task3_figure.py`: graphs.

## Verdict

**The tested regression models do not consistently outperform the no-event baseline. Keep the official baseline
[0, 0] for both shots and fouls.**

- **Shots:** the clues toward the attacked goal (exploratory) rank windows somewhat better than chance:
  - mean AUC per match 0.58;
  - average precision 0.25 vs a base rate of 0.16.

  But the predicted probabilities stay far below the 0.5 needed for a "yes" to earn points. The best configurations
  gain +4 points (one right "yes", in 1 of 6 matches).
- **Fouls:** the tested features and models did not capture a reliable signal (mean AUC per match ≈ 0.50). The
  threshold chosen inside the training matches is "never yes" (1.00) in every round.
- **None of the 54 configurations** (3 models × 3 training densities × with/without load × clue sets) beats the
  baseline overall **and** in at least 4 of 6 matches.

This is a statement about these features and models, not a proof that shots and fouls cannot be predicted.

![Task 3 results](figures/task3_results.png)

## Phase A. Data and feature checks

| Match | Official windows | With a shot | With a foul |
|---|---|---|---|
| J03WMX | 53 | 9 | 3 |
| J03WOH | 39 | 11 | 9 |
| J03WOY | 36 | 6 | 5 |
| J03WPY | 50 | 10 | 7 |
| J03WQQ | 54 | 5 | 5 |
| J03WR9 | 52 | 4 | 10 |
| **Total** | **284** | **45 (15.8 %)** | **39 (13.7 %)** |

**Training windows.** Official eligibility: ball in play at the cutoff, ≥ 40 s of play before it, 30 s of the half
after it.

| Set | Windows | With a shot | Distinct shots used (of 144) | Distinct fouls used (of 136) |
|---|---|---|---|---|
| S30 = official rule (every 30 s) | 284 | 45 | 46 | 40 |
| S5 (every 5 s) | 1,208 | 190 | 48 | 42 |
| S1 (every 1 s) | 5,707 | 882 | 49 | 43 |

Denser windows add rows, not events: 20× more windows add only 3 distinct shots. About two thirds of all shots and
fouls happen less than 40 s after a restart, where the official rule never places a cutoff.

**Checks (review of 11 Dec):**

| Check | Result |
|---|---|
| Ball speed | Uses the real time between the two ball positions; empty if they are more than 0.4 s apart |
| Possession labels | Only 1 (home) and 2 (away): 861,083 frames and all 7,199 cutoffs. The fallback (last valid label, else empty) is never needed |
| **Attacking direction** | Past-only version vs the whole-half direction. **Last 2 minutes: 88 % → 92 %** after the fix below. **From the start of the half: 99.7 %**, used (worst: J03WQQ 1st half home, 95.6 %). The reference itself is consistent: opposite goals in each half, switched at half-time |
| Fix found by that check | A substitute on the pitch for 7 % of J03WR9's 2nd half, near one goal, was taken for the goalkeeper. Now only players present in ≥ 50 % of the frames can be the goalkeeper. **Before the fix, the attacked-goal clues were wrong in about 1 cutoff in 8** |
| No future (prefix) | 204 of 204 cutoffs identical with the kit's `prefix()`. The script now stops on any mismatch |
| No future (supplied inputs) | Speed, acceleration and effort40 recomputed from positions cut at the cutoff: 240 of 240 identical each. Control: 86 of 86 identical where our conversion has it |
| Limitation found | Our converter fills control only on the frames Tasks 1–2 need (verified identical to the official data there); the official data has it everywhere. No Task 3 clue uses control |
| Not testable | Positions (possible provider smoothing) and the possession annotation; they are supplied identically at test time |

## Phase B. One clue at a time (descriptive only)

Event rate in the most "dangerous" windows, 1-s windows. Base rate: 15.5 % shots, 14.5 % fouls. **"Selected"** is the
actual share of windows: discrete clues have ties.

| Clue | Top 10 %: selected → rate (distinct events) | Top 5 % | Top 2 % |
|---|---|---|---|
| Shots: distance to the nearest goal | 10 % → 11 % (28) | 5 % → 8 % (13) | 2 % → 5 % (5) |
| Shots: angle to the nearest goal | 10 % → 10 % (27) | 5 % → 10 % (16) | 2 % → 6 % (6) |
| Shots: attackers in the penalty area | 10 % → 27 % (41) | 7 % → 30 % (32) | 4 % → 32 % (26) |
| Shots: ball speed toward the nearest goal | 10 % → 15 % (35) | 5 % → 15 % (26) | 2 % → 12 % (14) |
| *Shots: distance to the attacked goal (exploratory)* | 10 % → 31 % (45) | 5 % → 32 % (39) | 2 % → 28 % (21) |
| *Shots: angle to the attacked goal (exploratory)* | 10 % → 30 % (42) | 5 % → 34 % (40) | 2 % → 32 % (25) |
| *Shots: ball speed toward the attacked goal (exploratory)* | 10 % → 15 % (37) | 5 % → 15 % (24) | 2 % → 16 % (14) |
| Fouls: nearest opponent distance | 10 % → 23 % (36) | 5 % → 26 % (30) | 2 % → 23 % (14) |
| Fouls: opponent closing speed | 10 % → 13 % (26) | 5 % → 13 % (18) | 2 % → 16 % (11) |
| Fouls: opponents within 5 m | **44 %** → 17 % (40) | 9 % → 17 % (30) | 9 % → 17 % (30) |
| Fouls: possession changes in the last 10 s | 20 % → 16 % (23) | 7 % → 10 % (8) | 3 % → 3 % (2) |

- **No group reaches 50 % in any match with minimum support** (≥ 10 windows and ≥ 3 distinct events in that match).
- One group above 50 %, on the official windows only, lacks that support: attackers in the box, top 2 %, 67 % of only
  6 windows (4 shots).
- Weak single clues do not rule out useful combinations, so Phase C ran anyway.
- **"Nearest goal" was a poor definition:** a ball close to a goal is usually near the goal of the team defending it
  (goalkeeper, build-up).
- **The attacked-goal clues are an exploratory improvement**, added after a first look at this table. They are not an
  independent confirmatory test.

## Phases C and D. Models (each match left out once, official windows)

Baseline (always "no"): **shots 672 points, fouls 696 points**.

| Column | Meaning |
|---|---|
| "Better/worse" | The number of matches where the model scores more / fewer points than the baseline |
| "Yes (right)" | How many "yes" answers, and how many of those were right |
| AUC | Pooled over the 6 left-out matches / mean of the per-match AUCs. The per-match mean avoids mixing models with different probability scales |
| Train AUC | On the training matches' official windows, mean over the 6 rounds |
| AP | Average precision; compare with the base rate: shots 0.16, fouls 0.14 |

**Shots, attacked goal (exploratory), WITHOUT load:**

| Model | Training windows | Points | Better / worse | Yes (right) | AUC pooled / per match | Train AUC | AP | Calibration slope |
|---|---|---|---|---|---|---|---|---|
| M2 logistic L2 | S30 / S5 / S1 | 668 / **676** / 672 | 0/1 · 1/0 · 0/0 | 1 (0) · 1 (1) · 0 | 0.53 / 0.58 · 0.57 / 0.58 · **0.58 / 0.58** | 0.64 · 0.61 · 0.61 | 0.18 · 0.24 · **0.25** | 0.16 · 0.83 · 0.68 |
| I1 + class weighting (corrected) | S30 / S5 / S1 | **676** / **676** / 672 | 1/0 · 1/0 · 0/0 | 1 (1) · 1 (1) · 0 | 0.55 / 0.58 · 0.57 / 0.58 · 0.58 / 0.58 | 0.64 · 0.62 · 0.61 | 0.22 · 0.24 · 0.25 | 0.63 · 0.68 · 0.61 |
| I2 + tuned threshold | S30 / S5 / S1 | 664 / 672 / 668 | 0/1 · 0/0 · 0/1 | 2 (0) · 0 · 1 (0) | as M2 | as M2 | as M2 | as M2 |

**Shots, attacked goal, WITH load:**
- Points: M2 668 / 676 / 672; I1 676 / 676 / 672; I2 668 / 672 / 664.
- AUC per match: 0.57–0.58.
- **Load adds nothing.**

**Shots, nearest goal (as planned), with or without load:**
- Points: 664–672.
- AUC per match: 0.47–0.57.
- Never above the baseline overall.

**Fouls:**
- Every model without load: **696 = baseline**, with no "yes" answers. The largest probability is 0.30.
- With load, 1-s windows: 692 (one wrong "yes").
- AUC pooled 0.35–0.45, but **per match ≈ 0.50** (0.47–0.53). The pooled value was low because the six fold models
  and match base rates differ, not because the clues point the "wrong way".
- Per-match AUCs range from 0.25 to 0.72, with only 3–10 fouls per match: noisy.

**Overfitting and density:**
- With official-density training (S30), training AUC is 0.64 vs 0.53–0.58 left-out.
- Denser windows shrink that gap (S1: 0.61 vs 0.58) and raise the shot AUC and AP.
- **Density helps ranking, not points.**

**Calibration** (M2, S1, left-out matches pooled):

![Task 3 calibration](figures/task3_calibration.png)

- **Shots (attacked goal):** predicted 0.09 → 0.26 by quintile, actual 0.16 → 0.23.
  - Slope 0.68: a little over-confident.
  - For this model, the largest predicted probability is 0.45 (one window), so the 0.5 needed for a "yes" is never
    reached.
  - Across all 54 configurations, 32 go above 0.5 in at least one window. Those are the few "yes" answers in the
    tables above (1–2 per configuration), and they were mostly wrong.
- **Class weighting (correction 2) confirmed:** without the prior correction, I1 gave p > 0.4 to **220 of 284**
  windows, whose actual shot rate was 16 %. After the correction: 2 windows.
- **Fouls:** predictions stay between 0.10 and 0.20 with no relation to the actual rate (negative slope).

**Inner choices:**
- Penalty: mostly C = 0.01, the strongest tested.
- I2 threshold:
  - fouls: always 1.00 ("never yes");
  - shots: unstable across rounds (0.30–1.00).
- Convergence: all 6,804 Newton fits converged.

## Phase E. Decision (separately for shots and fouls, correction 3)

| Event | Best option | Rule: beats baseline overall **and** in ≥ 4 of 6 matches | Decision |
|---|---|---|---|
| Shots | M2 / I1, attacked goal, S5: +4 points (one right "yes") | Better in **1** of 6 matches → **fails** | **Baseline (0)** |
| Fouls | none above baseline | – | **Baseline (0)** |

Phase F (new Codabench files) is not needed: `event_model.py` stays at the official baseline `[0, 0]`.

## Answers to the plan's research questions

1. **Do event-specific features with class-imbalance treatment beat the baseline?**
   - Not with the tested features and models.
   - The shot clues toward the attacked goal carry a weak ranking signal (AUC ≈ 0.58, AP 0.25 vs 0.16). Per match
     (M2, 1-s windows) it is above 0.5 in 4 of 6 matches, equal in 1 and below in 1 (0.46–0.75).
     But the scoring rewards a "yes" only above 50 %, and no situation we can describe reaches that.
   - Class weighting with corrected probabilities behaves like the plain model. A tuned threshold is unstable.
2. **Does physical load add information?**
   - Not with these models: with load, points and AUC are the same or slightly lower for both events.
   - This is prediction, not causation.

## Problems and limitations

| # | Problem | Why it matters |
|---|---|---|
| 1 | **Few real events:** 45 shot and 39 foul windows (46 and 40 distinct events); denser windows add only 3 | Small gains (+4 points = one answer) are luck-level |
| 2 | **Most shots and fouls happen outside the official windows** (< 40 s after a restart) | The situations that most often lead to shots (set pieces, quick attacks after restarts) are never asked about |
| 3 | **Attacked-goal clues are exploratory** (added after Phase B) | They are a likely improvement, not a confirmed one |
| 4 | **The original attacking direction was wrong in ~1 cutoff in 8** (fixed: 99.7 % agreement) | Results before the fix (first run, 11 Dec afternoon) are superseded |
| 5 | Our converter's control is empty outside the Task 1–2 frames | No effect on Task 3 (no clue uses control) |
| 6 | Positions and possession cannot be checked for provider smoothing | Same data at test time |
| 7 | Only 6 matches, 5 with the same home team; 3–11 events per match | Per-match AUCs are noisy; the hidden Codabench match may differ |
| 8 | Not tested: SMOTE / undersampling (library not allowed; synthetic copies of few events), Poisson (no usable signal to model), local load near the ball (optional, Mila's decision) | Decided in the plan |
