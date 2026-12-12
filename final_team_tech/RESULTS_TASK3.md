# Task 3 (shots and fouls in the next 30 s, optional): results (11 Dec, Mila; revised after the review; round 2 on 12 Dec)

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
- `harness/make_task3_figure.py`: graphs;
- round 2 (12 Dec): `harness/task3_round2_build.py` (6 new clues + no-future check), `harness/task3_round2_models.py`
  (one clue at a time, correlations, models, rules), `harness/task3_facts.py` (football facts, descriptive),
  `harness/task3_horizons.py` + `harness/make_task3_horizon_figure.py` (how far ahead we can see, descriptive).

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
- **Round 2 (12 Dec), football ideas** (momentum, unmarked attackers, ball in the box, time since the ball changed
  team, duels, local load near the ball, plus two rules written in advance): **none of the 4 new configurations**
  beats the baseline. The best rule doubles the shot rate (32 % vs 16 %) but stays below the 50 % needed, and loses
  16 points. See "Round 2" below.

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

## Round 2 (12 Dec): football ideas, fixed in advance

**Why:** round 1 used the situation at the cutoff only (a photo). Round 2 adds how the situation is developing
(the video), from Mila's ideas. At most 3 new clues per event (about 49 shots and 43 fouls), all fixed before any result.

| Event | New clue | Definition |
|---|---|---|
| Shots | `momentum_10s` | Metres the ball advanced toward the attacked goal in the last 10 s |
| Shots | `unmarked_near_goal` | Attackers within 25 m of the attacked goal with no opponent within 3 m |
| Shots | `box_last_20s` | 1 if the ball was inside the attacked penalty area in the last 20 s |
| Fouls | `time_since_switch` | Seconds since the ball last changed team (max 120) |
| Fouls | `duels_30s` | `TacklingGame` events in the last 30 s whose event time and availability time are ≤ the cutoff |
| Fouls | `local_load` | Mean effort40 of the 4 players (both teams) nearest the ball |

**Rules, written in advance and never tuned:**
- Shots: "yes" if momentum ≥ 20 m AND distance to the attacked goal ≤ 30 m AND at least 1 unmarked attacker.
- Fouls: "yes" if the ball changed team ≤ 5 s ago AND ≥ 2 duels in the last 30 s AND an opponent within 2 m.

**Checks:**
- No future: 204 of 204 sampled cutoffs are identical with the kit's `prefix()`.
- Late events: the availability rule removed 0 duels (duel events are never late).
- Same windows as round 1.

**One clue at a time** (most dangerous 2 % of the 1-s windows; base rate: shots 16 %, fouls 14 %):

| Clue | Event rate in those windows | Above 50 %? |
|---|---|---|
| Momentum | 11 % (lower than average) | No |
| Unmarked attackers near goal | 31 % | No; in 2 of the 3 matches with enough data |
| Ball in the box in the last 20 s (yes/no: 20 % of windows) | 17 % | No |
| Time since the ball changed team | 17 % | No |
| Duels in the last 30 s | 1 % (lower than average) | No |
| Local load near the ball | 15 % | No |

**Overlap with round-1 clues** (correlation, 1-s windows):
- unmarked attackers vs attackers in the box: 0.75;
- momentum vs distance to the attacked goal: −0.60;
- local load vs defending team's load: 0.59;
- time since switch vs possession changes in 10 s: −0.55;
- ball in the box vs attackers in the box: 0.41;
- duels vs time since switch: −0.42.

**Models and rules** (each match left out once, official windows, 1-s training windows, M2 as in round 1; baseline
672 points for shots, 696 for fouls):

| Event | Model | AUC per match | AP | "Yes" (right) | Points vs baseline | Better / worse matches |
|---|---|---|---|---|---|---|
| Shots | Reference: 4 round-1 attacked-goal clues (= WITHOUT the new ones) | 0.584 | 0.25 | 0 | 0 | 0 / 0 |
| Shots | 4 round-1 clues + 3 new | 0.593 | 0.23 | 0 | 0 | 0 / 0 |
| Shots | Rule (fixed) | – | – | 16 (6) | −16 | 1 / 5 |
| Fouls | Reference: 4 round-1 clues (= WITHOUT the new ones) | 0.499 | 0.12 | 0 | 0 | 0 / 0 |
| Fouls | 4 round-1 clues + 3 new | 0.518 | 0.13 | 0 | 0 | 0 / 0 |
| Fouls | Rule (fixed) | – | – | 12 (2) | −32 | 0 / 4 |

- The new clues barely change the models. Shots: AUC +0.009, but AP lower. Fouls: still a coin flip. No probability
  reaches 0.5, so the models never say "yes".
- On the 1-s windows, when the shot rule fires (227 windows), a shot follows 32 % of the time: double the base rate,
  but below 50 %. The foul rule: 18 % (246 windows).
- **Decision: keep the baseline [0, 0].** The condition for a further round (a group close to 50 %, or better in
  3–4 matches) is not met, so the reserve ideas (player roles, the Task 1 model's probability as an input) were not
  tested.
- Movement-based proxies (duels, closing in, effort) are not observed tackles or fouls.

## Football facts (descriptive only, 6 matches; not used by any model)

`harness/task3_facts.py`. Roles come from the official starting positions in the DFL match information files.
They are **not** in the Codabench input (only player IDs), so they are used for description only.

**Which team commits the fouls?** (who had the ball 1 s before)

| Fouler's team | Fouls | Share |
|---|---|---|
| Did NOT have the ball | 112 | 82 % |
| Had the ball | 24 | 18 % |

**Roles** (per player = divided by the number of starters in that role; substitutes and minutes not counted, so
approximate; "midfielder" includes wingers):

| Role | Starters | Fouls | Fouls per player | Shots | Shots per player |
|---|---|---|---|---|---|
| Defender | 45 | 41 | 0.9 | 20 | 0.4 |
| Midfielder | 58 | 59 | 1.0 | 77 | 1.3 |
| Forward | 17 | 36 | 2.1 | 47 | 2.8 |

- Shots: forwards shoot the most per player, then midfielders, then defenders.
- Fouls: midfielders and defenders commit most fouls in total (100 of 136) because there are more of them; per
  player, forwards foul about twice as often (pressing high, late challenges).
- In every window one team is defending, so "who has the ball" alone cannot tell when a foul will happen.

## How far ahead can we see? (descriptive only, not for the submission)

`harness/task3_horizons.py`, graph `harness/make_task3_horizon_figure.py`. **Only the horizon changes:**
- the same 1-s moments (official conditions);
- the same clues (round 1 + round 2);
- the same M2 logistic, each match left out once.

The label is "event (either team) within the next 5 / 10 / 15 / 20 / 30 s". The 30-s label equals the round-1 label.

![Task 3 horizons](figures/task3_horizons.png)

| Within… | Shots: base rate | **Shots: AUC per match** (lowest–highest) | Shots: rate in the riskiest 2 % | Fouls: base rate | **Fouls: AUC per match** (lowest–highest) | Fouls: rate in the riskiest 2 % |
|---|---|---|---|---|---|---|
| 5 s | 3.3 % | **0.82** (0.67–0.89) | 25 % (7.7× the base rate) | 2.6 % | **0.71** (0.64–0.75) | 1.8 % |
| 10 s | 6.2 % | 0.76 (0.65–0.82) | 23 % | 5.4 % | 0.63 (0.58–0.74) | 2.6 % |
| 15 s | 8.9 % | 0.71 (0.62–0.77) | 25 % | 7.9 % | 0.58 (0.50–0.63) | 3.5 % |
| 20 s | 11.4 % | 0.68 (0.57–0.74) | 26 % | 10.3 % | 0.56 (0.47–0.63) | 2.6 % |
| **30 s (official)** | 15.5 % | **0.63** (0.56–0.71) | 27 % (1.8×) | 14.5 % | 0.60 (0.39–0.72) | 8.8 % |

- **The shorter the horizon, the better the ranking.**
  - Shots: AUC 0.82 at 5 s → 0.63 at 30 s, the same direction in every match.
  - Fouls: 0.71 at 5 s → about 0.56–0.60 from 15 s on.
  - Close to the event, the situation gives it away; 30 s ahead, a lot can still happen.
- **A better AUC does not mean points.**
  - At 5 s the riskiest shot moments are 7.7 times the base rate, but that is still only about 25 %, half of the
    50 % a "yes" needs.
  - 17 moments went above p = 0.5 (shots, all horizons). None of them had a shot.
- **Fouls: the AUC comes from spotting calm moments**, not fouls. At 5 s the "riskiest" 2 % have fewer fouls than
  average.
- **Limits:**
  - Neighbouring 1-s moments overlap, so these AUCs are a little optimistic and not independent.
  - The 30-s AUC here (0.63) is higher than on the 284 official windows (0.59) because the test moments differ.
    Compare horizons within this table only.
  - Fouls at 30 s vary from 0.39 to 0.72 across matches.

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
| 8 | Not tested: SMOTE / undersampling (library not allowed; synthetic copies of few events), Poisson (no usable signal to model). Local load near the ball: tested in round 2 (no gain) | Decided in the plan |
| 9 | Round 2 rule thresholds (20 m, 30 m, 5 s, 2 duels, 2 m) come from football sense, not tuned | Tuning them on 6 matches would risk a lucky winner |
