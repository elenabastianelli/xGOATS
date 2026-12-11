# Task 3 (shots and fouls in the next 30 s, optional): results (11 Dec, Mila)

Plan: `xGOATs_Task3_Enhancement_Plan.md` plus Mila's corrections of 11 Dec. All six matches, each left out once.
Scored with the kit's points on the **official Task 3 windows**: +3 right, −1 wrong.

Code (NumPy only):
- `harness/task3_build.py`: windows, labels and clues;
- `harness/task3_phaseB.py`: descriptive look at single clues;
- `harness/task3_models.py`: models and load check;
- `harness/make_task3_figure.py`: graph.

## Verdict

**Keep the official baseline [0, 0] for both shots and fouls.**
- No logistic model beats "always no" reliably.
- Shots carry a weak signal (AUC up to 0.57).
- Fouls carry no usable signal: AUC below 0.5, and the models never say "yes" with confidence.
- Class weighting, a tuned threshold, denser training windows and physical load do not change this.

This confirms the 10 Dec result (`final_project/RESULTS_TASK3.md`), now with a fuller and fairer test.

![Task 3 results](figures/task3_results.png)

## Phase A. Data

| Match | Official windows | With a shot | With a foul |
|---|---|---|---|
| J03WMX | 53 | 9 | 3 |
| J03WOH | 39 | 11 | 9 |
| J03WOY | 36 | 6 | 5 |
| J03WPY | 50 | 10 | 7 |
| J03WQQ | 54 | 5 | 5 |
| J03WR9 | 52 | 4 | 10 |
| **Total** | **284** | **45 (15.8 %)** | **39 (13.7 %)** |

**Training windows (official eligibility: ball in play at the cutoff, ≥ 40 s of play before it, 30 s of the half
after it):**

| Set | Windows | With a shot | Distinct shots used (of 144) | Distinct fouls used (of 136) |
|---|---|---|---|---|
| S30 = official rule (every 30 s) | 284 | 45 | 46 | 40 |
| S5 (every 5 s) | 1,208 | 190 | 48 | 42 |
| S1 (every 1 s) | 5,707 | 882 | 49 | 43 |

- **Denser windows add rows, not events.** 20× more windows add only 3 distinct shots. About two thirds of all shots
  and fouls happen less than 40 s after a restart, where the official rule never places a cutoff.
- **No future data:** the clues are identical when recomputed on the kit's `prefix()` (204 of 204 cutoffs).

## Phase B. One clue at a time (descriptive only)

Event rate in the most "dangerous" windows (top 10 / 5 / 2 % of each clue), 1-s windows, base rate 15.5 % (shots) and
14.5 % (fouls):

| Clue | Top 10 % | Top 5 % | Top 2 % |
|---|---|---|---|
| Shots: distance to the **nearest** goal | 11 % | 8 % | 5 % |
| Shots: distance to the **attacked** goal (added after Phase B) | 31 % | 28 % | 25 % |
| Shots: angle to the **attacked** goal | 31 % | 33 % | 24 % |
| Shots: attackers in the penalty area | (ties) | 30 % | 29 % |
| Shots: ball speed toward the nearest / attacked goal | 15 % / 15 % | 15 % / 15 % | 12 % / 14 % |
| Fouls: nearest opponent distance | 23 % | 26 % | 23 % |
| Fouls: opponent closing speed | 13 % | 13 % | 16 % |
| Fouls: opponents within 5 m | 17 % | 17 % | 17 % |
| Fouls: possession changes in the last 10 s | 16 % | 10 % | 3 % |

- **No single clue reaches 50 %**, overall or in any match except tiny groups. Combinations could still help
  (correction 1), so Phase C ran anyway.
- **"Nearest goal" was a poor definition:** a ball close to a goal is usually near the goal of the team defending it
  (goalkeeper, build-up), so shots are *rarer* there.
- **Transparency:** the "attacked goal" version was added after seeing this. It is reported as a second version, not
  a replacement. It is the definition the 10 Dec model used.

## Phases C and D. Models (each match left out once, official windows)

Points summed over the 6 left-out matches. Baseline (always "no"): **shots 672, fouls 696**.
- "Better / worse" = the number of matches where the model scores more / fewer points than the baseline.
- "Yes (right)" = how many times the model answered "yes", and how many of those were right.

**Shots, attacked goal** (the best version):

| Model | Training windows | Points | Better / worse than baseline | Yes (right) | AUC | Brier |
|---|---|---|---|---|---|---|
| B0 always no | – | 672 | – | 0 | – | – |
| B1 historical rate | official | 672 | 0 / 0 | 0 | – | 0.135 |
| M2 logistic L2 | S30 / S5 / S1 | 672 / 672 / 672 | 0 / 0 | 0 | 0.52 / 0.55 / **0.57** | 0.133 / 0.132 / 0.132 |
| I1 + class weighting (corrected) | S30 / S5 / S1 | **676** / 672 / 672 | **1 / 0** (S30) | 1 (1) | 0.54 / 0.55 / 0.57 | 0.132 / 0.132 / 0.133 |
| I2 + tuned threshold | S30 / S5 / S1 | 672 / 664 / 668 | 0 / 1 (S5, S1) | 0–2 (0) | 0.52 / 0.55 / 0.57 | 0.133 / 0.132 / 0.132 |
| M2 + load | S30 / S5 / S1 | 664 / 672 / 672 | 0 / 1 (S30) | 0–2 (0) | 0.53 / 0.55 / 0.57 | 0.135 / 0.133 / 0.133 |
| I1 + load | S30 / S5 / S1 | **676** / 672 / 668 | 1 / 0 (S30) | 1 (1) | 0.53 / 0.56 / 0.57 | 0.133 / 0.133 / 0.133 |

**Shots, nearest goal** (as planned): every model is at or below the baseline (660–668). AUC is 0.46–0.51, i.e. no
signal.

**Fouls:**
- All models without load: **696 = baseline**. They never answer "yes"; the largest probability is 0.17–0.34.
- With load and 1-s windows: 692 (one wrong "yes").
- **AUC 0.35–0.45: below a coin flip.** What the model learns on 5 matches does not hold on the 6th.

**Choices made inside the training matches:**
- Penalty: mostly C = 0.01 (the strongest tested), which keeps the models close to "no".
- The I2 threshold jumps between rounds (0.30–0.70), which shows instability.

## Phase E. Decision (separately for shots and fouls, correction 3)

| Event | Best option | Rule: beats baseline overall **and** in ≥ 4 of 6 matches | Decision |
|---|---|---|---|
| Shots | I1, attacked goal, S30: +4 points (one right "yes") | Better in **1** of 6 matches → **fails** | **Baseline (0)** |
| Fouls | none above baseline | – | **Baseline (0)** |

Phase F (new Codabench files) is not needed: `event_model.py` stays at the official baseline `[0, 0]`.

## Answers to the plan's research questions

1. **Do event-specific features with class-imbalance treatment beat the baseline?**
   - **No.** The shot clues (toward the attacked goal) rank windows a little better than chance (AUC 0.52–0.57),
     but never well enough to make a shot more likely than not.
   - Since the scoring rewards a "yes" only above 50 %, no model earns points reliably.
   - Class weighting with corrected probabilities behaves like the plain model. A tuned threshold is unstable and
     loses points.
2. **Does physical load add information?** **No.** With load, points are the same or lower for both events.
   This is prediction, not causation.

## Problems and limitations

| # | Problem | Why it matters |
|---|---|---|
| 1 | **Few real events:** 45 shot and 39 foul windows (46 and 40 distinct events); denser windows add only 3 | Any model learns from very little; small gains (+4 points = one answer) are luck-level |
| 2 | **Most shots and fouls are outside the official windows** (less than 40 s after a restart) | The situations that most often lead to shots (set pieces, quick attacks after restarts) are never asked about |
| 3 | **The "attacked goal" version was added after Phase B** | Reported as a second version; with it, the decision does not change |
| 4 | **Foul AUC below 0.5** | Relationships flip between matches (e.g. J03WR9: 10 fouls, only 4 shots) |
| 5 | Only 6 matches, 5 with the same home team | The hidden Codabench match may differ |
| 6 | Not tested: SMOTE, undersampling (library not allowed; synthetic copies of few events), Poisson (no signal to model) | Decided in the plan |
