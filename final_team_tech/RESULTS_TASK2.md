# Task 2 (pitch control): results

xGOATs Final Team Tech · 10 December 2026 · team plan, Phase 3 (ideas from Mila's
`xGOATs_forecasting_discussion_v2.html` and Elena's roadmap)

All numbers: official-format windows (1,839 windows, 6 matches), each match left out once, settings chosen on the
training matches only, control MAE in percentage points in the 4 Codabench bands (kit formula), NumPy only.

## Starting point

| Model | 0–10 s ↓ | 10–20 s ↓ | 20–30 s ↓ | 30–40 s ↓ |
|---|---|---|---|---|
| Persistence (baseline) | 5.13 | 9.69 | 11.56 | 13.30 |
| Mean control (baseline) | 11.87 | 12.41 | 13.11 | 13.77 |
| Staff baseline (kit) | 5.14 | 9.98 | 12.39 | 13.18 |
| Starting model (TT2 Ridge) | 3.96 | 8.32 | 10.14 | 11.72 |

The starting model beats every baseline in every band.

## A. Frame-level interpolation (Elena "Should"; Mila's idea A)

The model is unchanged. Its 40 forecasts are 1-second averages; instead of repeating each over its 25 frames (a
staircase), each is placed at the middle of its second and joined by straight lines, starting from the current
control at the cutoff. Script: `harness/phase3_task2.py`.

| Model | 0–10 s ↓ | 10–20 s ↓ | 20–30 s ↓ | 30–40 s ↓ |
|---|---|---|---|---|
| Starting model (staircase) | 3.96 | 8.32 | 10.14 | 11.72 |
| **A. Interpolation** | **3.94** | 8.32 | 10.14 | 11.72 |

Better in **6 of 6** matches in the bands 0–10, 10–20 and 20–30 s (0–10 s: −0.016 to −0.028 points), equal at 30–40 s.
**Verdict: positive but tiny.** Most of the error comes from real changes in control that cannot be foreseen, not
from the staircase. Kept: it costs nothing (no new variables).

---

## Physical load (TA feedback; the course's Task 2 question "how much future control does effort buy?")

**Method:** a hierarchical (blockwise) comparison and an ablation. The same model (Ridge, interpolated output) is
refitted with 6 sets of variables, on the same left-out matches; each reduced model is refitted, not a coefficient set
to zero. Load = effort40 (sum of |acceleration| × time over the last 40 s, divided by coverage, averaged over a
team's players), for home and away. Script: `harness/phase4_load.py`; details: `outputs/phase4/load.json`.

| Variables | 0–10 s ↓ | 10–20 s ↓ | 20–30 s ↓ | 30–40 s ↓ | 0–40 s ↓ |
|---|---|---|---|---|---|
| 1. Load only | 5.48 | 9.88 | 11.79 | 13.47 | 10.15 |
| 2. State only | 5.00 | 8.44 | 9.89 | 11.45 | 8.70 |
| 3. State + load | 4.97 | 8.42 | 10.06 | 11.60 | 8.76 |
| 4. All variables without load | **3.92** | **8.24** | **9.87** | **11.53** | **8.39** |
| 5. All variables with load (current model) | 3.94 | 8.32 | 10.14 | 11.72 | 8.53 |
| 6. All, with the kit's effort40 instead of ours | 4.03 | 8.33 | 10.01 | 11.70 | 8.52 |

| Comparison, match by match (0–40 s) | Mean difference | Matches better |
|---|---|---|
| Load added first (3 vs 2) | +0.05 (worse) | 3 of 6 |
| Load added last (5 vs 4) | +0.14 (worse) | 1 of 6 |
| Kit effort40 instead of ours (6 vs 5) | +0.04 | 3 of 6 |

- Load **on its own** is the weakest set; added first it does not help; added last it makes the forecast slightly
  **worse** in 5 of 6 matches, mostly at 20–40 s (it adds noise).
- Load correlates only weakly with the other variables (at most |r| = 0.32), mostly with possession history (time
  since the last switch, possession share): the team that had the ball recently has run more. Home and away loads
  are almost unrelated (r = 0.06). Load is never missing in these windows.
- **Answer for the report:** in our data, recent team effort (effort40) does not help forecast future pitch control
  once the current situation is known; the model is slightly better without it. This is prediction, not causation:
  it does not mean that effort does not matter.
- **Candidate change:** Task 2 model without load (0–40 s 8.53 → 8.39, better in 5 of 6 matches). Decided after the
  alternative load measures are tested.

### Alternative load measures (defined in the plan before testing)

Each measure replaces the current load in the full model and is compared with the same model without load, match
by match. Scripts: `harness/build_load_measures.py`, `harness/phase4_load_alternatives.py`; details:
`outputs/phase4/load_alternatives.json`.

| Load measure | 0–10 s ↓ | 10–20 s ↓ | 20–30 s ↓ | 30–40 s ↓ | 0–40 s ↓ | 0–40 s vs no load |
|---|---|---|---|---|---|---|
| No load | 3.92 | 8.24 | **9.87** | **11.53** | 8.39 | — |
| Current load (effort40, whole team) | 3.94 | 8.32 | 10.14 | 11.72 | 8.53 | worse, better in 1 of 6 |
| L1. Last 10 s, whole team | **3.89** | **8.13** | 9.92 | 11.55 | **8.37** | −0.05, better in 3 of 6 |
| L2. 3 players nearest the ball | 4.09 | 8.52 | 10.16 | 11.84 | 8.65 | worse in **6 of 6** |
| L3. 3 most advanced players | 4.17 | 8.50 | 10.18 | 11.99 | 8.71 | worse in **6 of 6** |
| L4. Home minus away | 3.91 | 8.29 | 10.03 | 11.63 | 8.47 | worse, better in 3 of 6 |
| L5. Load × control change | 3.94 | 8.32 | 10.14 | 11.72 | 8.53 | worse, better in 1 of 6 |

L1 (effort over the last 10 s), match by match against no load: 10–20 s better in **6 of 6** (−0.02 to −0.49
points), 0–10 s better in 4 of 6, but 20–30 s and 30–40 s worse in most matches.

**Verdict:** no measure of effort improves the 0–40 s forecast consistently. The only consistent signal is that
**effort in the last 10 s helps forecast control 10–20 s ahead** (all 6 matches), but it does not last: by 20–40 s it
adds noise. Effort of the players near the ball or in the front line makes the forecast worse in every match.

**Answer for the report** (wording from the code review, 10 Dec): "Recent physical load provides limited incremental
predictive value for possession and pitch-control forecasting. Short-window effort improved pitch-control predictions
at a specific horizon, but the improvement was not sustained across the full forecasting window. These findings are
predictive, not causal, and do not imply that physical effort is unimportant in football." We do not say that effort
"buys" control or that the analysis proves no effect.

**Caution on the comparison** (code review): the current load (effort40) is computed from positions with the TT2
filtering of tracking jumps, while L1–L3 use the kit's acceleration arrays. So L1–L3 differ from the current load in
their preprocessing as well as in their definition (time window or players), and the differences cannot be attributed
only to the window or the players chosen.

**Task 2 model choice:** without load (0–40 s 8.39; the simplest model with the lowest error, MIT rule). Using L1 only
for the first 20 s would be a new idea suggested by these results; it is noted, not adopted, to avoid tuning on the
test matches.

---

## Step-by-step ladder (same presentation as Table 6 of the TT2 report)

The TT2 Ridge with the variables added step by step, on Codabench's windows, smooth (interpolated) output. Script:
`harness/phase3_task2_ladder.py`; details: `outputs/phase3/task2_ladder.json`.

| Model | 0–10 s | 10–20 s | 20–30 s | 30–40 s | 0–40 s |
|---|---|---|---|---|---|
| Persistence (baseline) | 5.13 | 9.69 | 11.56 | 13.30 | 9.92 |
| Mean home share (baseline) | 11.87 | 12.41 | 13.11 | 13.77 | 12.79 |
| Staff baseline (Codabench starter kit) | 5.14 | 9.98 | 12.39 | 13.18 | 10.17 |
| Ridge, S0 State | 5.00 | 8.44 | 9.89 | 11.45 | 8.70 |
| Ridge, S1 + Zone & control | 4.58 | 8.46 | 9.95 | 11.54 | 8.63 |
| Ridge, S2 + Proximity & pressing | 4.57 | 8.42 | 9.93 | 11.53 | 8.61 |
| Ridge, S3 + Support area | 4.56 | 8.44 | 9.96 | 11.55 | 8.63 |
| **Ridge, S4 + Ball movement and projection = WITHOUT load (proposed)** | **3.92** | **8.24** | **9.87** | 11.53 | **8.39** |
| Ridge, S5 + Load = WITH load (the TT2 model) | 3.94 | 8.32 | 10.14 | 11.72 | 8.53 |

As in TT2, the largest gain comes from S4 (ball movement and players projected ahead), mostly in the first 10 s.
Adding load (S5) makes the forecast worse on Codabench's windows. The values are lower than in TT2 (S4 0–40 s: 11.3
→ 8.4) because Codabench's windows have no stoppages.

**Task 2 proposal:** Ridge S4, i.e. all TT2 variables WITHOUT load (load makes the forecast worse), smooth output.

**Team decision (10 Dec evening):** the final Task 2 model is S5, WITH load (load as its first variables), smooth
output: 3.94 / 8.32 / 10.14 / 11.72 (0–40 s 8.53). The course asks how much future control effort "buys", so the
submitted model keeps load; S4 without load stays as a check (`harness/load_first.py`).

### Why the Task 2 numbers changed from TT2

| Model (error, percentage points) | Windows | 0–10 s | 10–20 s | 20–30 s | 30–40 s | 0–40 s |
|---|---|---|---|---|---|---|
| Persistence (baseline) | TT2 | 7.2 | 13.9 | 16.6 | 18.3 | 14.0 |
| Persistence (baseline) | Codabench | 5.1 | 9.7 | 11.6 | 13.3 | 9.9 |
| Mean home share (baseline) | TT2 | 14.5 | 15.2 | 15.8 | 16.3 | 15.5 |
| Mean home share (baseline) | Codabench | 11.9 | 12.4 | 13.1 | 13.8 | 12.8 |
| Ridge S4 = WITHOUT load | TT2 | 4.9 | 11.2 | 13.8 | 15.2 | 11.3 |
| Ridge S4 = WITHOUT load | Codabench | 3.9 | 8.2 | 9.9 | 11.5 | 8.4 |
| Ridge S5 = WITH load | TT2 | 4.9 | 11.2 | 13.8 | 15.2 | 11.3 |
| Ridge S5 = WITH load | Codabench | 3.9 | 8.3 | 10.1 | 11.7 | 8.5 |

Same models, different windows: every number is lower now, the baselines too. Persistence predicts "control stays as
it is now", so its error is exactly how much control moves: after 30–40 s, 18.3 points in the TT2 windows and 13.3 in
Codabench's windows. Codabench only uses long periods of uninterrupted play; the TT2 windows also contained stoppages
(throw-ins, goal kicks, free kicks, corners), when both teams reposition and control jumps. The ranking is the same
as in TT2 (S4 best); what changed is that load (S5) now makes the forecast slightly worse. Smaller technical
differences (exact per-frame target instead of a 1-m grid at 5 Hz; smooth output) account for a few hundredths of a
point.

---

## Problems and limitations

| # | Problem | Why it matters |
|---|---|---|
| 1 | **Load adds noise**: with load (S5) the forecast is worse in 5 of 6 matches | The course's question ("how much control does effort buy?") gets a mostly negative answer |
| 2 | **At 30–40 s the extra variables do not help**: the simplest step S0 (11.45) is slightly better than the proposed S4 (11.53) | Beyond ~20 s the situation at the cutoff says little; long-horizon forecasts stay close to a simple model |
| 3 | **The smooth output gains almost nothing** (0–10 s: 3.94 → 3.92) | Most of the error is real change in control that nobody can foresee |
| 4 | **Effort over the last 10 s helps at 10–20 s but hurts at 20–40 s** | Using it only for the first 20 s would be an idea found by looking at the test results; not adopted, to avoid overfitting |
| 5 | **Only 6 matches, 5 with the same home team** | Results may not transfer fully to the private Codabench match |

## 13 Dec: the kit's exact control as the starting point, and the match's control level

`harness/phase9_task2_control_level.py`. Same final model (Ridge WITH load, home view, smooth output), each match left
out once, alpha chosen inside the training matches, kit bands. Only frames up to the cutoff are used.

| Model | 0–10 s | 10–20 s | 20–30 s | 30–40 s | 0–40 s | Better than V0, 0–40 s |
|---|---|---|---|---|---|---|
| Persistence | 5.13 | 9.69 | 11.56 | 13.30 | 9.92 | – |
| V0 final model until 12 Dec (starts from our 1-m grid control at 5 Hz) | 3.94 | 8.32 | 10.14 | 11.72 | 8.53 | – |
| **V1 starts from the kit's exact control at the cutoff (final since 13 Dec)** | **3.87** | 8.32 | 10.15 | 11.73 | 8.52 | 4/6 (0–10 s: 6/6) |
| V2 V1 + the match's control level (mean with the ball in play over 5 min, 10 min, since the start of the half) | 3.88 | 8.24 | 10.07 | 11.85 | 8.51 | 4/6 |
| V3 V2 + short means of the exact control (1 s, 5 s, 10 s, 1 min) | 3.87 | 8.23 | 10.00 | 11.73 | 8.46 | 4/6 |
| V4 V3 + its change over 1 s and 5 s | 3.88 | 8.24 | 10.00 | 11.73 | 8.46 | 4/6 |

- **V1** is the forecast's own starting point: the target is the kit's Voronoi, and our grid version differs from it by
  0.75 points on average at the cutoff. Starting from the exact value fixes the first seconds (better in 6 of 6
  matches) and changes nothing later. **Kept** (Elena, 13 Dec).
- **V2–V4** (the level the two teams settle on) help in some matches and hurt in others: 0–40 s J03WOY −0.67,
  J03WOH and J03WR9 −0.39, J03WPY −0.18, J03WMX +0.09, J03WQQ +0.54. Mixed, so **not kept**.

