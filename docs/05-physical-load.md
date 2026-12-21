# 5. Physical load: what does exertion add to the forecasts?

[← Task 2, pitch control](04-task2-pitch-control.md) · [Documentation index](README.md) · [Next: Task 3, shots and fouls →](06-task3-shots-and-fouls.md)

The project title, *Player Exertion and Pitch Control*, reflects a central question of the course: does the physical
effort a team has made in the recent past tell us anything about what happens next?

## 5.1 Measuring load from tracking data

The load of a team over the 40 seconds before the cutoff is defined from the players' accelerations:

$$
\text{load}_{\text{player}} = \sum_t \lvert a(t) \rvert\,\Delta t ,
\qquad
\text{load}_{\text{team}} = \text{mean of load}_{\text{player}} \text{ over the team's players},
$$

| Symbol | Meaning |
|---|---|
| *t* | each frame of the 40 seconds before the cutoff (1,000 frames) |
| *v(t)* | the player's velocity, obtained as the slope of his position with a Savitzky–Golay filter |
| *a(t)* | the rate of change of his speed \|*v*\|, obtained with the same filter: positive when accelerating, negative when decelerating |
| \|*a*\| | magnitude of the acceleration: accelerating and decelerating both cost energy |
| Δ*t* | time between frames, 1/25 s |
| mean | over the players on the pitch who were tracked for at least half of the 40 seconds |

**Why filtering matters.** Acceleration is a second derivative of position. Differentiating positions measured 25
times per second twice amplifies measurement errors of a few centimetres into large spurious accelerations. The
**Savitzky–Golay filter** (Savitzky & Golay, 1964) fits a low-order polynomial (here a parabola) through a short
window of frames (15 frames, 0.6 s) and takes the slope of the polynomial at the window centre, instead of the noisy
slope between two consecutive points. Two further cleaning steps are applied: positions reached by a step faster than
12.5 m/s are discarded as tracking errors, and only frames before the cutoff are used.

<p align="center">
  <img src="figures/smoothing.png" width="85%" alt="Raw and filtered acceleration of one player"><br>
  <sub><b>Figure 5.1.</b> Acceleration of one player over the 24 seconds before one cutoff, on the same scale. Top:
  computed directly from the recorded positions. Bottom: after Savitzky–Golay filtering.</sub>
</p>

Until 13 December the models used the raw computation. On 14 December it was found to measure mostly noise: over the
whole team the raw load was about seven times the filtered one (typical values 207 and 28), and the two were
essentially uncorrelated (correlation between −0.17 and −0.02). From then on, every model used the filtered measure,
following the method taught in Week 2 of the course (`experiments/load_savitzky_golay.py`).

## 5.2 What load added

<p align="center">
  <img src="figures/effort.png" width="85%" alt="Final models with and without load"><br>
  <sub><b>Figure 5.2.</b> The final models trained with and without the two load features, leave-one-match-out on the
  six matches. "← submitted" marks the version uploaded to the competition.</sub>
</p>

| Task | Without load | With load | Submitted |
|---|---|---|---|
| Task 1, mean per-match macro F1 (pooled) | 0.647 (0.690) | 0.650 (0.692), better in 4 of 6 matches | without load |
| Task 2, mean control MAE 0–40 s | **8.18**, better in 6 of 6 matches | 8.32 | with load (sets B and C) |

- **Task 1.** Adding load improves the score by a margin too small to be distinguished from noise. On the hidden
  match, the variants without load (and without match momentum) scored higher, so the final model has no load
  feature.
- **Task 2.** Load is used in the ridge sets for seconds 11–40 because that version performed best on the hidden
  match. On the six matches the same model without load is slightly better.

### Earlier analyses

- **Load first** (10 December, raw load): the models were rebuilt adding feature groups one at a time, starting with
  load alone. Load alone barely improved on persistence for the switch count (2.81 against 2.84) and was worse than
  persistence for pitch control (10.15 against 9.92); every other group added more (`experiments/load_first_ladder.py`).
- **Alternative measures** (10 and 12 December): five alternative definitions, including load over the last
  10 seconds and load of the players contesting the ball; none consistently improved either task
  (`experiments/load_alternative_measures.py`, `experiments/task2_load_variants.py`).
- **Longer windows** (14 December): filtered load over the last 1, 2, 5 and 10 minutes did not help either.

## 5.3 Interpretation

Measured properly, the physical load of the last 40 seconds adds almost nothing to what the other features already
capture: including or excluding it changes the scores by less than two submissions of the same model differ. This
does not mean that exertion is irrelevant to football. Plausible explanations are that:

1. the consequences of fatigue (a team losing space, failing to press) are already visible in the positional
   features, which the models see directly;
2. 40 seconds, or even 10 minutes, is too short a window for fatigue to affect the next 40 seconds measurably;
3. six matches are too few to detect a small effect.

These analyses concern prediction, not causation: they show whether load improves a forecast, not whether load
causes changes in possession or space. Measuring locomotor demands more precisely, for instance from metabolic power
models (Mortensen & Bornn, 2020), and studying longer time scales are natural extensions.

---

[← Task 2, pitch control](04-task2-pitch-control.md) · [Documentation index](README.md) · [Next: Task 3, shots and fouls →](06-task3-shots-and-fouls.md)
