# 4. Task 2: forecasting pitch control

[← Task 1, possession](03-task1-possession.md) · [Documentation index](README.md) · [Next: Physical load →](05-physical-load.md)

**Question.** What share of the pitch will the home team control in each of the 1,000 frames of the next 40 seconds?
(The away team controls the rest.)
**Code.** `submission/control_model.py`, `submission/t2_extra.py`, `submission/tt2_features.py`; evaluation and
reconstructed training: `evaluation/reconstruct_final_task2.py`.

## 4.1 Overview

Pitch control evolves slowly at first and then increasingly fast. The final model combines two views of its future:

1. **Ridge regressions** predict the change of home control from features of the current situation;
2. a learned **player-movement model** predicts where each player will be, and computes the pitch control implied by
   those positions.

The two forecasts are blended and then post-processed (shrinkage and mean reversion).

```mermaid
flowchart LR
    X["Features at the cutoff<br/>(35–51 per set)"] --> R["3 sets of 40 ridge regressions<br/>A: 1–10 s · B: 11–30 s · C: 31–40 s"]
    P["Player positions<br/>and velocities"] --> M["Movement model<br/>positions after 1–30 s"]
    M --> V["Voronoi control<br/>of the moved players"]
    V --> X
    R --> B["Blend with the<br/>movement forecast"]
    V --> B
    B --> I["Interpolate to<br/>1,000 frames"]
    I --> S["Shrink the change,<br/>revert towards the<br/>half's mean control"]
```

## 4.2 Ridge regressions

Each regression predicts the change of home control from the cutoff to second *s*:

$$
\Delta\hat c_s = b_s + w_{s,1}\tilde x_1 + \dots + w_{s,K}\tilde x_K , \qquad s = 1,\dots,40 .
$$

Three sets of 40 regressions are trained, each with its own feature set, and each is used only for the seconds where
it performed best on the hidden match:

| Set | Used for | Features | Difference |
|---|---|---|---|
| A | seconds 1–10 | 51 | all features except physical load |
| B | seconds 11–30 | 48 | with physical load; without five short-horizon projections |
| C | seconds 31–40 | 35 | with physical load; without the movement-model features and the same five projections |

All sets use *α* = 100 and sample weights proportional to tempo⁴ (tempo as in Task 1, rescaled to mean 1), so that
high-tempo windows count much more in training.

### Features

| Group | Features | Description |
|---|---|---|
| Current state (2) | control now; possession | Exact home control at the cutoff; +1 if the home team has the ball, −1 otherwise |
| Game state, signed (15) | possession history, ball position, pressure, support, ball speed, ball near a line, … | The Task 1 game-state features, multiplied by +1 or −1 according to the team in possession (§2.2) |
| Trend and tempo (4) | control trend; projections 2 s and 5 s; tempo of the last 5 min | Recent change of control; control if every player kept running in a straight line, minus control now |
| Physical load (2, sets B and C) | load of each team | Chapter 5 |
| Constant-velocity projections (9) | pc0.5–pc4, pf0.5–pf2 | Home control if every player keeps the velocity of the last 0.4 s (pc) or 0.2 s (pf) for 0.5 to 4 s, minus control now |
| Control history (8) | cm1, cm5, cm15, cm30, call; cd1, cd2, cd5 | Mean control over the last 1–30 s and over the half so far, minus control now; control now minus control 1, 2 and 5 s ago |
| Movement model (13) | mv1–mv10, mv15, mv20, mv30 | Home control with every player moved to the position predicted by the movement model after 1–30 s, minus control now |

For the projection and movement features, control is computed on a 1-metre grid (105 × 68 squares) with the Voronoi
rule of [§1.3](01-data-and-tasks.md#task-2-pitch-control).

## 4.3 The player-movement model

Pitch control is determined by player positions, so a forecast of positions gives a forecast of control. The naive
assumption that every player keeps running in a straight line works for a second or two and then fails badly. A small
movement model was therefore trained by ridge regression, one for each horizon *h* ∈ {1, …, 10, 15, 20, 30} seconds:

$$
\hat{\mathbf p}_h = \mathbf p + \beta_{h,1}\mathbf f_1 + \dots + \beta_{h,9}\mathbf f_9 ,
$$

| Symbol | Meaning |
|---|---|
| **p**, **p̂**ₕ | current position of the player and predicted position after *h* seconds (2-D vectors) |
| **f**₁, **f**₂ | the player's velocity over the last 0.2 s and over the last 1 s |
| **f**₃, **f**₄ | vector from the player to the ball; ball velocity |
| **f**₅ | mean velocity of the player's team |
| **f**₆ | *anchor*: vector from the player to his usual position in the team's shape (mean position relative to the team centroid over the last 30 s, moved with the current centroid) |
| **f**₇, **f**₈ | mean velocity of the opponents; vector from the team centroid to the opponents' centroid |
| **f**₉ | change of velocity over the last 0.4 s (acceleration) |
| *β*ₕ,ⱼ | the nine learned coefficients for horizon *h* (shared by the two coordinates) |

<p align="center">
  <img src="figures/movement_coef.png" width="85%" alt="Coefficients of the movement model"><br>
  <sub><b>Figure 4.1.</b> Two coefficients by horizon. Left: β₁ + β₂, the number of seconds of current velocity the
  model retains. Right: β₆, the fraction of the gap to the anchor position closed.</sub>
</p>

The model learned two simple regularities: a player keeps his current run for about one second (never more than
1.5 s), whatever the horizon, and over time he drifts back towards his usual position in the team's shape (36 % of the
way after 10 s, 73 % after 30 s).

<p align="center">
  <img src="figures/movement_error.png" width="80%" alt="Position error of the movement model"><br>
  <sub><b>Figure 4.2.</b> Mean distance between predicted and actual player positions, over all players of all
  windows.</sub>
</p>

| Horizon | Players stand still | Constant velocity | Movement model |
|---|---|---|---|
| 1 s | 2.14 m | 0.81 m | **0.74 m** |
| 10 s | 13.3 m | 22.2 m | **12.2 m** |
| 30 s | 18.5 m | 67.1 m | **17.7 m** |

<p align="center">
  <img src="figures/movement_pitch.png" width="90%" alt="Predicted and actual movement of the players over 10 seconds"><br>
  <sub><b>Figure 4.3.</b> One window of match 4: arrows from each player's position at the cutoff to his position
  10 s later, as predicted by constant velocity (left), by the movement model (middle), and in reality (right).</sub>
</p>

*Caveat:* the movement model was trained once on all six matches, so in the leave-one-match-out evaluation it has
seen the evaluated match. Its contribution is a small part of the forecast, but the Task 2 leave-one-match-out scores
are slightly optimistic for this reason.

## 4.4 From 40 numbers to 1,000 frames

1. **Blend** the ridge prediction with the movement-model forecast:
   $d_s = (1 - m_s)\,\Delta\hat c_s + m_s\,\text{mv}(s)$, with *mₛ* = 0.5 (seconds 1–10), 0.4 (11–20), 0.1 (21–30),
   0 (31–40).
2. **Interpolate.** Starting from the exact control at the cutoff, *c*₀, the forecast passes through *c*₀ + *dₛ* at the
   middle frame of each second and is linearly interpolated between them, giving one value per frame, clipped to
   [0, 1].
3. **Shrink** the predicted change: $\hat c(f) \leftarrow c_0 + g(f)\,(\hat c(f) - c_0)$, with *g* = 1 up to 5 s,
   0.8 at 10 s, 0.9 from 10 to 30 s and 1 after 30 s.
4. **Revert towards the mean.** $\hat c(f) \leftarrow (1 - a(f))\,\hat c(f) + a(f)\,\bar c$, where *c̄* is the home
   team's mean control in the current half so far and *a* grows from 0 (up to 10 s) to 0.13 at 30 s and 0.40 at 40 s.

<p align="center">
  <img src="figures/t2_settings.png" width="85%" alt="Blend, shrinkage and mean-reversion settings"><br>
  <sub><b>Figure 4.4.</b> The three post-processing settings over the 40 seconds. All were selected by comparing
  submissions on the hidden match.</sub>
</p>

Shrinkage corrects the tendency of regressions trained on high-tempo windows to predict large changes, most visibly
around 10 seconds. Mean reversion reflects the fact that, far ahead, a team's own average control in the half is a
sensible forecast.

### Example

<p align="center">
  <img src="figures/task2_example.png" width="85%" alt="A Task 2 forecast"><br>
  <sub><b>Figure 4.5.</b> One window of match 4, forecast by a model trained without match 4 (except the movement
  model, §4.3). At the cutoff the home team controls 59 % of the pitch.</sub>
</p>

Over the following 30 seconds the home team gradually lost space (from 59 % to about 49 %), then lost much more in
the last seconds (down to 28 %). The forecast drifted down in the right direction, more slowly, and turned slightly
upwards at the end because of mean reversion; the sudden final drop was not foreseeable at the cutoff. Mean absolute
errors in the four 10-second bands: 0.5, 3.3, 3.9 and 9.9 percentage points, against 0.7, 5.0, 10.6 and 16.5 for
persistence.

## 4.5 Results

### Six matches (leave-one-match-out)

<p align="center">
  <img src="figures/task2_bands.png" width="80%" alt="Task 2 error by band, six matches"><br>
  <sub><b>Figure 4.6.</b> Mean absolute error of home control by 10-second band, all 1,839 windows, each match left
  out once.</sub>
</p>

| Model | 0–10 s | 10–20 s | 20–30 s | 30–40 s | Mean 0–40 s |
|---|---|---|---|---|---|
| Persistence | 5.13 | 9.69 | 11.56 | 13.30 | 9.92 |
| Staff baseline | 5.14 | 9.98 | 12.39 | 13.18 | 10.17 |
| Version 4 (14 Dec) | **3.75** | **7.91** | **9.53** | **11.46** | **8.16** |
| **Final model (19 Dec)** | **3.75** | 8.03 | 9.73 | 11.78 | 8.32 |

Errors in percentage points; lower is better. The final model beats both baselines in every band and in all six
matches.

<p align="center">
  <img src="figures/task2_ladder.png" width="80%" alt="Contribution of each component"><br>
  <sub><b>Figure 4.7.</b> Mean error over 0–40 s on the six matches, adding one component at a time.</sub>
</p>

| Configuration (leave-one-match-out) | Mean 0–40 s |
|---|---|
| Three ridge sets only | 8.69 |
| + blend with the movement forecast | 8.51 |
| + shrinkage | 8.49 |
| + mean reversion (= final model) | 8.32 |
| Final model without physical load | 8.18 |
| Final model without tempo⁴ sample weights | **8.11** |
| Ridge sets only, without tempo⁴ weights | 8.22 |
| Version-4 recipe (one ridge set, no weights) | 8.16 |
| Version-4 recipe with tempo⁴ weights | 8.66 |

The blend with the movement model is the most useful post-processing step. The tempo⁴ weights cost about 0.2 points on
the six matches and were kept because they helped on the busier hidden match, as in Task 1.

### The hidden test match

<p align="center">
  <img src="figures/task2_hidden.png" width="80%" alt="Task 2 error on the hidden match"><br>
  <sub><b>Figure 4.8.</b> Mean absolute error by band on the hidden match, as shown by the competition leaderboard.</sub>
</p>

| Submission | 0–10 s | 10–20 s | 20–30 s | 30–40 s | Mean |
|---|---|---|---|---|---|
| Version 4 | 4.69 | 10.52 | 11.61 | 11.43 | 9.56 |
| First model of 18 Dec (new features, two ridge sets, tempo⁴ weights) | 4.38 | 9.35 | 10.65 | 10.76 | 8.79 |
| **Final model (19 Dec)** | **4.04** | **8.56** | **9.87** | **9.96** | **8.11** |

## 4.6 Reproducibility note

The final ridge sets were fitted during the final evaluation days and no training script was kept for the last
version. `evaluation/reconstruct_final_task2.py` rebuilds them: its forecasting pipeline gives exactly the same output
as `ControlModel.predict` (checked on 40 windows), and its refitted weights differ from the submitted ones by at most
0.03 in standardised units. The leave-one-match-out numbers of this chapter are therefore a close reconstruction, not
an exact one. With the submitted weights (trained on all six matches) the in-sample error on the six matches is 7.91,
against 8.32 out of sample. `pipeline/train_task2_ridge.py` trains the 18 December model (sets A and B).

---

[← Task 1, possession](03-task1-possession.md) · [Documentation index](README.md) · [Next: Physical load →](05-physical-load.md)
