# 3. Task 1: forecasting possession

[← Methods](02-methods.md) · [Documentation index](README.md) · [Next: Task 2, pitch control →](04-task2-pitch-control.md)

**Question.** At the cutoff, one team has the ball. Which team will have it in each of the next 40 seconds?
**Code.** `submission/forecast_model.py`, `submission/two_step.py`; training: `pipeline/train_final_task1.py`;
evaluation: `evaluation/evaluate_final_task1.py`.

## 3.1 What happens after the cutoff

<p align="center">
  <img src="figures/keep_curve.png" width="80%" alt="Share of windows in which the team in possession still has the ball, by second"><br>
  <sub><b>Figure 3.1.</b> Share of the 1,839 windows in which the team in possession at the cutoff still has the ball,
  second by second.</sub>
</p>

One second after the cutoff the same team almost always has the ball; after 5 seconds it does in 84 % of windows;
after 40 seconds only in 59 %, not far from a coin toss. The far future is intrinsically hard to forecast.

<p align="center">
  <img src="figures/changes_hist.png" width="80%" alt="Distribution of the number of possession changes per window"><br>
  <sub><b>Figure 3.2.</b> Number of possession changes in the 40 seconds after the cutoff, over the 1,839 windows.</sub>
</p>

Possession changes 2.84 times per window on average; in 18 % of windows it never changes, and in about one window
in five it changes five times or more (for example during a contested phase in midfield).

**The trap of per-second classification.** In any single second, the team in possession at the cutoff is more
likely than not to still have the ball. A model that labels each second independently with its most likely team
therefore almost never predicts a change. Early models fell into this trap: they predicted about one change per
window against a true average of 2.84. The final model predicts 2.80.

## 3.2 A three-stage model

To avoid the trap, the forecast is split into three stages:

```mermaid
flowchart LR
    F["13 features<br/>at the cutoff"] --> S1["Stage 1 · WHERE<br/>40 logistic regressions<br/>P(keep) in each second<br/>+ 3-second smoothing"]
    T["Match tempo<br/>(last 5 and 10 min)"] --> S2["Stage 2 · HOW MANY<br/>N = round(0.54 × tempo)"]
    S1 --> S3["Stage 3 · DECODING<br/>first change at a threshold,<br/>others by dynamic programming"]
    S2 --> S3
    S3 --> O["40 possession labels<br/>(1,000 frames)"]
```

**Stage 1** estimates, for each second *s* = 1, …, 40, the probability that the team in possession at the cutoff
has the ball in that second:

$$
q_s = \sigma\big(b_s + w_{s,1}\tilde x_1 + \dots + w_{s,13}\tilde x_{13}\big), \qquad s = 1,\dots,40 .
$$

Each second has its own intercept and weights (40 × 14 = 560 parameters), so a feature can matter at second 3 and not
at second 30. The regressions use a strong L2 penalty (*C* = 0.001) and the sample weights of §3.4.

## 3.3 Features

"We" denotes the team in possession at the cutoff.

| # | Feature | Description |
|---|---|---|
| 1–6 | **Principal components PC1–PC6** of 24 game-state features | Time since the last change of possession; changes in the last 40 s and 2 min; our share of possession in the last 1 and 5 min; ball position; our pitch control; opponents near the ball and pressure on the ball carrier; space offered by team-mates; ball speed; loose ball, ball near a touchline or goal line, ball about to go out; changes of pressure, ball position and control over the last 3 s; and, when the ball is in the air, which team is likely to reach it first |
| 7–8 | Long-pass and short-pass share | Share of our passes in the current half classified as long (or short) in the event log; 1/3 each before the first pass |
| 9 | Defenders goal-side of the ball | Outfield players of the defending team between the ball and their own goal (0–10) |
| 10 | Attackers ahead of the ball | Our outfield players further forward than the ball |
| 11–13 | Ball-carrier role | Depth of the carrier in our formation (0 = deepest, 1 = most advanced), goalkeeper indicator, and lateral position; the carrier is our player nearest the ball, and roles are inferred from average positions over the last 5 minutes |

The features were inspired by the football-analytics literature on pressure (Andrienko et al., 2017), pass
difficulty (Anzer & Bauer, 2022), space (Fernández & Bornn, 2018) and pressing (Merckx et al., 2021).

**Principal components.** The 24 game-state features overlap considerably, so they are summarised by six principal
components, which retain about 65 % of their (weighted) variance:

<p align="center">
  <img src="figures/pca_var.png" width="75%" alt="Variance explained by the principal components"><br>
  <sub><b>Figure 3.3.</b> Share of the variance of the 24 game-state features captured by each principal component
  (high-tempo windows weighted more, §3.4).</sub>
</p>

| Component | Dominant pattern |
|---|---|
| PC1 | Safe possession in our own half: team-mates nearer the ball than opponents, little pressure, we would reach a loose ball first |
| PC2 | Ball in the air or loose and moving fast, intended receiver far away |
| PC3 | Settled possession: few recent changes, a large share of possession and of the pitch |
| PC4 | Ball in central areas, away from the touchlines and not about to go out |
| PC5 | Recent contested phase, but with space, a free passing lane and first access to the ball |
| PC6 | Rising pressure on the carrier, but a free passing lane |

### Three features, examined individually

Before a feature was given to a model, its relation with the outcome was examined directly (no model involved).

<p align="center">
  <img src="figures/d_behind.png" width="80%" alt="Retention rate by number of defenders goal-side of the ball"><br>
  <sub><b>Figure 3.4.</b> Share of windows in which the team in possession still has the ball 5 seconds later, by the
  number of defenders goal-side of the ball. Groups with fewer than 10 windows are not shown.</sub>
</p>

With all ten outfield defenders goal-side of the ball, the attacking team is building up in front of a set defence
and still has the ball 5 seconds later in 98 % of windows. With three or fewer defenders goal-side, the ball is
already behind the defensive line, often loose, and is retained only about one time in three.

<p align="center">
  <img src="figures/longpass.png" width="80%" alt="Retention by long-pass share"><br>
  <sub><b>Figure 3.5.</b> Possession in seconds 21–40 by quintile of the long-pass share of the team in possession.</sub>
</p>

In the quintile of windows where the team in possession had played the highest share of long passes, it has the ball
in only 39 % of seconds 21–40, against 64–69 % in the other quintiles: a long pass is a gamble that often ends with the
opponent.

<p align="center">
  <img src="figures/role.png" width="80%" alt="Retention by role of the ball carrier"><br>
  <sub><b>Figure 3.6.</b> Retention after 5 seconds by the role of the ball carrier at the cutoff.</sub>
</p>

A defender in possession usually finds a team-mate (93 % retention after 5 s); a forward, surrounded by opponents and
attempting riskier actions, retains the ball only 60 % of the time. The dataset does not provide playing positions,
so roles are inferred from average positions; checked against the official team sheets, the goalkeeper was always
identified correctly.

## 3.4 Learning mostly from high-tempo phases

Windows from busy phases of play, where possession changes often, are given more weight in training:

$$
s_i = \text{tempo}_i^{\,2}\,\big(1 + 0.3\, n_i\big) \quad\text{(regressions)},
\qquad
s_i^{\text{PCA}} = \text{tempo}_i^{\,2}\,\big(1 + 1.0\, n_i\big) \quad\text{(principal components)},
$$

where tempoᵢ is the number of possession changes per minute of play before the cutoff (mean of the last 5 and 10
minutes) and *nᵢ* is the number of changes in the 40 seconds after it. *nᵢ* is known only for training windows: it
decides how much a past window counts and is **never** used at prediction time. Weights are rescaled to mean 1. For
example, a calm window (tempo 3, no subsequent change) receives 9, a busy one (tempo 7, four changes) 108.

<p align="center">
  <img src="figures/weights_tempo.png" width="80%" alt="Share of training weight by tempo quintile"><br>
  <sub><b>Figure 3.7.</b> Share of the total training weight received by each tempo quintile of the 1,839 windows.</sub>
</p>

The busiest fifth of the windows receives 45 % of the training weight, the calmest fifth 4 %. On the hidden match, a
busy one, this weighting produced the largest gain of the final week (macro F1 0.583 → 0.622); on the six calmer
matches it changes almost nothing (mean per-match F1 0.647 with and without it).

## 3.5 What the model learned

<p align="center">
  <img src="figures/clues.png" width="85%" alt="Weights of the final model"><br>
  <sub><b>Figure 3.8.</b> Weights of the final model trained on all six matches, averaged over seconds 1–10 and over
  seconds 21–40. Positive weights push towards "the team keeps the ball", negative weights towards "it loses it".</sub>
</p>

- All weights are small (the largest is 0.15, against 0.38 for the same feature in version 4): the strong penalty
  makes the model rely on the average retention curve and only moderately on the details of each window.
- Early in the window, the defensive shape matters most: many defenders goal-side of the ball and many attackers ahead
  of it indicate calm build-up play; a ball carrier who plays high up the pitch loses the ball more often.
- A high long-pass share predicts losing the ball, increasingly so later in the window; a high short-pass share
  predicts keeping it.

These weights describe what helps the forecast; they do not establish causal effects.

## 3.6 Stage 2: how many changes

<p align="center">
  <img src="figures/tempo.png" width="80%" alt="Number of changes against recent tempo"><br>
  <sub><b>Figure 3.9.</b> Grey: each window (jittered vertically). Black: mean number of changes for windows of similar
  tempo. Green: the rule used by the model.</sub>
</p>

$$
\text{tempo}_m = \frac{\text{possession changes in the last } m \text{ minutes}}{\text{minutes of play in the last } m \text{ minutes}},
\qquad
\text{tempo} = \frac{\text{tempo}_5 + \text{tempo}_{10}}{2},
\qquad
N = \operatorname{round}(k \cdot \text{tempo}),
$$

with $k = \sum_i n_i / \sum_i \text{tempo}_i$, the maximum-likelihood estimate of a Poisson model with mean
proportional to tempo (*k* = 0.54; between 0.51 and 0.57 across folds). For example, a tempo of 5 changes per minute
gives 0.54 × 5 = 2.7, so *N* = 3.

The tempo separates calm matches from busy ones well, but within a match it barely distinguishes calm windows from
busy ones: the same tempo can be followed by zero or by eight changes. Even the lowest observed tempo (1.9) gives
*N* = 1, so the model always predicts at least one change, although 18 % of windows have none.

## 3.7 Stage 3: placing the changes

The 40 probabilities and the count *N* are turned into one sequence of labels in three steps.

1. **Smoothing.** Each probability is replaced by the mean of itself and its two neighbours (at the edges the missing
   neighbour is replaced by the second itself): $\tilde q_s = (q_{s-1} + q_s + q_{s+1})/3$.
2. **First change.** The first change is placed at the first second whose smoothed probability falls below a
   time-varying threshold *θₛ*: 0.58 for seconds 1–10, 0.56 for 11–25, 0.55 for 26–40. If no second falls below its
   threshold (45 % of windows), this step is skipped.
3. **Remaining changes.** Among all label sequences with the remaining number of changes, the one that maximises the
   expected number of correct seconds,
   $E(r) = \sum_s \big[r_s \tilde q_s + (1 - r_s)(1 - \tilde q_s)\big]$,
   is found exactly by dynamic programming. If the changes do not fit in the remaining seconds, fewer are placed
   (4 % of windows); a variant that always placed exactly *N* changes scored lower on the hidden match.

<p align="center">
  <img src="figures/threshold.png" width="80%" alt="Mean smoothed probability and the threshold"><br>
  <sub><b>Figure 3.10.</b> Green: mean smoothed probability of keeping the ball (leave-one-match-out forecasts). Black:
  the decoding threshold.</sub>
</p>

Early in the window the model is reliable, so a probability below 0.58 signals a real event (a loose ball, a forward
under pressure). Late in the window the mean probability drifts towards about 0.56 anyway; a lower threshold avoids
calling a change on that drift alone. The thresholds were selected on the hidden match (0.629 → 0.631); on the six
matches the effect is negligible (0.6476 → 0.6471).

<p align="center">
  <img src="figures/placement.png" width="85%" alt="Placing the first change"><br>
  <sub><b>Figure 3.11.</b> One window of match 6, forecast by a model trained without match 6. Stage 2 predicts one
  change. Pure dynamic programming places it at the end of the window; the threshold rule places it at second 9.</sub>
</p>

In this window the ball was actually lost after one second: the pure dynamic-programming rule gets 5 % of the seconds
right, the threshold rule 82 %. Over all windows the two rules differ in 31 % of the windows; the threshold rule is
better in 303 and worse in 268, and raises the mean per-match F1 from 0.643 to 0.647.

### Two examples

<p align="center">
  <img src="figures/example_good.png" width="85%" alt="A good forecast"><br>
  <img src="figures/example_typical.png" width="85%" alt="A typical forecast"><br>
  <sub><b>Figure 3.12.</b> Two windows forecast by models that never saw the match. Dashed line: threshold.</sub>
</p>

- **Example A (match 2).** The probability of keeping the ball falls quickly and crosses the threshold at second 7;
  Stage 2 predicts three changes. The forecast is right in 86 % of the seconds, persistence in 14 %.
- **Example B (match 4), more typical.** The probability declines slowly and reaches the threshold only at second 34.
  Stage 2 predicts two changes, exactly right, but the model cannot tell *when*: the real loss came after 14 seconds.
  The forecast is right in 74 % of the seconds, persistence in 77 %.

Over all windows, the model gets more seconds right than persistence in 38 % of windows, the same in 6 % and fewer in
56 %, but its gains are larger than its losses (9 % against 5.5 % of the seconds on average): 69.5 % of all seconds
are correct, against 69.0 % for persistence. The model is good at *how many* and weaker at *when*.

## 3.8 Results on the six matches (leave-one-match-out)

<p align="center">
  <img src="figures/task1_results.png" width="85%" alt="Task 1 results, pooled"><br>
  <sub><b>Figure 3.13.</b> Macro F1 and switch-count MAE, all 1,839 windows pooled, each match left out once.</sub>
</p>

| Model | Pooled macro F1 ↑ | Mean per-match F1 ↑ | Switch-count MAE ↓ |
|---|---|---|---|
| Persistence | 0.685 | 0.642 | 2.84 |
| Staff baseline (retrained with the same protocol) | 0.599 | – | 2.33 |
| Version 4 (14 Dec) | **0.711** | **0.669** | **1.86** |
| **Final model (19 Dec)** | 0.690 | 0.647 | 1.93 |

<p align="center">
  <img src="figures/task1_bands.png" width="80%" alt="Task 1 macro F1 by 10-second band"><br>
  <sub><b>Figure 3.14.</b> Pooled macro F1 by 10-second band.</sub>
</p>

| Band | 0–10 s | 10–20 s | 20–30 s | 30–40 s |
|---|---|---|---|---|
| Persistence | 0.836 | 0.688 | 0.625 | **0.592** |
| Final model | **0.851** | **0.693** | **0.640** | 0.575 |

The final model is ahead of persistence in the first 30 seconds and behind it in the last 10, where it calls changes
that do not occur in the calmer six matches.

<p align="center">
  <img src="figures/task1_matches.png" width="85%" alt="Task 1 by match"><br>
  <sub><b>Figure 3.15.</b> Each match scored on its own by a model that never saw it.</sub>
</p>

| Match | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Changes per window | 3.2 | 4.5 | 3.4 | 3.3 | 2.6 | 1.4 |
| Macro F1, persistence | **0.687** | 0.621 | 0.647 | **0.642** | 0.663 | 0.594 |
| Macro F1, final model | 0.680 | **0.635** | **0.651** | 0.618 | **0.675** | **0.623** |
| Switch MAE, persistence | 3.21 | 4.48 | 3.40 | 3.28 | 2.61 | 1.39 |
| Switch MAE, final model | **2.52** | **2.94** | **1.99** | **2.00** | **1.56** | **1.20** |

The final model beats persistence on F1 in four of six matches and on the switch count in all six.

### Ablation of the final settings (mean per-match F1, leave-one-match-out)

| Variant | Mean per-match F1 | Switch-count MAE |
|---|---|---|
| Final model | 0.6471 | 1.93 |
| Uniform threshold 0.55 (18 Dec model) | 0.6476 | 1.93 |
| No sample weights | 0.6465 | 1.95 |
| No smoothing | 0.6465 | 1.93 |
| Dynamic programming only (no threshold) | 0.6429 | 1.94 |
| With physical load (two more features) | 0.6500 | 1.93 |
| Version-4 settings (*C* = 0.01, threshold 0.5, no smoothing, no weights) | 0.6629 | 1.94 |

On the six matches, the settings of version 4 score better than the final ones; on the hidden match the order is
reversed (0.559 against 0.631). The two report cards reward different settings (§2.5); the submitted model is the one
that performed best on the match that counted.

## 3.9 The hidden test match

<p align="center">
  <img src="figures/hidden_road.png" width="85%" alt="Successive submissions on the hidden match"><br>
  <sub><b>Figure 3.16.</b> Task 1 macro F1 of the successive submissions that were kept, as shown by the competition
  leaderboard (16–19 December). Each row keeps every change of the rows above. Dashed line: persistence.</sub>
</p>

1. **A simpler starting point.** Version 4 (with physical load and match momentum) scored 0.531; a variant without
   those features scored 0.559 and became the new base.
2. **Stronger regularisation** (*C* from 0.01 to 0.001), more predicted changes and decoding adjustments: 0.583.
3. **Tempo-based sample weights** (§3.4), introduced in five steps: 0.622, the largest gain. The Poisson rule for
   the count reduced the switch-count error to 1.73.
4. **Re-balanced weights** (0.3 for the regressions, 1.0 for the PCA): 0.629.
5. **Time-varying threshold** (0.58 / 0.56 / 0.55): **0.631**, switch-count MAE **1.71**; first place on the leaderboard
   of the final evaluation phase when it closed.

Differences smaller than about 0.001 cannot be distinguished from chance on a single match.

## 3.10 Ideas that were not retained

<p align="center">
  <img src="figures/day3_ideas.png" width="85%" alt="Ideas tested on the last day"><br>
  <sub><b>Figure 3.17.</b> Ideas tested on 19 December, starting from the 18 December model: change of the mean
  per-match F1 on the six matches (left) and of the hidden-match F1 (right). Only the time-varying threshold was kept.</sub>
</p>

Tested on the last day ([`experiments/final_week/`](../experiments/final_week)): other weighting exponents, fewer
features, five tempo-specific models, players' speeds (as features, inside the PCA, or as their own components), one
PCA per feature group, pass direction, and team-identity indicators. The two report cards usually agreed that an idea
was harmful (for example, tempo-specific models: −0.006 on the six matches, −0.042 on the hidden match); they could not
separate small improvements.

<p align="center">
  <img src="figures/tried.png" width="85%" alt="Ideas tested between 12 and 14 December"><br>
  <sub><b>Figure 3.18.</b> Ideas tested between 12 and 14 December on the six matches (mean per-match F1), compared
  with the model of that day.</sub>
</p>

Match momentum and physical load helped slightly in these earlier tests and were part of version 4; on the hidden
match the variant without them performed better, so neither is in the final model. Thirty-seven further football
features (duels, clearances, crosses, set pieces, team shape and others) were also tested one at a time and in
combination, with randomly generated control features; only the pass-length shares showed a robust gain and were
kept (`experiments/task1_football_features_one_by_one.py`).

---

[← Methods](02-methods.md) · [Documentation index](README.md) · [Next: Task 2, pitch control →](04-task2-pitch-control.md)
