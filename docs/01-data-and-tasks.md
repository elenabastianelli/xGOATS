# 1. Data and forecasting tasks

[← Documentation index](README.md) · [Next: Methods →](02-methods.md)

## 1.1 Tracking and event data

Professional stadiums are equipped with camera systems that record the position of every player and of the ball
**25 times per second**. Each recorded instant is called a *frame*; the sequence of frames is called *tracking data*.
Alongside the tracking data, an *event log* records every pass (with its length class: short, medium or long), shot,
foul, tackle and stoppage, each with a time stamp.

<p align="center">
  <img src="figures/pitch_moment.png" width="70%" alt="One frame of tracking data seen from above"><br>
  <sub><b>Figure 1.1.</b> One frame of one of the six matches, seen from above. Each dot is a player (blue: home team,
  orange: away team, eleven each); the white dot is the ball. Pitch coordinates run from −52.5 m to +52.5 m along the
  pitch and from −34 m to +34 m across it.</sub>
</p>

For every frame the data give:

- the positions *(x, y)* of the 22 players and of the ball;
- which team is in possession of the ball;
- whether the ball is in play or play is stopped.

### Dataset

The project used **six complete matches** of the German Bundesliga and 2. Bundesliga, released by the Deutsche
Fußball Liga (DFL) as part of the open dataset of Bassek, Rein, Weber and Memmert (2025), *An integrated dataset of
spatiotemporal and event data in elite soccer*, Scientific Data 12, 195
([doi:10.1038/s41597-025-04505-y](https://doi.org/10.1038/s41597-025-04505-y), CC BY 4.0).

| Match | Identifier | Home team | Away team |
|---|---|---|---|
| 1 | J03WMX | 1. FC Köln | FC Bayern München |
| 2 | J03WOH | Fortuna Düsseldorf | SSV Jahn Regensburg |
| 3 | J03WOY | Fortuna Düsseldorf | FC Hansa Rostock |
| 4 | J03WPY | Fortuna Düsseldorf | 1. FC Nürnberg |
| 5 | J03WQQ | Fortuna Düsseldorf | FC St. Pauli |
| 6 | J03WR9 | Fortuna Düsseldorf | 1. FC Kaiserslautern |

Each half contains about 70,000 frames. Five of the six matches share the same home team, which limits how far the
results can be generalised (see [chapter 8](08-limitations-and-future-work.md)).

A **seventh match**, withheld by the course organisers, was used for the final ranking. No team had access to its
data: the competition platform (Codabench) ran each submitted model on it and returned only the scores.

### Data conversion and validation

The organisers published the competition data in a specific format (one compressed NumPy file per half) and released
one match, J03WMX, in that format as public data. The folder [`converter/`](../converter) converts the raw DFL files
of all six matches into the same format. The conversion was validated against the official public match: every array,
every forecasting window and every target is identical, up to rounding errors below 10⁻⁷
(`converter/check_against_public.py`).

## 1.2 Forecasting windows

Every forecast starts at a moment called the **cutoff**. A model may use everything that happened before the cutoff
and nothing after it. The competition only asks for forecasts in stretches of continuous play:

- the ball must have been in play for the 40 seconds before the cutoff, and
- it must remain in play for the 40 seconds after it,

so that no throw-in, corner or free kick interrupts a forecast. Cutoffs are placed every second inside such
stretches. The six matches yield **1,839 forecasting windows** for Tasks 1 and 2, and **284** for Task 3.

> **No look-ahead.** The competition's own ingestion program truncates each match at the cutoff before passing it to
> a model. This was verified for the submitted models: scrambling all data after the cutoff left every forecast
> unchanged at 41 tested cutoffs (`pipeline/check_submission.py`).

## 1.3 The three tasks

### Task 1: possession

For each of the 40 seconds after the cutoff, predict which team has the ball. The answer is a sequence of 40 labels
(one per second, expanded to 1,000 frame labels).

<p align="center">
  <img src="figures/task1_strip.png" width="85%" alt="Possession in each of the 40 seconds after one cutoff"><br>
  <sub><b>Figure 1.2.</b> A real Task 1 target. In this window the away team had the ball at the cutoff, lost it for one
  second, regained it, lost it again after six seconds and won it back near the end: four changes of possession.</sub>
</p>

### Task 2: pitch control

For each of the 1,000 frames of the next 40 seconds, predict the share of the pitch "controlled" by each team.

<p align="center">
  <img src="figures/task2_curve.png" width="85%" alt="Home pitch control over the 40 seconds after one cutoff"><br>
  <sub><b>Figure 1.3.</b> A real Task 2 target: the home team controlled about 60 % of the pitch at first, then about
  half, and lost much of its space in the last seconds.</sub>
</p>

**Definition of pitch control.** The competition uses a *Voronoi* definition: each point of the pitch belongs to the
team of the nearest player, and a team's pitch control is the share of the pitch area that belongs to it.

$$
c_{\text{home}} \;=\; \frac{\text{area of the pitch whose nearest player is a home player}}{\text{total pitch area}},
\qquad c_{\text{away}} = 1 - c_{\text{home}}.
$$

<p align="center">
  <img src="figures/pitch_control.png" width="70%" alt="Voronoi pitch control of one frame"><br>
  <sub><b>Figure 1.4.</b> The frame of Figure 1.1 with each point coloured by the team of the nearest player. Home
  team: 59 % of the pitch; away team: 41 %.</sub>
</p>

The Voronoi definition is a simplification: a faster player may reach a point first even if a slower opponent is
closer. More realistic definitions model players' reachable regions over time (Fernández & Bornn, 2018); the
competition chose the Voronoi definition for its simplicity and reproducibility.

### Task 3 (optional): shots and fouls

For the next 30 seconds, answer two questions: *Will a shot occur?* and *Will a foul occur?* For each question a model
may answer yes, no, or abstain. Correct answers earn +3 points, wrong answers −1, abstentions 0.

## 1.4 Evaluation metrics

| Task | Metric | Meaning | Better |
|---|---|---|---|
| 1 | **Macro F1** | F1 score computed for each team (home, away) over all frames, then averaged. The F1 score of a team combines precision ("when we named this team, was it right?") and recall ("when it was this team, did we name it?"). Averaging over the two teams prevents a constant answer from scoring well | higher (1 = perfect) |
| 1 | **Switch-count MAE** | Mean absolute difference between the true and the predicted number of possession changes in a window | lower |
| 2 | **Control MAE** | Mean absolute error of the home team's pitch-control share, in percentage points, reported separately for 0–10, 10–20, 20–30 and 30–40 s | lower |
| 3 | **Points** | +3 per correct answer, −1 per wrong answer, 0 per abstention | higher |

For one team,

$$
F_1 = \frac{2\,TP}{2\,TP + FP + FN},
\qquad
\text{macro } F_1 = \tfrac{1}{2}\left(F_1^{\text{home}} + F_1^{\text{away}}\right),
$$

where *TP* (true positives) counts frames where the model named the team and the team had the ball, *FP* (false
positives) frames where the model named the team but the other team had the ball, and *FN* (false negatives) frames
where the team had the ball but the model named the other team.

The switch-count MAE over *M* windows is

$$
\text{MAE}_{\text{switch}} = \frac{1}{M}\sum_{i=1}^{M} \left| n_i - \hat n_i \right|,
$$

with *nᵢ* the true and *n̂ᵢ* the predicted number of possession changes in window *i*.

## 1.5 Baselines

| Baseline | Task 1 | Task 2 |
|---|---|---|
| **Persistence** ("nothing changes") | The team in possession at the cutoff keeps the ball for 40 s | Pitch control stays at its value at the cutoff |
| **Mean** | Predicts the average number of changes | Predicts the average pitch control |
| **Staff baseline** | The model distributed by the course staff in the starting kit | The same |

Persistence is a strong baseline in the first seconds: a large share of the time, possession and pitch control do not
change much. Every model in this repository is compared with persistence and with the staff baseline.

---

[← Documentation index](README.md) · [Next: Methods →](02-methods.md)
