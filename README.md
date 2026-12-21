# Forecasting the next 40 seconds of professional football

**Possession, pitch control and physical load from player-tracking data**

Team **xGOATs** · MIT Learn, *Sport Analytics* · Final team project, December 2026
Project: *Football: Player Exertion and Pitch Control*

---

## Abstract

Modern stadiums record the position of every player and of the ball 25 times per second. From these tracking data
we built forecasting models that, at any moment of open play (the *cutoff*), predict three things about the
immediate future of a match:

1. **Possession:** which team will have the ball in each of the next 40 seconds;
2. **Pitch control:** what share of the pitch each team will "control", second by second, over the same 40 seconds;
3. **Shots and fouls** (optional): whether a shot or a foul will occur in the next 30 seconds.

The models were developed on six professional German matches and submitted to the course competition on the
Codabench platform, which runs them on a seventh match that no team had seen. All models had to run with NumPy only,
so every method is a transparent linear model: logistic and ridge regressions, principal component analysis, and a
small learned model of player movement. A central question of the course was how much a team's recent **physical
exertion** improves such forecasts; it is analysed explicitly in [docs/05-physical-load.md](docs/05-physical-load.md).

**Main results.** On the hidden test match, the final possession model reached a macro F1 score of **0.631**,
compared with **0.506** for the "nothing changes" baseline, and ranked first on the competition leaderboard when
the final evaluation phase closed. Its error in the number of possession changes was **1.71** changes per 40 seconds (baseline:
3.45). The final pitch-control model missed the true share of the pitch by **8.1 percentage points** on average over
the 40 seconds. On our own six matches, tested so that no match is ever predicted by a model trained on it, the gains
are smaller: forecasting the far future (30–40 s ahead) remains close to the limit of what these data allow.

<p align="center">
  <img src="docs/figures/task1_strip.png" width="92%" alt="Possession in each of the 40 seconds after one cutoff"><br>
  <img src="docs/figures/task2_curve.png" width="92%" alt="Home pitch control over the 40 seconds after one cutoff"><br>
  <sub><b>What is forecast.</b> Top: the team in possession in each of the 40 seconds after one real cutoff
  (Task 1). Bottom: the share of the pitch controlled by the home team over the same kind of window (Task 2).</sub>
</p>

## Results at a glance

Two complementary evaluations are reported throughout (see [docs/02-methods.md](docs/02-methods.md)):
*leave-one-match-out* on our six matches (each match is predicted by a model trained on the other five) and the
*hidden test match* of the competition.

| Model | Task 1 macro F1 ↑<br>six matches | Task 1 macro F1 ↑<br>hidden match | Switch-count MAE ↓<br>six matches | Switch-count MAE ↓<br>hidden match | Task 2 MAE ↓ (pp)<br>six matches | Task 2 MAE ↓ (pp)<br>hidden match |
|---|---|---|---|---|---|---|
| Persistence ("nothing changes") | 0.642 | 0.506 | 2.84 | 3.45 | 9.92 | – |
| Intermediate model (version 4, 14 Dec) | **0.669** | 0.531 | 1.86 | 1.82 | **8.16** | 9.56 |
| **Final model (19 Dec)** | 0.647 | **0.631** | 1.93 | **1.71** | 8.32 | **8.11** |

<sub>Macro F1: mean of the per-match scores (1 = perfect). Switch-count MAE: mean absolute error in the number of
possession changes per 40-second window. Task 2 MAE: mean absolute error of the home team's pitch-control share, in
percentage points, averaged over the four 10-second bands. "–": not measured.</sub>

<p align="center">
  <img src="docs/figures/report_cards.png" width="92%" alt="Task 1 scores on the six matches and on the hidden match"><br>
  <sub><b>Two report cards.</b> Hollow markers: leave-one-match-out on our six matches. Filled markers: the hidden
  test match. The final settings were selected on the hidden-match leaderboard, as the organisers invited, so its
  scores are somewhat optimistic (<a href="docs/02-methods.md#25-two-report-cards-and-the-winners-curse">winner's
  curse</a>).</sub>
</p>

## How the models work

```mermaid
flowchart LR
    A["Tracking data<br/>25 Hz positions<br/>and event log"] --> B["Features at the cutoff<br/>(past only)"]
    B --> C1["Task 1 · Stage 1<br/>40 logistic regressions:<br/>where possession<br/>is likely to change"]
    B --> C2["Task 1 · Stage 2<br/>match tempo:<br/>how many changes"]
    C1 --> C3["Task 1 · Stage 3<br/>decoding:<br/>one possession label<br/>per second"]
    C2 --> C3
    B --> D1["Task 2<br/>3 sets of ridge regressions<br/>+ learned player-movement model"]
    D1 --> D2["Blending, shrinkage,<br/>mean reversion"]
    B --> E["Task 3<br/>official baseline:<br/>always 'no'"]
```

- **Task 1** separates *how many* possession changes to expect (predicted from the recent tempo of the match) from
  *when* they are likely (40 logistic regressions on game-state features), and combines the two with an exact
  decoding step. Training gives more weight to high-tempo phases of play. → [docs/03-task1-possession.md](docs/03-task1-possession.md)
- **Task 2** predicts the change in pitch control with three sets of ridge regressions and a learned model of where
  each player will move, then blends, shrinks and mean-reverts the forecast. → [docs/04-task2-pitch-control.md](docs/04-task2-pitch-control.md)
- **Task 3** keeps the official baseline: no model beat answering "no" consistently. → [docs/06-task3-shots-and-fouls.md](docs/06-task3-shots-and-fouls.md)

## Repository structure

| Folder / file | Content |
|---|---|
| [`docs/`](docs/README.md) | **The project documentation**: data, methods, the three tasks, physical load, development history, limitations, glossary, references, reproducibility |
| [`submission/`](submission/README.md) | The final Codabench package (NumPy only): `forecast_model.py` (Task 1), `control_model.py` (Task 2), `event_model.py` (Task 3), feature code and trained weights |
| [`pipeline/`](pipeline/README.md) | Builds the evaluation windows and features, trains the final models and checks the package |
| [`converter/`](converter/README.md) | Converts the raw DFL matches into the Codabench format and validates them against the official public match |
| [`evaluation/`](evaluation/README.md) | Leave-one-match-out evaluation of the final models, their result files, and the script that draws every figure |
| [`experiments/`](experiments/README.md) | The studies behind every modelling decision (about 50 scripts), indexed by question and outcome |
| [`archive/team-tech-2/`](archive/team-tech-2/README.md) | The earlier course milestone (Team Tech 2) that the final models started from |
| `run_public_match.py` | Runs the final package on the official public match with the course's starting kit (about two minutes) |
| `paths.py` | Locations of the data and of the starting kit, which are not part of the repository |

## Quick start

```bash
# Python 3.11, as on the Codabench server
python -m pip install -r requirements.txt
python paths.py                                   # shows where the data and the starting kit are expected
python run_public_match.py --kit PATH/TO/starting_kit_v2 --data PATH/TO/public_data
```

The full pipeline (data conversion, feature building, training and acceptance checks) is described in
[docs/reproducibility.md](docs/reproducibility.md).

## Data and acknowledgements

- **Data.** Six matches of the German Bundesliga and 2. Bundesliga from the open dataset of Bassek, Rein,
  Weber and Memmert (2025), *An integrated dataset of spatiotemporal and event data in elite soccer*, Scientific Data
  12, 195, [doi:10.1038/s41597-025-04505-y](https://doi.org/10.1038/s41597-025-04505-y), released by the Deutsche
  Fußball Liga (DFL) under the CC BY 4.0 licence and distributed to students by the course. The data are not
  included in this repository (each match file is 350–420 MB).
- **Course.** MIT Learn, *Sport Analytics*. The task definitions, evaluation metrics, starting kit and baseline
  models are the course's; the starting kit is not redistributed here.
- **Literature** that informed the features is listed in [docs/references.md](docs/references.md).

## Team

xGOATs is a team of five students of the MIT Learn *Sport Analytics* course. All code, analyses and documentation
in this repository are joint work of the team.

## Licence

Code and documentation: MIT licence (see [LICENSE](LICENSE)). The data remain subject to their own licence.
