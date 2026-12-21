# `archive/team-tech-2/`: the Team Tech 2 analysis (November 2026)

*Team Tech 2* was the course milestone that preceded the competition. It analysed Tasks 1 and 2 on the six matches
with the team's own window definition and became the starting point of the final models
([§7.1](../../docs/07-development-history.md#71-team-tech-2-november-2026-the-starting-point)). The code is kept as a
record and is not needed to run or retrain the final models.

| Path | Content |
|---|---|
| `team_tech2.py` | The original analysis: one window every 5 s with the ball in play at the cutoff; persistence and mean baselines; ordinary least squares, ridge, lasso, elastic net, a discrete-time hazard model and gradient boosting; feature groups added in steps (S0 game state → S1 zone and control → S2 proximity and pressing → S3 support area → S4 ball movement → S5 physical load); nested leave-one-match-out validation |
| `results/` | Its result tables (CSV): scores by model and feature step, per-match results, coefficients, lasso selection, feature correlations |
| `codabench_port/team_tech2_codabench.py` | The same analysis on the competition windows and data format, with load as the first feature group |
| `codabench_port/submission/` | The first competition package built from it (8 December) |
| `codabench_port/results/` | Its result tables and figures |
| `codabench_port/check_port.py` | Checks that the port reproduces the original features |

Requirements: Python 3.11 with pandas, SciPy, scikit-learn and pyarrow (see `requirements.txt`); the raw matches are
read from `TT2_DATA_DIR` or from `Bundesliga-6games-full-project-data` next to the repository.

```bash
python archive/team-tech-2/team_tech2.py                          # all six matches
python archive/team-tech-2/codabench_port/team_tech2_codabench.py
```

Results differ from those of the final project because Team Tech 2 used different windows (stoppages included, one
cutoff every 5 s); the competition windows contain only continuous play and are easier for every model, baselines
included.
