# Documentation

This documentation explains the project from the beginning. No knowledge of football or of machine learning is
assumed: every term is explained when it first appears and again in the [glossary](glossary.md). Formulas are always
followed by a plain-language explanation of each symbol.

## Reading guide

| Chapter | Content | For readers who want to know… |
|---|---|---|
| [1. Data and tasks](01-data-and-tasks.md) | Tracking data, the six matches, forecasting windows, the three tasks, metrics, baselines | what was predicted and how it was scored |
| [2. Methods](02-methods.md) | Features, logistic and ridge regression, regularisation, sample weights, PCA, validation, the two report cards | how the models learn and how they were tested |
| [3. Task 1: possession](03-task1-possession.md) | The three-stage possession model, its features, results and the road to the final score | how possession is forecast |
| [4. Task 2: pitch control](04-task2-pitch-control.md) | Ridge regressions, the player-movement model, post-processing, results | how space is forecast |
| [5. Physical load](05-physical-load.md) | Measuring exertion with Savitzky–Golay filtering, and what it added | the answer to the course's question on exertion |
| [6. Task 3: shots and fouls](06-task3-shots-and-fouls.md) | Base rates, the decision rule, what was tried | why the answer is always "no" |
| [7. Development history](07-development-history.md) | From the Team Tech 2 milestone to the final submission, with every adopted change | how the models evolved |
| [8. Limitations and future work](08-limitations-and-future-work.md) | What the results can and cannot show, and next steps | how far the results can be trusted |
| [Glossary](glossary.md) | Definitions of all technical terms | |
| [References](references.md) | Data source and literature | |
| [Reproducibility](reproducibility.md) | Every command needed to reproduce the results and the figures | |

**Short path.** The [repository README](../README.md) gives the whole story on one page. Chapters 1 and 2, then §3.2
and §4.1, explain the models; §3.8–3.9 and §4.5 give the results.

## Conventions

- *Six matches* refers to the leave-one-match-out evaluation on the six available matches; *hidden match* to the
  competition's seventh match ([§2.5](02-methods.md#25-two-report-cards-and-the-winners-curse)).
- Task 1 scores on the six matches are given as the *mean per-match* macro F1 unless stated as *pooled*
  ([§2.4](02-methods.md#24-leave-one-match-out-validation)).
- Task 2 errors are mean absolute errors of the home team's pitch-control share, in percentage points.
- *Version 4* is the intermediate model of 14 December 2026; the *final model* is the submission of 19 December 2026.
- All figures are in [`figures/`](figures) and are produced by `evaluation/make_figures.py`.
