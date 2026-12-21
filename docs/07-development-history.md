# 7. Development history

[← Task 3, shots and fouls](06-task3-shots-and-fouls.md) · [Documentation index](README.md) · [Next: Limitations and future work →](08-limitations-and-future-work.md)

The models were developed over about four weeks, in four phases. Every change was evaluated with the
leave-one-match-out protocol of [§2.4](02-methods.md#24-leave-one-match-out-validation) before being adopted; from
16 December, submissions to the hidden match were used as a second criterion ([§2.5](02-methods.md#25-two-report-cards-and-the-winners-curse)).

## 7.1 Team Tech 2 (November 2026): the starting point

The course milestone *Team Tech 2* asked for a first analysis of Tasks 1 and 2. It used its own window definition
(one cutoff every 5 s, stoppages included) and compared linear models (ordinary least squares, ridge, lasso, elastic
net), a discrete-time hazard model and gradient boosting, adding feature groups one at a time: game state, zone and
control, proximity and pressing, support area, ball movement, and finally physical load. The analysis is archived in
[`archive/team-tech-2/`](../archive/team-tech-2/README.md). Its ridge models and its feature code became the starting
point of the final project.

## 7.2 Infrastructure (9–10 December)

| Date | Step | Outcome |
|---|---|---|
| 9 Dec | NumPy implementations of median imputation, standardisation, ridge and L2-logistic regression | Identical to scikit-learn (differences ≤ 10⁻⁷) |
| 9 Dec | Converter from the raw DFL files to the competition format | 12 halves, 1,839 windows |
| 9 Dec | Validation against the official public match | Every array, window and target identical |
| 9 Dec | Evaluation harness with the official scoring code; baselines; look-ahead test | 0 of 442,000 labels differ between our pipeline and the official ingestion |
| 10 Dec | First complete package: Team Tech 2 models refitted on the competition windows (Task 1 logistic, Task 2 ridge), physical load as the first feature group | Task 1: macro F1 0.686, switch MAE 2.46; Task 2: 8.53 (mean 0–40 s) |

## 7.3 Model development (10–14 December)

| Date | Change | Effect (leave-one-match-out) | Adopted |
|---|---|---|---|
| 10 Dec | Task 2: forecast interpolated at frame level | 0–10 s error 3.96 → 3.94 | yes |
| 10 Dec | Physical load: five alternative definitions; load-first feature ladder | No definition better than the existing one | load kept for interpretability |
| 11 Dec | Task 1 "version 2": ball-in-flight features, a penalty per 10-s band | Pooled F1 0.686 → 0.691 at threshold 0.5; switch MAE worse | debated, superseded |
| 11 Dec | Overfitting checks | Train–validation gaps of 5–9 %; no harmful overfitting | – |
| 11–12 Dec | Task 3: 54 configurations, football features, hand-written rules | None beats "always no" consistently | baseline kept |
| 12 Dec | **Task 1 two-step model**: *where* (40 logistic regressions on principal components and ball-carrier role) and *how many* (tempo of the last 10 min), exact decoding | Pooled F1 0.686 → 0.695; switch MAE 2.46 → **1.86** | **yes** |
| 13 Dec | Task 2 starts from the exact control at the cutoff | 0–10 s error 3.94 → 3.87 | yes |
| 13 Dec | Task 1: 37 football features (one at a time, with random control features) | Only the long-pass share shows a robust gain (mean per-match F1 0.647 → 0.654 when selected inside the training matches) | added with the short-pass share and the players behind/ahead of the ball |
| 14 Dec | Task 1 hybrid decoding: first change where the probability first drops below 0.5 | Mean per-match F1 0.662 → 0.666 | yes |
| 14 Dec | Physical load from Savitzky–Golay filtered positions ([chapter 5](05-physical-load.md)) | Task 2: 8.52 → 8.37 | yes |
| 14 Dec | **Version 4**: Task 1 match momentum (where the ball has been in the last 10 min); Task 2 tempo of the last 5 min | Task 1 mean per-match F1 0.661 → **0.669**; Task 2 8.37 → **8.16** | **yes** |

## 7.4 Final evaluation phase (16–19 December)

During the final phase, each submission was scored on the hidden match. The successive submissions that were kept
are shown in [Figure 3.16](03-task1-possession.md#39-the-hidden-test-match).

| Date | Change | Hidden match |
|---|---|---|
| 16 Dec | Diagnostic submissions: persistence and version 4 | Task 1: 0.506 and 0.531 |
| 16–17 Dec | New base without physical load and momentum; *C* = 0.001; decoding adjustments | Task 1: 0.583 |
| 17–18 Dec | Tempo-based sample weights; Poisson rule for the count | Task 1: 0.622; switch MAE 1.73 |
| 18 Dec | Re-balanced weights. Task 2: 12 new features, two ridge sets, tempo⁴ weights, shrinkage | Task 1: 0.629; Task 2: 9.56 → 8.79 |
| 18 Dec | A decoder that always places exactly *N* changes | lower; not kept |
| 19 Dec | Ideas on top of the 18 December model ([§3.10](03-task1-possession.md#310-ideas-that-were-not-retained)) | all lower; not kept |
| 19 Dec | **Final model.** Task 1: time-varying decoding threshold. Task 2: movement model, third ridge set, new post-processing | **Task 1: 0.631, switch MAE 1.71; Task 2: 8.11** |

## 7.5 Lessons

1. **Separate the count from the timing.** The two-step formulation of Task 1 reduced the switch-count error by a
   quarter in one step; no feature ever achieved a comparable gain.
2. **Which windows a model learns from matters as much as which features it sees.** Weighting training windows by
   tempo was the largest improvement of the final week.
3. **Forecast space by forecasting players.** For Task 2, the most useful new ingredient was a model of player
   movement rather than another summary statistic.
4. **Validate twice.** Six matches were good at rejecting bad ideas and poor at ranking good ones; the hidden match
   ranked them but rewarded settings specific to a busy match.

---

[← Task 3, shots and fouls](06-task3-shots-and-fouls.md) · [Documentation index](README.md) · [Next: Limitations and future work →](08-limitations-and-future-work.md)
