# 2. Methods

[← Data and tasks](01-data-and-tasks.md) · [Documentation index](README.md) · [Next: Task 1, possession →](03-task1-possession.md)

This chapter introduces the modelling tools shared by all tasks and the evaluation protocol. The task-specific models
are described in chapters 3 to 6.

## 2.1 Constraints

- **NumPy only.** The competition server runs Python 3.11 with NumPy 2.2.6 and PyYAML; no other library is
  available at prediction time. Every model was therefore written from scratch in NumPy, for training as well as for
  prediction (`pipeline/numpy_models.py`). On the same data, the NumPy implementations agree with scikit-learn to
  within 10⁻⁷.
- **Past only.** A forecast may use only the data recorded before the cutoff (see
  [§1.2](01-data-and-tasks.md#12-forecasting-windows)).
- **Small data.** Six matches give 1,839 forecasting windows, but neighbouring windows are only one second apart and
  share most of their future, so the effective sample size is much smaller. This favours simple, strongly regularised
  models over flexible ones.

## 2.2 From raw data to features

A *feature* (or *clue*) is one number computed at the cutoff, for example the distance of the ball from the goal,
the number of opponents near the ball carrier, or how often possession changed in the last five minutes. Each task
uses between 13 and 51 features, listed in chapters 3 and 4.

**Standardisation.** Features are measured in different units (metres, seconds, counts). Before they enter a model,
each feature *x* is put on a common scale using the training data:

$$
\tilde x = \frac{x - m}{s},
$$

where *m* is the mean and *s* the standard deviation of the feature over the training windows. A missing value is
replaced by the training median. After this step, 0 means "an ordinary value" and ±1 means "one typical deviation
above or below".

**Signed features.** Many features favour whichever team has the ball. For pitch control, which is always expressed
from the home team's point of view, such features are multiplied by +1 when the home team is in possession and by −1
otherwise, so that a single weight describes both situations.

## 2.3 Linear models

Both model families compute a weighted sum of the standardised features,

$$
z = b + w_1 \tilde x_1 + w_2 \tilde x_2 + \dots + w_K \tilde x_K ,
$$

where *b* is the intercept (the prediction for an ordinary window) and the weights *wⱼ* are learned from data.

**Logistic regression** answers yes-or-no questions (for example, *will the team in possession at the cutoff still
have the ball in second 12?*). The sum is mapped to a probability by the logistic (sigmoid) function:

$$
q = \sigma(z) = \frac{1}{1 + e^{-z}} .
$$

<p align="center">
  <img src="figures/sigmoid.png" width="60%" alt="The sigmoid function"><br>
  <sub><b>Figure 2.1.</b> The sigmoid maps any real number to a probability: z = 0 gives 0.5, z = +2 gives 0.88,
  z = −2 gives 0.12.</sub>
</p>

**Ridge regression** answers questions whose answer is a number (for example, *how much will the home team's pitch
control change in the next ten seconds?*). Its prediction is *z* itself.

### Training with regularisation and sample weights

Training chooses the weights that minimise a cost made of two parts: the error on the training windows and a
**penalty** on large weights (L2 regularisation). The penalty keeps weights small, so that a feature that happened to
coincide with a few outcomes by chance cannot receive a large weight. With only six matches this is essential.

For logistic regression (weighted log-loss with an L2 penalty):

$$
\text{cost} = C \sum_i s_i \Big[ -y_i \log q_i - (1-y_i) \log (1-q_i) \Big] + \tfrac12 \sum_j w_j^2 ,
$$

and for ridge regression:

$$
\text{cost} = \sum_i s_i \,(y_i - \hat y_i)^2 + \alpha \sum_j w_j^2 .
$$

| Symbol | Meaning |
|---|---|
| *i* | a training window |
| *yᵢ*, *qᵢ*, *ŷᵢ* | observed outcome, predicted probability, predicted value |
| *sᵢ* | **sample (importance) weight** of window *i*: how much it counts in training; weights are rescaled to mean 1 |
| *C* | inverse strength of the logistic penalty: small *C* means strong regularisation (final Task 1 model: *C* = 0.001) |
| *α* | strength of the ridge penalty (final Task 2 model: *α* = 100) |

Logistic regressions are fitted with Newton's method; ridge regressions have a closed-form solution. Penalty
strengths were chosen by cross-validation inside the training matches (each training match left out in turn) and,
in the final evaluation days, by comparing submissions on the hidden match (§2.5).

**Sample weights** were the most effective change of the final week. Windows from high-tempo phases of play, where
possession changes often, were given more weight in training (chapter 3, §3.4, and chapter 4, §4.2).

### Principal component analysis

Several Task 1 features carry overlapping information (a ball in the air is usually also a fast ball). **Principal
component analysis (PCA)** replaces such a group of correlated features by a few uncorrelated summaries
(*principal components*), ordered by how much of the variation they capture. The final Task 1 model summarises 24
game-state features by 6 components (§3.3).

## 2.4 Leave-one-match-out validation

A model must never be evaluated on a match it was trained on. The main evaluation protocol is therefore
**leave-one-match-out** cross-validation: the model is trained on five matches and evaluated on the sixth, and this
is repeated six times so that every match is predicted once by a model that never saw it.

| | Match 1 | Match 2 | Match 3 | Match 4 | Match 5 | Match 6 |
|---|---|---|---|---|---|---|
| Fold 1 | **test** | train | train | train | train | train |
| Fold 2 | train | **test** | train | train | train | train |
| … | … | … | … | … | … | … |
| Fold 6 | train | train | train | train | train | **test** |

Every model choice made by cross-validation (penalty strength, number of components) is made *inside* the five
training matches of each fold, so the left-out match is never used for any decision about its own forecast.

**Two ways of aggregating.** Task 1 scores can be computed on all 1,839 windows together (*pooled*) or for each match
separately and then averaged (*mean per-match*). The second gives lower numbers (final model: 0.690 pooled, 0.647 mean
per-match; persistence: 0.685 and 0.642). Because the competition scores a single match, comparisons with the hidden
match use the mean per-match score. Only comparisons made in the same way are meaningful.

## 2.5 Two report cards and the winner's curse

Every model in this project has two scores, which answer different questions:

1. **Leave-one-match-out on the six matches** (§2.4): no choice can be tuned on the answers, but the six matches are
   few, five share the same home team, and they are calmer than the hidden match.
2. **The hidden test match.** During the final evaluation phase (16–19 December 2026) each team could upload a
   limited number of submissions per day, and the leaderboard showed the score of each submission on the hidden
   match. The organisers invited teams to use this feedback, and the final settings of both models were selected by
   comparing submissions.

<p align="center">
  <img src="figures/report_cards.png" width="85%" alt="Task 1 scores on the two report cards"><br>
  <sub><b>Figure 2.2.</b> Task 1 macro F1 of three models on the two report cards. Hollow markers: mean per-match
  score, leave-one-match-out. Filled markers: hidden test match (competition leaderboard).</sub>
</p>

The two report cards disagree in an informative way. The intermediate *version 4* model (14 December) was the best
model on the six matches (0.669) but scored 0.531 on the hidden match; the final model scores 0.647 and 0.631. The
hidden match was a busy, open match (3.45 possession changes per 40 seconds against 2.84 on average in the six
matches), and the final settings favour busy play.

> **Winner's curse.** The final hidden-match score is the best of many submissions evaluated on the same match, and
> was selected *because* it was the best. Part of its advantage is therefore chance, and a somewhat lower score should
> be expected on a new match. The leave-one-match-out scores do not have this bias, but they cannot assess the last
> tuning steps, whose effects (0.001–0.002) are below what six matches can resolve. In the final week the six matches
> were used as a **veto**: an idea that clearly hurt there was not submitted.

## 2.6 Overfitting checks

Overfitting means learning the training matches by heart, coincidences included. It was checked by comparing each
model's score on its training matches with its score on the left-out match:

- final Task 1 model: mean per-match F1 0.659 on the training matches against 0.647 on left-out matches;
- earlier models (11 December): gaps of 5–9 % in log-loss and in control error, a U-shaped validation curve for the
  Task 1 penalty, and stable coefficients for 18 of 21 features across folds (`experiments/overfitting_check.py`).

No harmful overfitting was found. The main residual risk is the selection of the final settings on the hidden match
(§2.5).

---

[← Data and tasks](01-data-and-tasks.md) · [Documentation index](README.md) · [Next: Task 1, possession →](03-task1-possession.md)
