# Glossary

[← Documentation index](README.md)

| Term | Meaning |
|---|---|
| **Baseline** | A deliberately simple forecast used as a benchmark; a model is only useful if it beats it |
| **Codabench** | The competition platform: teams upload code, the platform runs it on matches the teams cannot see and reports the scores |
| **Cutoff** | The moment a forecast starts; only data recorded before it may be used |
| **Day 1–3** | The daily leaderboards of the final evaluation phase (16–19 December 2026). "The Day 3 model" in the code is the model submitted on 18 December |
| **Dynamic programming** | An algorithm that finds the best of a very large number of possible label sequences without enumerating them |
| **Event log** | The time-stamped list of passes, shots, fouls, tackles and stoppages of a match |
| **Feature** | A number computed at the cutoff and used as model input (for example, the speed of the ball) |
| **Frame** | One recorded instant of tracking data; there are 25 per second |
| **Hidden match** | The seventh match, held by the organisers and used for the final ranking |
| **Intercept** | The constant term of a regression: its prediction when every standardised feature is zero |
| **L2 regularisation (penalty)** | A cost on the squared size of the weights that keeps them small and reduces overfitting; controlled by *C* (logistic regression, small *C* = strong penalty) or *α* (ridge regression, large *α* = strong penalty) |
| **Leave-one-match-out** | Cross-validation in which each match is predicted once by a model trained on the other five |
| **Load (physical load, exertion, effort)** | The total absolute acceleration of a team's players over the last 40 seconds, averaged over the team ([chapter 5](05-physical-load.md)) |
| **Logistic regression** | A linear model for yes/no outcomes that maps a weighted sum of features to a probability with the sigmoid function |
| **Macro F1** | The F1 score computed for each team and averaged over the two teams ([§1.4](01-data-and-tasks.md#14-evaluation-metrics)) |
| **Mean absolute error (MAE)** | The average size of the forecast errors, regardless of their sign |
| **Mean reversion** | Pulling a forecast towards a long-run average, here the home team's mean pitch control in the current half |
| **Movement model** | The Task 2 model that predicts each player's position 1–30 seconds ahead ([§4.3](04-task2-pitch-control.md#43-the-player-movement-model)) |
| **Overfitting** | Learning the training data too closely, including its coincidences, so that performance on new data is worse |
| **Percentage point (pp)** | The difference between two percentages: from 55 % to 52 % is 3 percentage points |
| **Persistence** | The baseline that assumes nothing changes after the cutoff |
| **Pitch control** | The share of the pitch closer to a player of one team than to any opponent (Voronoi definition) |
| **Poisson rule** | Estimating the count multiplier *k* as total changes divided by total tempo, the maximum-likelihood estimate of a Poisson model |
| **Pooled / mean per-match** | Two ways to aggregate a score over six matches: all windows together, or each match separately and then averaged |
| **Possession** | Which team has the ball |
| **Principal component analysis (PCA)** | A method that summarises correlated features by a few uncorrelated combinations that retain most of their variance |
| **Ridge regression** | A linear regression with an L2 penalty on the weights |
| **Sample weight (importance weight)** | How much a training window counts in the training cost; the final models give more weight to high-tempo windows |
| **Savitzky–Golay filter** | A smoothing method that fits a low-order polynomial to a short window of points and uses its value or slope at the centre; used to compute velocities and accelerations from noisy positions |
| **Shrinkage** | Reducing a predicted change by a factor smaller than one |
| **Sigmoid** | The S-shaped function σ(z) = 1 / (1 + e⁻ᶻ) that maps any number to a probability |
| **Standardisation** | Subtracting a feature's training mean and dividing by its standard deviation |
| **Switch-count MAE** | The mean absolute difference between the true and predicted numbers of possession changes per window |
| **Tempo** | Possession changes per minute of play, averaged over the last 5 and 10 minutes |
| **Tracking data** | Positions of all players and the ball, 25 times per second |
| **Version 4** | The intermediate model of 14 December, the best on the six matches |
| **Voronoi map** | A partition of the pitch in which every point belongs to the nearest player |
| **Window** | One forecasting task: a cutoff together with the 40 seconds that follow it |
| **Winner's curse** | The upward bias of a score that was selected because it was the best of many attempts |
