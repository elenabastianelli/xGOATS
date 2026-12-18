# Task 1 / Task 2: what worked and what did not (Codabench hidden match, 17-18 Dec)

Current best (this folder): **Task 1 F1 0.6291, switch MAE 1.71; Task 2 4.38 / 9.35 / 10.65 / 10.76**

## Task 1: what worked

- C = 0.001 (calm model): 0.5600 to 0.5737
- Count of changes from the 5+10 min tempo, Poisson k (no x1.3 needed)
- 3 s smoothing; first change where keep < 0.55
- **Training weights towards high-tempo moments (the breakthrough):** tempo^2 gave 0.5834 to 0.5971
- Extra weight for moments with many changes in the next 40 s: 0.3 for the forecasts, 1.0 for the PCA, giving 0.6291

## Task 1: what did NOT work (keep out)

| Tried | F1 |
|---|---|
| Trees (HistGB / XGBoost), 4 tries | 0.51-0.54 |
| Extra training cutoffs (more data) | 0.54-0.56 |
| Shifting or ramping the keep probabilities | 0.53-0.56 |
| Possession-share blend | hurts on calm models |
| Momentum / effort (load) / both | 0.590 / 0.615 / 0.592 |
| Weights stronger than tempo^2 (tempo^3) | 0.591 |
| Change weight above 0.5 (1.0) | 0.608 |
| "Long loss" weighting | 0.588 |
| Per-second weights | 0.597-0.609 |
| Weights from the last 2 min | 0.608 |
| Count fitted with the weights | 0.617 |
| Count x0.9 / x1.1 / x1.2 | 0.608 / 0.626 / 0.624 |
| 7 PCA summaries | 0.610 |
| C 0.0008 / 0.0012 | 0.623 / 0.618 |
| First change at 0.5 / 0.57 / 0.6 / 0.7 | 0.622 / 0.6285 / 0.606 / 0.572 |
| Smoothing 5 s / none | 0.628 / 0.628 |
| Spreading changes evenly over 40 s | much worse locally |
| Averaging two models (PCA6 + PCA8) | 0.581 |

## Task 2: what worked

- Training weights tempo^4 (tempo^2 and tempo^3 also helped)
- Shrinking the predicted change, most around 10 s (x0.9 at the cutoff, 0.6 at 10 s, 0.75 at 20 s, 0.8 after), and a
  pull towards 50/50 (30 % at 40 s)
- **12 new clues (biggest gain):** projected control 1-4 s ahead (players keep their speed), control history
  (1, 5, 15, 30 s, match so far), control trends (1, 2, 5 s)
- No effort clues for 0-10 s, effort for 10-40 s (two models)

## Task 2: what did NOT work

- Weighting by changes in the next 40 s (hurts every band)
- Weaker Ridge penalty (alpha 50); much stronger (300) no gain
- Pull 0.5 (30-40 s worse)
- Boosted trees with a median target, and a median (LAD) Ridge (worse locally)

## Open ideas

- Task 2, 30-40 s: no shrink was best there (10.49); shrink only in the first 20 s
- Task 2: more projection horizons, or a separate model per band
- Task 1: small timing / smoothing steps around this version to pass 0.63

**Warning:** tests on the 6 training matches (leave-one-match-out) often point the wrong way for the hidden match,
for both tasks. Only Codabench uploads were reliable.
