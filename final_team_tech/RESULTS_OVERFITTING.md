# Overfitting check of the final models (11 Dec, Mila)

Week 10 methods (`Sport Analytics/Week 10 - Overfitting`: regularization, soccer PCA and SVD exercises) applied to
the final models. **No model was changed.**

- Code: `harness/overfit_check_final.py` (NumPy); graphs: `harness/make_overfit_figures.py`.
- Raw numbers: `outputs/overfitting/overfit_check.json`.
- Each match is left out once. Training = the 5 matches the model was fitted on. Validation = the left-out match, all
  6 pooled as in every results table.

| Model | What it is |
|---|---|
| Task 1, **10 Dec model** | Direct logistic regression, TT2 variables WITH load + 3 lags, C = 0.01 |
| Task 1, **Elena's model** | The same + pass in flight + penalty per 10-s band (0.03 / 0.003 / 0.003 / 0.001, the choice made in most rounds) |
| Task 2, **WITHOUT load** | Ridge, TT2 step S4, alpha = 100 |
| Task 2, **WITH load** | Ridge, TT2 step S5 (= + effort_home, effort_away), alpha = 100 |

## Verdict

**The final models do not overfit in a harmful way.**
- The training/validation gaps are small (5–9 %).
- The chosen penalties sit at or next to the best point of the penalty curves.
- No coefficient is "unbelievable": the largest is 0.43, against 50.9 in the week 10 basketball example.
- The clues are mostly different from each other.

Three weak spots, listed under "Problems" below.

## A1. Training vs validation

![A1](figures/overfit_A1_train_vs_validation.png)

| Model | Score | Training | Validation | Gap |
|---|---|---|---|---|
| Task 1, 10 Dec model | log-loss ↓ | 0.530 | 0.569 | +7 % |
| | macro F1 ↑ | 0.720 | 0.686 | −0.034 |
| | switch MAE ↓ | 2.37 | 2.46 | +0.09 |
| Task 1, Elena's model | log-loss ↓ | 0.530 | 0.555 | +5 % |
| | macro F1 ↑ | 0.714 | 0.697* | −0.017 |
| | switch MAE ↓ | 2.52 | 2.60 | +0.08 |
| Task 2, WITHOUT load | control MAE, pp ↓ | 7.88 | 8.40 | +7 % |
| Task 2, WITH load | control MAE, pp ↓ | 7.84 | 8.51 | +9 % |

\* Here the penalty per band is fixed at the most common choice. The fair figure, with the penalty chosen in each
round, is 0.691 (`RESULTS_TASK1.md`).

A validation score a little worse than training is normal. Part of it comes from **differences between matches**:
the validation error varies by ±0.75 pp (Task 2) and ±0.04 log-loss (Task 1) from match to match.

**Elena's model has the smaller gap** (5 % vs 7 %): its strong penalty in the late seconds works.

**WITH load has the larger gap and the worse validation**: load helps on the matches seen, not on new ones.

## A2. Penalty curves (from no penalty to very strong)

![A2](figures/overfit_A2_penalty_curve.png)

**Task 1 (10 Dec model): the classic U-shaped curve of week 10.**
- With less penalty (C ↑), training keeps improving (0.587 → 0.522).
- Validation is best at C = 0.003–0.01 (0.568–0.570).
- Validation gets worse again without a penalty (0.586).
- **Without a penalty the model would overfit. The chosen C = 0.01 is next to the best point.**

| C (10 Dec model) | 0.001 | **0.003** | **0.01 (chosen)** | 0.03 | 0.1 | no penalty |
|---|---|---|---|---|---|---|
| Validation log-loss ↓ | 0.575 | **0.568** | 0.570 | 0.575 | 0.581 | 0.586 |
| Validation macro F1 ↑ | 0.686 | **0.688** | 0.686 | 0.683 | 0.682 | 0.681 |
| Validation switch MAE ↓ | 2.75 | 2.61 | 2.46 | 2.40 | 2.39 | **2.37** |

The penalty is also a **trade-off between the two Task 1 scores**:
- a stronger penalty gives better F1 and a worse switch MAE;
- a weaker penalty gives the opposite;
- C = 0.01 is the balanced point.

Elena's model shows the same shape, with its best point at C = 0.003 (0.561).

**Task 2: flat, then worse.**
- From no penalty to alpha = 100 the validation error barely moves (8.42 → 8.40, best at 100).
- With a stronger penalty it rises (8.61 at 1,000, 10.03 at 100,000: too careful, *underfitting*).
- With ~20 clues and 1,839 windows, the Ridge has little room to overfit. **alpha = 100 is the best point.**

## A3. Coefficients

![A3](figures/overfit_A3_coefficients.png)

| | Task 1, 10 Dec | Task 1, Elena's | Task 2, WITHOUT load | Task 2, WITH load |
|---|---|---|---|---|
| Largest \|β\|, chosen penalty | 0.43 | 0.81 | 7.1 pp per sd | 7.0 pp per sd |
| Largest \|β\|, **no penalty** | 1.5 (`ball_x`) | 2.0 (`reach_margin_path`) | 8.7 pp per sd | 8.6 pp per sd |
| Clues with \|β\| ≥ 0.1 (Task 1) | 11 of 21 | 7 of 26 | – | – |
| Clues with the same sign in all 6 rounds | **18 of 21** | **23 of 26** | 16 of 20 | 16 of 22 |
| Clues that change sign | `time_since_switch`, `near_touchline`, `control_change_3s` | `time_since_switch`, `near_touchline`, `near_goalline` | 4 interactions: support area, ball speed, near touchline, near goal line | the same 4 + **`effort_home`, `effort_away`** |

- **No unbelievable coefficients.** Without a penalty the largest is 1.5–2.0 (Task 1). In the week 10 basketball
  example it was 50.9.
- **Two related pairs with opposite signs** in the unpenalized Task 1 fit (r ≈ 0.7):
  - `switches_40s` (+0.32) vs `switches_120s` (−0.17). This reads as "more switches recently than usual", which is
    football-meaningful, not noise.
  - `ball_x` (−0.29) vs `control_P` (+0.33).

  Both are mild: in the week 10 example the cancelling pair was ±33.
- **The clues that change sign have small coefficients** (close to 0): they add little, and their effect is not
  stable.
- **Load in Task 2 changes sign between rounds.** Its effect is not stable, which supports the WITHOUT load proposal
  (see also A1).

## A4. Spectrum of the clues

![A4](figures/overfit_A4_spectrum.png)

| | Clues | Rank (independent clues) | 1st direction | Directions for 90 % | Pairs with \|r\| ≥ 0.9 |
|---|---|---|---|---|---|
| Task 1, 10 Dec | 21 | 21 | 16 % | 14 | 0 |
| Task 1, Elena's | 26 | 26 | 16 % | 16 | 0 |
| Task 2, WITHOUT load | 20 | 20 | 17 % | 13 | 0 |
| Task 2, WITH load | 22 | 22 | 15 % | 14 | 0 |

- **No exact duplicates** (rank = number of clues) and no near-duplicates (no pair with |r| ≥ 0.9).
- The clues spread over many directions. Compare the week 10 basketball statistics: 54 clues, rank 53, 31 % in the
  first direction.
- **PCA before the model would not compress much** (14 of 21 directions are needed for 90 %). Dropping PCA regression
  from the plan was the right call.

## Problems and limitations

| # | Problem | Why it matters |
|---|---|---|
| 1 | **Without a penalty, Task 1 would overfit** (validation log-loss 0.570 → 0.586) | The penalty is necessary. It is chosen inside the training matches, so this is under control |
| 2 | **The penalty trades F1 against switch MAE** | No single C is best for both Task 1 scores |
| 3 | **A few clues change sign between rounds** (Task 1: 3 of 21; Task 2: 4–6) | Small and unstable; candidates to drop, but removing them was not tested |
| 4 | **Load is unstable in Task 2** (both effort clues change sign; larger gap WITH load) | Supports Task 2 WITHOUT load |
| 5 | Only 6 matches, 5 with the same home team | The by-match spread (±0.75 pp, ±0.04 log-loss) is as large as the training/validation gap |
| 6 | Task 2 here uses the 1-second steps (no smooth line) | Validation 8.40 / 8.51 vs 8.39 / 8.53 with the smooth line; the comparison is unaffected |
