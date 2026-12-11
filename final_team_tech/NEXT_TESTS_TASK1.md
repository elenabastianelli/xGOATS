# Task 1: ideas to consider (11 Dec, Mila)

Hi Elena, these are **ideas to read and think about, not decided yet**. Nothing has been run. They follow from the review of v2
(`RESULTS_TASK1.md`, last two sections). Ideas 1 and 2 are for Task 1 only. If we test them, they are **cheap, need no new variables, and would be judged the
same way as before**:
- 6 matches, each left out once;
- every setting chosen inside the 5 training matches;
- macro F1 (total and per 10-s band) **and** switch MAE, match by match;
- a change is kept only if it is better in at least 4 of 6 matches without hurting the other score.

Models tested: the **10 Dec model** and **your model with threshold 0.50** (10 Dec + pass in flight + penalty per
10-s band), which was the fair winner on F1 in the review (0.691 / 2.59 vs 0.686 / 2.46).

## Idea 1: fractional target (fractional logistic regression)

*Source: the reviewer's "Idea B". It is close to the staff baseline, which predicts the Home fraction of each second.*

**Today:** each of the 40 logistic regressions learns a yes/no target: did the team on the ball keep the majority of
the second? (13 of 25 frames → 1, the same as 25 of 25; 12 of 25 → 0).

**Change:** learn from the **share of the second kept** instead (13/25 → 0.52, 20/25 → 0.80, 25/25 → 1.00). Same
variables, same model and output (a probability), threshold unchanged.

**Why:** the majority label throws away information exactly in the seconds where possession changes, which are the
ones that matter for the switch count. The log-loss and the Newton steps in `npmodels.fit_logistic` work with
targets in [0, 1]. I'll check that first on a small example.

**Code:** `direct_fit` uses `KEEP_MAJ` → use the kept share `K` (already computed in `phase2_task1.py`).

## Idea 2: threshold by horizon

*Source: Mila's idea (a smaller version of the reviewer's E3).*

**Today:** one threshold (0.50) for all 40 seconds. Our models predict too few possession changes, so the switch MAE
is high.

**Observation from the review:** with a higher threshold (~0.58, chosen fairly by the team rule) the 10 Dec model
loses **no F1 at 0–10 s** (0.852 → 0.852) and little at 10–20 s (−0.006), but a lot at 20–30 s (−0.022) and 30–40 s
(−0.042), while the switch MAE improves (2.46 → 2.32).

**Change:** two thresholds, a higher one where the model is reliable and 0.50 where it is not:

| | Options |
|---|---|
| 0–20 s | 0.50, 0.55, 0.60, 0.65 |
| 20–40 s | 0.50, 0.45 |

**Overfitting control:** only 2 bands and 8 combinations, chosen inside the 5 training matches.

**Objective:** the lowest switch MAE with macro F1 ≥ (F1 at 0.50) − 0.002, i.e. reduce the switch error while
preserving F1.

**Watch:** the full 40-s sequence is scored, so a flip created at the boundary (second 20) counts against the
switch MAE.

If both are tested: Idea 1 first, then Idea 2 on its result.

## Done: overfitting check (Week 10 methods)

**Done on 11 Dec, see `RESULTS_OVERFITTING.md`: no harmful overfitting.** No model change. Checks that the final models (Task 1: 10 Dec and yours at 0.50; Task 2: with and without load) can
be trusted, following the Week 10 exercises:

| Check | What it shows |
|---|---|
| Training vs validation score | Gap = overfitting |
| Penalty curve, from no penalty to very strong (C in Task 1, alpha in Task 2) | Whether our chosen penalty sits near the best point |
| Coefficients: \|β\| > 10?, how many \|β\| ≥ 0.1, related clues cancelling (+/−), same sign in all 6 rounds | Believable, stable weights |
| Spectrum of the standardized clues (variance in the 1st direction, directions for 90 %, rank) | How many independent directions our clues really have |

Graphs for the presentation.

## Not tested (decided 11 Dec)

- New variable blocks (incl. the reviewer's "better football variables": mostly covered by the TT2 STATE variables
  and your blocks A and F).
- Threshold per 10-s band with 4 thresholds (E3) and "model early, persistence late" (E4): replaced by Idea 2,
  a smaller version.
- LASSO / PCA regression, interactions for Task 2, trees, full-resolution Task 1, Task 3 round 2: not enough time
  before the freeze for the expected gain.

Comments welcome. Thanks!
Mila
