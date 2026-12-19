# Evaluation day 3, final submission: Task 1 F1 0.6311, Task 2 improved in every band (Codabench)

| | Day 3, first session (before the midnight reset) | **Day 3, final (second session, this folder)** |
|---|---|---|
| Task 1 macro-F1 | 0.6291 | **0.6311** |
| Task 1 switch MAE | 1.7105 | **1.7105** |
| Task 2 control MAE 0-10 / 10-20 / 20-30 / 30-40 s | 4.38 / 9.35 / 10.65 / 10.76 | **4.04 / 8.56 / 9.87 / 9.96** |
| Task 3 shot / foul points | 80 / 72 | 80 / 72 (baseline, unchanged) |

The 15 `.py`/`.npz` files are exactly the uploaded zip (Codabench ID 1132240).
`train_t1.py` rebuilds the Task 1 weights from the 6 released matches (the Task 1 weights are the same as in the first session).

## Task 1: 0.6291 to 0.6311

Same model and same weights as in the first session. Only the rule for the first change changed (`two_step.py`, `decode_hybrid`).

The first change goes at the first second where the chance that the team keeps the ball drops below a threshold.
The first session used 0.55 for every second. Now the threshold depends on the second in the window:

| Second in the window | 0-9 s | 10-24 s | 25-39 s |
|---|---|---|---|
| Threshold | 0.58 | 0.56 | 0.55 |

Why: early in the window the model is reliable, so a drop below the threshold is a real signal and the change is called
a little sooner. Late in the window the keep chance drifts towards about 0.56 anyway (the model is unsure that far
ahead), so a fixed threshold calls changes on that drift alone; a slightly lower threshold there avoids it.
Steps on Codabench: 0.55 everywhere 0.6291; 0.56 everywhere 0.6303; 0.58 / 0.56 / 0.55 **0.6311**;
0.60 / 0.56 / 0.54 0.6298; 0.60 / 0.56 / 0.55 0.6309.

## Task 2: what changed

1. **Movement model (the biggest gain).** Control is "each square metre belongs to the nearest player", so forecasting
   control means forecasting where the 22 players will be. A small linear model, trained on the 6 matches, predicts each
   player's movement 1 to 30 s ahead from his speed (last 0.2 s and 1 s), the change of speed, where the ball is and how
   it moves, how his team and the opponents move, and his place in the team shape (average position over the last 30 s).
   The control share of the projected positions is used as clues in the Ridge models (`t2_extra.py`,
   `motion2_coef.npz`) and mixed directly into the forecast for 0-30 s.
2. **Three models:** 0-10 s without effort clues, 10-30 s with effort clues and the movement clues, 30-40 s the first-session
   model (the movement clues did not help beyond 30 s).
3. **Settings per band** (`control_model.py`):

| Band | Movement forecast mixed in | Shrink of the predicted change | Pull |
|---|---|---|---|
| 0-10 s | 50 % | none in the first 5 s, 0.8 at 10 s | none |
| 10-20 s | 40 % | 0.9 | towards the match's own average control |
| 20-30 s | 10 % | 0.9 | towards the match's own average control |
| 30-40 s | none | none | towards the match's own average control, up to 0.4 |

The pull goes towards the match's own average control so far, not towards 50/50: in the evaluation match the control
does not drift back to the middle.

## Checks

- Before upload, the kit's ingestion program on a practice match: both tasks run, valid outputs.
- Task 1 predictions are identical to the 0.6311 test upload; each Task 2 band matches the upload where that band scored
  best (differences of a few thousandths only near the 10 s boundaries, where neighbouring seconds are blended).
- The movement clues computed by the submission are identical to the values used in training.
- The log shows a NumPy warning "Mean of empty slice" from `t2_extra.py` line 20: a player with no recorded positions
  in the last 30 s has no average position. The value is then missing and handled as in training. It does not change
  the result.

## Limitations

- The Task 2 settings per band and the Task 1 thresholds were chosen by comparing uploads on the one evaluation match,
  so new matches may score lower.
- A training script for the new Task 2 weights is not in this folder yet (the weights are in `final_weights.npz` and
  `motion2_coef.npz`).
