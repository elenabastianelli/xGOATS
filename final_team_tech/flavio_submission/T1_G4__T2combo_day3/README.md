# Day 3: Task 1 F1 0.6291, Task 2 improved (Codabench, 18 Dec)

| | Day 2 (T55_wpcahalf_nswhalf_MAE) | **Day 3 (this folder)** |
|---|---|---|
| Task 1 macro-F1 | 0.6222 | **0.6291** |
| Task 1 switch MAE | 1.73 | **1.71** |
| Task 2 control MAE 0-10 / 10-20 / 20-30 / 30-40 s | 4.69 / 10.52 / 11.61 / 11.43 | **4.38 / 9.35 / 10.65 / 10.76** |
| Task 3 shot / foul points | 80 / 72 | 80 / 72 (baseline, unchanged) |

The 14 `.py`/`.npz` submission files are the uploaded zip. `train_t1.py` and `train_t2.py` rebuild the weights from
the 6 released matches (checked: same predictions as the upload).

## Task 1: 0.6222 to 0.6291

Same model as day 2. Only the importance weights of the training moments changed, in two places:

| Weight | Day 2 (0.6222) | Day 3 (0.6291) |
|---|---|---|
| For training the 40 forecasts | tempo² × (1 + **0.5** × changes) | tempo² × (1 + **0.3** × changes) |
| For building the 6 team-shape summaries (PCA) | tempo² × (1 + **0.5** × changes) | tempo² × (1 + **1.0** × changes) |

(tempo = possession changes per minute over the last 5-10 minutes; changes = possession changes in the 40 s after
the moment, known only for training data.)

Steps: change weight 0.4 gave 0.6268, 0.3 gave 0.6287 (0.2 and 0.5 worse); then stronger PCA weights gave 0.6291.

In football terms: the team-shape summaries should focus strongly on the moments where possession flips, but the
forecast itself works best with a lighter touch, so it does not overreact.

Tried and not better: fitting the count with the weights, momentum, effort, per-second weights, 5 or 7 summaries,
C 0.0008 / 0.0012, other first-change timings and smoothing.

## Task 2: new clues

- **12 new clues** (`t2_extra.py`): where control will be in 1, 2, 3, 4 s if every player keeps running at their
  current speed; control now against the last 1, 5, 15, 30 s and the match so far; how fast control changed over
  the last 1, 2, 5 s.
- **Two models:** without the effort clues for the first 10 s, with effort for 10-40 s (each was best in its part).
- Training moments weighted by tempo⁴; the predicted change is shrunk (most around 10 s) and pulled slightly towards
  50/50 from 10 s on.

## Rules

Trained only on the 6 released matches; no outside data; at forecast time only the past is used; Python 3.11 +
NumPy only.
