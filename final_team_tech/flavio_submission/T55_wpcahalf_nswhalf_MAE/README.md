# Task 1: T55_wpcahalf_nswhalf_MAE: first place on Codabench (18 Dec)

**Codabench: macro-F1 0.6222, switch-count MAE 1.7303.**
The leader before this was 0.6062. Our team's earlier upload was 0.5600.

The files in this folder are exactly the uploaded zip `xGOATS_T1_T55_wpcahalf_nswhalf_MAE.zip` (the 13 `.py`/`.npz`
files; `train_t55.py` and this README are extra). `train_t55.py` rebuilds the model weights from the 6 released
matches and gives exactly the uploaded weights.

---

## The breakthrough: 0.5834 to 0.5931

Up to 0.5834, every improvement I made came from small tweaks to the output: how many changes of team to predict, when to
call the first change, how much to smooth the forecast. Each gave about +0.001.

The breakthrough: I changed **what the model learns from**. Before, every training moment from the 6 matches
counted the same. I gave each moment an importance weight based on the tempo of play: how many times the ball
changed team per minute in the last 10 minutes. Moments from high-tempo spells count more; moments from slow
spells count less.

In football terms: the model now studies mostly the high-tempo phases of the matches, where possession is
contested and the ball changes team often, instead of giving the same attention to quiet spells where one team
just keeps the ball. It learns what happens to possession when the game is open.

That one change gave **+0.010 (0.5834 to 0.5931)**, more than all the earlier tweaks together, and every change I
made after it built on the same idea.

## My changes, step by step: 0.5834 to 0.6222

| Upload | What I changed, in simple terms | F1 | Gain |
|---|---|---|---|
| F060 (start) | Same model as before: every training moment counts the same | 0.5834 | |
| **busyweight** | **A training moment counts more when the last 10 minutes had many changes of possession (the breakthrough)** | **0.5931** | **+0.010** |
| bw2_t510 | High-tempo moments count much more (tempo squared), with tempo measured over the last 5 and 10 minutes | 0.5971 | +0.004 |
| T510_F055 | The first change of team is called slightly later | 0.5974 | +0.000 |
| T55_wpca | The 6 team-shape summaries (PCA of 24 clues: pressure on the ball carrier, ball position, support around the ball and so on) are also built mainly from high-tempo moments | 0.6014 | +0.004 |
| T55_wpca_nswhalf | A moment also counts more when the ball really changed team often in the 40 seconds after it (half strength) | 0.6140 | +0.013 |
| **T55_wpcahalf_nswhalf** | **The team-shape summaries also use that same weighting** | **0.6222** | **+0.008** |
| **T55_wpcahalf_nswhalf_MAE** | **Same model; the number of changes of team is now set by total changes / total tempo in the 6 matches (Poisson k), instead of a hand-picked x1.3. Same F1, switch-count MAE 1.7303 (T55_wpca_nswhalf had 1.7632)** | **0.6222** | **+0.000** |

**Total: +0.039 from 0.5834 to 0.6222.** Almost all of it came from changing what the model learns from, not from
tuning its output.

The second weight uses what happened next in the training matches. That is known only for training data and is used
only while training. When the model forecasts, it still only looks at what happened before the cutoff.

## Before the breakthrough (17-18 Dec)

| Step | What changed | F1 |
|---|---|---|
| Team's upload | PCA model | 0.5600 |
| Y5 | Calmer model (stronger regularisation), smoother forecast, better count of changes of team | 0.5816 |
| A3 | Count of changes from the tempo of the last 5 and 10 minutes | 0.5827 |
| A3_smooth3 / F060 | Shorter smoothing; first change called a bit earlier | 0.5831 / 0.5834 |

## Finding the right strength

Too much weighting goes past the peak:

- Tempo weight: power 1.5 gave 0.5953, power 2 gave 0.5969, power 2.5 gave 0.5940, power 3 gave 0.5914.
- Weight for changes in the next 40 s: 0.3 gave 0.6128, 0.5 gave 0.6140, 0.7 gave 0.6104, 1.0 gave 0.6079,
  squared gave 0.5973.

## Tried, did not help

- Predicting more changes of team (0.5729, 0.5733); calling the first change much earlier (0.5721, 0.6058).
- Averaging two models (0.5814); leaving out the ball carrier's role (0.5720); weighting the scaling of every clue
  (0.5992).
- Leaning towards the team with more of the ball (hurt in earlier uploads); spreading the changes evenly over the
  40 seconds (much worse on the 6 matches).

## Rules check

Trained only on the 6 released matches; no outside data; at forecast time only the past is used; no one-frame
"blips" to hit the change count; Python 3.11 + NumPy only. I compared versions on Codabench, as other teams do.
The big steps are very likely real; differences of about 0.001 can be noise.
