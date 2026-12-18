# Task 1 / Task 2: what worked and what did not (17-18 Dec)

A general summary of what we tried on Codabench, to help anyone continuing from this version.

## Task 1: what worked

- A calm model (strong regularisation, C = 0.001)
- The count of changes from the tempo of the last 5 and 10 minutes, fitted by Poisson maximum likelihood
- Light smoothing (3 s) of the forecast, and the first change called where the keep chance drops below 0.55
- **The breakthrough: training weights towards high-tempo moments**, so the model learns mostly from spells where
  possession changes often
- A little extra weight for moments where possession changed a lot afterwards: light for the forecasts, stronger
  for the team-shape summaries (PCA)

## Task 1: what did not work (keep out)

- Tree models (boosted trees)
- More training moments (extra cutoffs)
- Shifting or ramping the keep chances, and leaning towards the team with more of the ball
- Momentum and effort (load) clues
- Weighting too strongly (more than tempo squared, or too much weight on later changes)
- Other kinds of weights: "possession lost for long", per-second weights, the last 2 minutes only
- Changing the count of changes (fitted with the weights, or scaled up or down)
- More or fewer PCA summaries than 6, other values of C
- Other first-change timings or smoothing lengths, spreading changes evenly over the 40 s
- Averaging two models

## Task 2: what worked

- Training weights towards high-tempo moments (here a stronger weighting works best)
- Shrinking the predicted change, most around 10 s, and a light pull towards 50/50 later on
- **New clues (the biggest gain):** where control will be 1-4 s ahead if every player keeps their speed, control
  history (last seconds to the match so far) and recent control trends
- No effort clues for the first 10 s, effort clues for 10-40 s (two models)

## Task 2: what did not work

- Weighting by changes later in the window
- A much weaker or much stronger Ridge penalty
- A strong pull towards 50/50
- Tree models and a median-loss model

## Open ideas

- Task 2: less or no shrinking in the last 10 s, more projection horizons, a separate model per time band
- Task 1: small timing and smoothing steps around this version

**Warning:** tests on the 6 training matches often point the wrong way for the hidden match, for both tasks. Only
Codabench uploads were reliable.
