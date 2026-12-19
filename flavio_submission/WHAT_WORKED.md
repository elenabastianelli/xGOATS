# Task 1 / Task 2: what worked and what did not (evaluation days 2 and 3)

A general summary of what we tried on Codabench, to help anyone continuing from this version.

## How the evaluation windows are chosen (useful to know first)

- Every scored window has the ball in play for the whole next 40 s, so every possession change that is scored happens
  in open play.
- The windows come in runs, one cutoff per second, inside long spells of play. The evaluation match has only a handful
  of such spells, so small changes can move the score a lot.

## Task 1: what worked

- A calm model (strong regularisation, C = 0.001)
- The count of changes from the tempo of the last 5 and 10 minutes, fitted by Poisson maximum likelihood
- Light smoothing (3 s) of the forecast
- **Training weights towards high-tempo moments**, so the model learns mostly from spells where possession changes
  often, with a little extra weight for moments where possession changed a lot afterwards (light for the forecasts,
  stronger for the team-shape summaries)
- **A first-change threshold that depends on the second in the window:** higher early (the model is reliable), lower
  late (the keep chance drifts towards the threshold anyway)

## Task 1: what did not work (keep out)

- New clues of any kind (momentum, effort, control projections, extra events, who reaches the ball first)
- Tree models, averaging models, other model types
- More training moments, soft targets (the share of each second kept instead of yes/no)
- Other weightings: steeper or flatter, capped, equal per match, equal per spell of play, towards one-sided moments,
  changes counted over 20 s or earlier changes counted more
- Fewer predicted changes (costs a lot); more predicted changes (costs a little)
- One threshold for every second that is much higher or lower; moving the first change much earlier
- More or fewer PCA summaries than 6, other values of C or other smoothing lengths

## Task 2: what worked

- **Forecasting where the players will be (the biggest gain):** control is "nearest player owns the space", so a small
  movement model (own speed, slowing down, ball, team and opponent movement, place in the team shape) gives the best
  forecast of control, used both as clues and mixed into the forecast
- Constant speed is a bad forecast after a few seconds (worse than "nothing changes")
- Trusting the movement forecast more in the first 20 s, and less after 20 s
- Less shrinking of the predicted change once the forecast is good
- Pulling the late forecast towards the match's own average control, not towards 50/50
- Training weights towards high-tempo moments; no effort clues for the first 10 s

## Task 2: what did not work

- Using the movement clues beyond 30 s
- Ball clues (ball speed, distance of the nearest players), "ball in play" clues
- A very light tempo weighting for the first 10 s
- A strong pull towards 50/50
