# Team Tech 2: modelling plan

This file summarises what we discussed for the Team Tech 2 models and how we plan to build them. It is a proposal for the team to review. Values marked **PROPOSAL** are open.

- **The TT2 code is one script: `tt2/team_tech2.py`.** It builds the data, fits all models of tasks 1 and 2, and writes the tables and figures for the report to `outputs/tt2/`. The other `.py` files in this folder are an earlier draft and are not needed for TT2.
- The script also keeps the parts of the TT2 cells added to the team notebook that we agreed to keep:
  - the OLS / Ridge / Lasso / Elastic Net comparison;
  - the multi-output Ridge on 40 one-second blocks;
  - the correlation heatmap;
  - the error-by-horizon plot;
  - the current Voronoi share as a feature;
  - RMSE as an extra, unofficial metric.
- Ideas we postponed are listed in section 10, for the final evaluation (Codabench, 14 December).

## 1. What Team Tech 2 asks, and what we deliver

The TT2 text (Week 9) asks for:
1. models for three tasks:
   - possession switches;
   - the future home pitch-control share;
   - shots and fouls;
2. a simple baseline for each task;
3. a test of whether physical load or other new features improve on the baselines;
4. a strategic synthesis: when should athletes push hard, and when can the team get results without burning load?

The deliverable is a report of at most 5 pages, plus the peer review of team contributions.

Our plan:
- **Tasks 1 and 2 are built directly in the format of the final evaluation.** The horizon is 40 s and we use the official metrics. The TT2 work then becomes the Codabench submission.
- Codabench itself is not needed to hand in TT2. Its starting kit is still useful: it has the official metric code, the staff baselines and a sample match in the input format.
- **Task 3 is optional** in the final evaluation and is not planned for TT2.
  - The TT2 text does list it, with a baseline: the historical shot and foul frequency.
  - The team decides whether to add that baseline alone.

## 2. Facts that shape the design

### Codabench input
The input is a dictionary that ends at the cutoff (Week 7 guide). It contains:
- player (x, y) and ball (x, y), **with no ball height**;
- possession: 1 = Home, 2 = Away, 0 = unavailable;
- the ball-in-play flag;
- `control`: Home and Away Voronoi fractions;
- per-player speed and acceleration;
- per-player `effort40` and `coverage40`;
- events, with `event_available_time` and attributes as JSON strings.

### Prediction runs on NumPy only
On the server, only Python 3.11, NumPy and PyYAML are available at prediction time.
- We train locally and export the coefficients.
- A linear or logistic model is then a few lines of NumPy.

### effort40
- For each player and frame: Σ|a|·Δt over the most recent ≤ 1000 frames (40 s).
- Speed = displacement / 0.04 s, and a = change of speed / 0.04 s, computed from raw positions.
- Both speeding up and slowing down count.
- `coverage40` = number of valid acceleration samples / 1000. It is below 1 when the history is shorter than 40 s, for example at the start of a half, after a substitution or after missing tracking frames.

### The task 2 target is the simple Voronoi
- The pitch is clipped to 105 × 68 m and goalkeepers are included: C_H = home cell area / (105 × 68).
- It is not the time-to-arrival pitch control of Team Tech 1. TTA can still be used inside features.

### Possession at dead ball
Checked on the six matches, over 592 stoppages:

| Finding | Value |
|---|---|
| Frames with BallPossession = 0 | none |
| Stoppages where the team changes | 70%, always exactly at the first dead frame |
| Possession during the stoppage = team taking the restart | 97.6% |
| Changes during a stoppage | none, except 2 back-and-forth cases |
| Total dead-ball time | about 40 min per match |

- So the DFL gives the ball to the restarting team **at the moment the ball goes dead** and keeps it there until the restart.
- Codabench scores all 1000 frames, so dead-ball frames stay in the labels unchanged. They need no special treatment.

### Data
- J03WMX (Köln–Bayern) is a Bundesliga match.
- The other five are home matches of Fortuna Düsseldorf in the 2. Bundesliga.

## 3. Common set-up for tasks 1 and 2

**Windows**
- One cutoff every 5 s with the ball in play, at least 10 s after the start of a half.
- Input: the history up to the cutoff. Target: the 1000 frames after it (40 s).
- This gives about 650 windows per match, about 4,000 in total.
- Why this choice:
  - Codabench gives no rule for the cutoffs. The guide only suggests that the input should cover active play.
  - A cutoff every second would give five times more windows. But consecutive 40-s windows overlap almost entirely, so they add little information and make the code slower.
  - Cutoffs at dead ball are left out because the restarting team is already known (section 2).
- **To check:** how Codabench chooses its cutoffs, using `public_data`.

**Validation: nested leave-one-match-out, a rotating 4/1/1 split**
1. One match is the test match. It is not used for any choice.
2. Of the other five, four are used for training and one for validation, rotating five times. This chooses the regularisation strength.
3. The model is refitted on the five matches with the chosen strength and scored on the test match.
4. This is repeated with each of the six matches as test match.

We report the mean ± sd over the six test matches, and Köln–Bayern on its own. We never split within a match:
- the same teams would appear in training and test;
- minutes of play would be confounded with fatigue, which is the effect we want to measure.

**Model family**
- Linear models: a logistic model for task 1, a linear model for task 2.
- Fitted with and without regularisation (section 7).

## 4. Features (TT2 version)

**Definitions**
- *P* is the team in possession at the cutoff and *D* the defending team.
- The **ball carrier** is the P player nearest to the ball. Codabench does not say who has the ball.
- Coordinates are taken in P's attacking direction.

| Group | Feature | Definition |
|---|---|---|
| State | `time_since_switch` | seconds since the last possession change (capped at 120 s) |
| State | `switches_40s`, `switches_120s` | possession changes in the last 40 s and 120 s |
| State | `poss_share_60s`, `poss_share_300s` | share of frames P had the ball in the last 60 s and 300 s |
| Zone | `ball_x` | m along P's attacking direction (0 = halfway line, 52.5 = goal line attacked) |
| Zone | `ball_y_abs` | m from the long axis of the pitch (0 = centre, 34 = touchline) |
| Proximity | `proximity_ratio` | log(d_D3 / d_P3), where d_P3 is the mean distance to the ball of the 3 nearest P players (carrier excluded) and d_D3 that of the 3 nearest D players. Positive values mean teammates are closer than opponents. |
| Pressing | `pressure_carrier` | pressure on the ball carrier from Andrienko et al. (2017), formula below |
| Control | `control_P` | current simple-Voronoi share of P, mean over the last second (as in the team notebook) |
| Support | `support_area` | log of the total area (m²) of the Voronoi cells of the 2 P players nearest the ball carrier. The cells come from the exact Voronoi diagram of all players, clipped to the pitch; the log is taken because a few cells are very large (median about 280 m², maximum about 4,000 m²). |
| Ball movement | `ball_speed` | ball speed over the last 0.2 s (m/s): high when the ball is in flight |
| Ball movement | `ball_free` | distance from the ball to the nearest player, capped at 20 m: large when the ball is loose or in flight |
| Ball movement | `near_touchline`, `near_goalline` | exp(−distance to the line / 5 m): 1 on the line, about 0 beyond 15 m |
| Ball movement | `out_soon` | exp(−t / 2 s), where t is the time the ball needs to reach the nearest line at its current velocity; 0 if it moves away from the lines. About 70% of stoppages switch possession at the moment the ball goes out. |
| Control dynamics (task 2 only) | `control_trend` | change of the home Voronoi share over the last 5 s |
| Control dynamics (task 2 only) | `proj_change_2s`, `proj_change_5s` | home Voronoi share with every player moved 2 s and 5 s ahead along their current velocity, minus the current share (idea from the team notebook) |
| Load | `effort_P`, `effort_D` | team mean of effort40 / coverage40, over players with coverage40 ≥ 0.5 (**PROPOSAL**) |

**Pressing as in the literature.** For each defender j at distance d_j from the carrier:

$$L_j = D_{back} + (D_{front} - D_{back})\,\frac{z_j^3 + 0.3\,z_j}{1.3},\qquad z_j = \frac{1+\cos\theta_j}{2},\qquad \text{pressure}_j = 100\,\Big(1-\frac{d_j}{L_j}\Big)^{q}\ \text{if } d_j < L_j \text{, else } 0$$

- θ_j is the angle, at the carrier, between the direction of the goal P attacks and the direction of the defender.
- Constants: D_front = 9 m, D_back = 3 m, q = 1.75.
- `pressure_carrier` = Σ_j pressure_j. It can exceed 100.
- A defender between the carrier and the goal exerts pressure from up to 9 m; a defender behind the carrier only from up to 3 m.
- Merckx et al. (2021) use the same measure; above 35 they treat the carrier as pressed.
- Note: the paper prints z = (1 − cos θ)/2, but its Figure 1 only matches (1 + cos θ)/2.

**Feature ladder.** Feature groups are added in steps:

| Step | Groups |
|---|---|
| S0 | state |
| S1 | S0 + zone and control |
| S2 | S1 + proximity and pressing |
| S3 | S2 + support area |
| S4 | S3 + ball movement (task 2: also control dynamics) |
| S5 | S4 + load |

**The answer to "does load help?" is S5 against S4**, in both tasks.

**Before modelling,** compute the correlation matrix of the features on the training data.
- If two features have |r| > 0.9, keep one of them.
- Moderate correlations are left to Ridge.
- Proximity and pressing are expected to correlate.

## 5. Task 1: possession in the next 40 s

**Baselines**
1. Persistence: the team on the ball keeps it for 40 s.
2. Mean number of switches: the training mean, rounded and spread evenly over the 40 s. This is the example given in the TT2 text.
3. Staff baseline (from the starting kit): a multi-output Ridge on historical possession, ball position, control, speed and absolute acceleration. It predicts the Home fraction of each 1-s block, thresholds at 0.5 and repeats each label for 25 frames.

**Models.** There are two families, each run on the four feature steps.

1. **Multi-output linear models on 40 blocks: OLS, Ridge, Lasso, Elastic Net.**
   - The target of block b is the share of second b in which the team on the ball at the cutoff still has it.
   - A predicted share ≥ 0.5 keeps the ball. Each block's label is repeated for its 25 frames.
   - This is the structure of the staff baseline.
2. **Discrete-time hazard model on 1-s blocks**, described below.

**Decision rules chosen in validation ("tuned rule").** Each model gives probabilities, and a rule turns them into the 1,000 labels. Besides the default rules, task 1 reports two tuned rules:
- for the Ridge: the team on the ball loses it when the predicted share drops below t − m, and gets it back only above t + m. The values tried are t ∈ {0.40, 0.45, 0.50, 0.55} and m ∈ {0, 0.05, 0.10}; the margin m prevents flickering around the threshold;
- for the hazard model: the first switch is placed where the expected count reaches c, the next ones at c + 1, c + 2, …, with c ∈ {0.5, 0.75, 1, 1.5, 2}.

The rule is chosen on the validation matches only, never on the test match. The selection score weighs the two official metrics equally: the relative gain in macro F1 over persistence plus the relative reduction of the switch-count error.

**Hazard model.** For window i and block b = 1, …, 40, with Y_{i,b} = 1 if possession changes at least once in second b:

$$\operatorname{logit} P(Y_{i,b}=1 \mid \mathbf{x}_i) = \alpha_{k(b)} + \boldsymbol\beta^\top \mathbf{x}_i + \mathbb{1}[b \le 5]\;\boldsymbol\gamma^\top \mathbf{x}_i$$

- x_i are the features of section 4 at the cutoff, standardised.
- α_k(b) is an intercept for the horizon band of block b: 1–2, 3–5, 6–10, 11–20 or 21–40 s.
- γ lets the features weigh differently in the first 5 s, since their effect fades with the horizon.
- The model is fitted by penalised maximum likelihood (section 7).

**From probabilities to 1000 labels**
1. The expected number of switches up to block b is Λ_{i,b} = Σ_{j ≤ b} p̂_{i,j}.
2. A switch is placed in the middle of the block where Λ crosses 0.5, 1.5, 2.5, …
3. Labels alternate starting from the team on the ball at the cutoff.

The 0.5 threshold is tuned in validation (**PROPOSAL**).

**Metrics**
- Codabench metrics: macro F1 over all frames pooled, and the MAE of the number of switches per window.
- Also: the AUC of "the team on the ball loses it within 5 s", with score 1 − Π_{b ≤ 5}(1 − p̂_{i,b}).
- Also, for completeness: the RMSE of the predicted block shares. This is not a Codabench metric.

## 6. Task 2: home pitch-control share in the next 40 s

**Baselines**
1. Persistence: Ĉ_H(t + h) = C_H(t).
2. Mean home share over the training matches. This is the example given in the TT2 text.
3. Staff "effort" baseline (from the starting kit), adapted from Mortensen & Bornn (2020).

**Models: multi-output linear models on 1-s blocks (OLS, Ridge, Lasso, Elastic Net).** For h = 1, …, 40 s, where C_H(t + h) is the mean home share in second h:

$$C_H(t+h) - C_H(t) = a_h + b_h\big[C_H(t) - \tfrac12\big] + s(t)\big(c_h + \mathbf{d}_h^\top \mathbf{x}(t)\big) + e_h\,\bar E_H(t) + f_h\,\bar E_A(t) + \varepsilon$$

The terms:
- C_H(t) is the current Voronoi home share: the mean of the last second of `control` (**PROPOSAL**).
- s(t) = +1 if the home team has the ball at the cutoff, −1 if the away team has it.
- x(t) are the task 1 features of section 4 without load, computed for the team on the ball.
- Ē_H and Ē_A are the home and away team means of effort40 / coverage40.

How to read the coefficients:
- b_h < 0: control drifts back towards 50%.
- c_h: how much space the team on the ball gains or loses.
- d_h: how the situation of the team on the ball (zone, proximity, pressing, connectivity) moves control.
- e_h and f_h: **does recent effort buy control?** This is the TT2 question.
- Using only the home − away effort difference is the special case e_h = −f_h.

Prediction:
- Ĉ_H(t + h) = clip(C_H(t) + ŷ_h, 0, 1). Every frame of second h gets that value, and Away = 1 − Home.
- One multi-output Ridge is 40 regressions with the same features.

**Why 40 blocks and not 4 models?** The metric is reported in four 10-s bands, but control changes smoothly. Predicting each second and then scoring by band follows the curve better than four flat values. It is also the structure of the staff's task 1 baseline.

**Metrics**
- Codabench metric: the control MAE in percentage points in the four bands 0–10, 10–20, 20–30 and 30–40 s.
- Also, for completeness: the RMSE.

## 7. Regularisation and workflow

**The models**

| Model | What it is | Role |
|---|---|---|
| No penalty | Classic logistic or linear regression, by maximum likelihood or least squares (OLS) | Reference |
| **Ridge (L2)** | Adds λΣβ²: shrinks all coefficients and splits the weight between correlated features | **Main model**: the one we report and would submit |
| **Lasso (L1)** | Adds λΣ\|β\|: sets some coefficients exactly to zero | Feature selection: in how many of the 6 test folds is each feature kept? |
| Elastic Net | A mix of the two | Comparison, as in the team notebook |

Regularisation does two things:
- it stabilises the coefficients of correlated features;
- it limits overfitting with many features and only six matches.

The Lasso keeps the features that add most to the prediction given the others, at the chosen penalty strength. This is not the same as statistical significance. Between two correlated features it may keep either one, so we count how often each feature is kept across the six folds.

**Workflow**
1. Build the windows and features for the six matches, and cache them.
2. Compute the correlation matrix of the features and drop near-duplicates (section 4).
3. For each ladder step (S0–S3), run nested leave-one-match-out:
   - no penalty;
   - Ridge, with λ chosen in the inner loop: block log loss for task 1, MAE for task 2;
   - Lasso, on the full step only.
4. Score the test matches with the official metrics and compare with the baselines.
5. Report:
   - a table of baselines vs steps;
   - the Ridge coefficients (mean ± sd over folds);
   - the Lasso selection counts.
6. Fit the final Ridge on all six matches with the most frequent λ.
7. Export the coefficients and the scaling (`.npz`), so prediction needs NumPy only.

**Implementation.** `scikit-learn` pipelines, in this order:
1. median imputation;
2. standardisation;
3. the model: `LogisticRegression` with `penalty=None`, `"l2"` or `"l1"` (saga solver) for task 1, multi-output `Ridge` for task 2.

The grid of penalty strengths is set in `config.py`.

## 8. Strategic synthesis

The question is when effort pays off in possession or control.
- Read the load coefficients at equal state, zone and pressing: the effort of the team on the ball and of the defending team for task 1, Ē_H and Ē_A for task 2.
- Compare S3 with S2: if adding load does not lower the error, the team gets the same results without burning load.

## 9. Time estimate

**TT2 version (one script, no connectivity, no task 3).** Expected run time on a laptop:
- first build of the six matches: about 5–10 min (cached afterwards);
- all models: about 10–25 min;
- quick mode, one match: a few minutes.

The rest of this section is the estimate for the full plan.

**Development**, for one person, with team review in parallel:

| Step | Estimate |
|---|---|
| Download and read the starting kit; reproduce the staff baselines on our matches | 0.5 day |
| Adapt the features (proximity, support area, coverage-normalised effort, state from the view of the team on the ball) | 0.5–1 day |
| Task 2 script and baselines | 0.5 day |
| Quick run on one match and fixes | 0.5 day |
| Full runs, tables, figures | 0.5 day |
| Report (5 pages) and team review | 1–2 days |
| **Total** | **about 3.5–5 working days** |

**Computing time** on a laptop. These are estimates before the first run:

| Run | Estimate |
|---|---|
| First build of the six matches (arrays and features; cached afterwards) | 10–20 min |
| Task 1: Ridge, 4 steps × nested LOMO (about 400 fits on about 160k block rows) | 10–30 min |
| Task 1: Lasso on the full step (about 100 fits, slower solver) | 15–60 min |
| Task 1: no penalty (6 fits per step) | < 5 min |
| Task 2 (Ridge in closed form) | < 2 min |
| Quick mode (one match, halves as folds) | a few minutes |

## 10. Postponed to the final evaluation

| Idea | Why not in TT2 | What it needs |
|---|---|---|
| **Pass-level model**: probability that a pass fails, with the intended receiver estimated from the ball path in the first 0.4 s (Anzer & Bauer 2022) and the TT1 time-to-arrival model | Heavy; the TT2 forecast does not need passes | The code is drafted (`pass_model.py`, `features.intended_receiver`). Testing it means checking receiver accuracy on successful passes against the DFL `Recipient` (Anzer & Bauer report 93%) and calibrating the ball's rolling deceleration: about 1–2 days, plus about 1 day for the pass model. |
| Pass-level hypotheses: pass distance; opponents in the passing lane (Merckx rectangle, Anzer & Bauer corridor); pitch control around passer and receiver | Pass-level | The pass-level model |
| Passer's success rate so far, shrunk towards the team rate | Pass-level; in an unseen match players may be new | The pass-level model |
| Ball height (DFL `Height`: flat / high) | No ball height on Codabench; the attribute may arrive after the cutoff (`event_available_time`) | Check `event_attributes` in `public_data` |
| Front-line acceleration of the pressing team | Kept simple: pressing as in the literature first | One feature on top of S2 |
| Change of pitch control as a pressure signal | Kept simple | One feature |
| Score state (goal difference), minute or time remaining, and their interaction | Little variation in six matches; on Codabench the score may not be recoverable | Check in the starting kit whether goals are in the supplied history |
| Home/away indicator | Not expected to matter | — |
| Distance and angle to goal | Mostly redundant with `ball_x` and `ball_y_abs` | — |
| Mean team speed; closing speed towards the ball; players near the ball moving towards it | Overlap with pressing | — |
| Numerical superiority within 10 m; compactness; team width and length; height of the defensive line; distance between opponents | Kept simple | — |
| Load over the last 30 s and 5 min; load of the 2 players nearest the ball; speed and acceleration bands (Mortensen & Bornn); ∫a² dt (TT1) | TT2 uses effort40 only | For 5-min load, check how much history Codabench supplies |
| Mean time the opponents need to win the ball back | Mostly constant within a match | — |
| The team's mean possession over the match so far | Mostly team strength | — |
| Recovery within 5 s after a loss (counter-pressing) | Smaller dataset; time | The same features, at the moments of loss |
| Tree models for the final submission | Tried in TT2 as a comparison (hazard model with gradient boosting): no better than the logistic version | Export of the trees to NumPy, only if a later version beats the linear models |
| Task 3 (shots and fouls in 30 s, with abstention) | Optional; the draft in the team notebook needs a fix | The draft counts an event only if it falls exactly on one of the 40 sampled frames, so most events are missed. The horizon should be 30 s, as on Codabench, and the Codabench score is +3 / −1 / 0 with abstention. |
| Comparison of pitch-control methods: simple Voronoi, TT1 time-to-arrival, Fernandez & Bornn Gaussian influence (figure and movie in the team notebook) | Codabench uses the simple Voronoi; not required for TT2 | Check the Fernandez & Bornn implementation first: its home share stays near 50% while Voronoi and TTA give 59–62% on the same frame. Empty cells probably count as 0.5. |

## 11. Results so far (27 November, six matches, nested leave-one-match-out)

All numbers are pooled over the six test matches. Full tables and figures are in `outputs/tt2/`.

**Task 1: possession**

| Model (all features, S5) | Macro F1 ↑ | Switch-count MAE ↓ | AUC, ball lost within 5 s ↑ |
|---|---|---|---|
| Persistence (baseline) | 0.585 | 3.15 | – |
| Mean number of switches (baseline) | 0.541 | **1.67** | – |
| OLS / Ridge / Lasso / Elastic Net (threshold 0.5) | **0.606–0.609** | 2.66–2.71 | **0.81** |
| Ridge, tuned rule | 0.600 | 2.46 | 0.81 |
| Hazard model | 0.524 | 1.70 | 0.80 |
| Hazard model, tuned rule | 0.561 | 1.72 | 0.80 |
| Hazard model with trees (gradient boosting) | 0.527 | 1.71 | 0.80 |
| Hazard model with trees, tuned rule | 0.559 | 1.73 | 0.80 |

- **No model is best on both official metrics.**
  - The linear models are best on timing (macro F1).
  - The mean-switches baseline and the hazard models are best on the count.
  - The tuned rules move each model along this trade-off (`fig_task1_tradeoff.png`).
  - The tuned Ridge always chose threshold 0.55 with no margin, so flickering was not the main problem.
- **What the features do:**
  - Zone and control lift the AUC of "ball lost within 5 s" from 0.55 (state only) to 0.78.
  - Proximity and pressing take it to 0.80.
  - The support area (S3) and ball movement (S4) each add a little: for the Ridge, the AUC goes 0.796 → 0.801 → 0.806 and the switch-count MAE 2.75 → 2.73 → 2.68. The support area has a consistent sign: the more space the two nearest teammates have, the more likely the team keeps the ball.
  - The hazard model with trees is not better than the logistic one. So the limit is the information available at the cutoff, not the shape of the model.
- **Horizon:** all models are accurate in the first seconds (macro F1 ≈ 0.94 at 1 s). After 25–30 s none can tell who will have the ball (macro F1 ≈ 0.5). There are about 3 switches per 40 s.

**Task 2: home Voronoi share (MAE, percentage points of the pitch)**

| Model | 0–10 s | 10–20 s | 20–30 s | 30–40 s | 0–40 s |
|---|---|---|---|---|---|
| Persistence (baseline) | 7.2 | 13.9 | 16.6 | 18.3 | 14.0 |
| Mean home share (baseline) | 14.5 | 15.2 | 15.8 | 16.3 | 15.5 |
| Ridge, S2 | 5.8 | 11.7 | 14.0 | 15.4 | 11.7 |
| Ridge, S3 (+ support area) | 5.8 | 11.6 | 14.0 | 15.4 | 11.7 |
| Ridge, S4 (+ ball movement and control dynamics) | **4.9** | **11.2** | **13.8** | **15.2** | **11.3** |
| Ridge, S5 (+ load) | 4.9 | 11.2 | 13.8 | 15.2 | 11.3 |

- The models beat both baselines in every band.
- The S4 group gives the largest single gain, mostly in the first 10 s. Its main driver is the share with players projected 5 s ahead (`proj_change_5s`).
- OLS, Ridge, Lasso and Elastic Net give the same numbers: with 3,842 windows and 18–22 features, regularisation has almost nothing to correct.

**Physical load (S5 vs S4).** In both tasks, adding effort40 changes the results only in the third decimal, in every test match (`fig_load_effect.png`). Once the state, the zone, the pressure and the movement of the ball are known, recent effort adds nothing to a 40-s forecast. This is an association, not a causal effect.

## 12. Sources

All papers are in `State-of-the-art/` in the team repository:
- Andrienko et al. 2017: the pressure formula.
- Merckx et al. 2021: pressing.
- Anzer & Bauer 2022: expected passes and the intended receiver.
- Mortensen & Bornn 2020: effort40 and the load measures.
- Fernandez & Bornn 2018: pitch control and space.

Course material:
- Week 7 guide *Football Final project Evaluation: Metric and Submission procedure*;
- Week 9 *Deliverable: Team Tech 2*.
