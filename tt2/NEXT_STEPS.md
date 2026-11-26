# Team Tech 2: next steps and open questions

This list covers what is needed to deliver Team Tech 2: a report of at most 5 pages, with one submission for the whole team plus the peer review of team contributions. The code in this folder covers **task 1 (possession)** only. It is a draft and has not been run yet.

## 1. Review and add everyone's ideas (first)

- [ ] **Each teammate reviews this draft and adds their own ideas**: hypotheses, features, models and papers, for tasks 1, 2 and 3. We merge them into the feature groups in `features.py` and the parameters in `config.py`.
- [ ] Agree together on every value marked `PROPOSAL` in `config.py` and on the open questions below. Nothing in the draft is final.
- [ ] Decide who owns each piece:
  - task 1 level A;
  - task 1 level B;
  - task 2;
  - task 3;
  - report;
  - Codabench submission.

Hypotheses already in the draft for task 1:

| Hypothesis | Where in the code |
|---|---|
| Pressing on the passer: nearest defender, defenders within 3/5/10 m, Andrienko pressure | `pressing` group |
| Front-line acceleration of the pressing team towards the passer's goal | `front_line_speed`, `front_line_acc` |
| Location: distance and angle to goal, goal opening angle, distance to sideline and goal line | `location` group |
| Ball height: DFL `Height` and the tracked ball height in the first 0.4 s | `high`, `ball_z_max` |
| Pass distance and opponents between passer and receiver: Merckx rectangle, Anzer & Bauer corridor, interaction with flat passes | `pass_geometry` group |
| Local pitch control around passer and receiver (time-to-arrival model of Team Tech 1) | `pc_passer`, `pc_receiver` |
| Passer's success rate so far, shrunk towards the team rate | `passer_rate` |
| Mean time the opponents need to win the ball back; team possession share so far | `opp_regain_time`, `team_possession_share` |
| Physical load: effort40 (course definition) and seconds above 5.7 m/s | `load` group |

## 2. First run and sanity checks

Run `TT2_QUICK=1 python tt2/possession_labels.py`, then the full scripts, and fix the errors of a first run. Then check:

- [ ] Unsuccessful passes are about 21% of all passes.
- [ ] Accuracy of the intended receiver on successful passes (`passA_receiver_accuracy.csv`). Anzer & Bauer report 93%; a much lower value means the ball fit or the kick frame is wrong.
- [ ] Share of passes whose kick frame was refined, and the size of the shift.
- [ ] Ball cleaning: live-play jumps and removed frames (`labels_ball_cleaning.csv`). J03WMX has the most jumps (29 in TT1 check 12). Look at a few on a plot.
- [ ] Switches per match and per 40-s window are plausible; persistence baseline scores.
- [ ] Missing features (`passA_missing_features.csv`).

## 3. Open questions about the data

- [ ] **Possession at dead ball.** DFL `BallPossession` is 1 or 2 also when the ball is out of play: 44% of the frames of J03WPY are dead ball, and none has possession 0. Two things to find out:
  - Which team gets it?
  - Does the switch happen when the ball goes out, or at the restart?
  
  This matters because the Codabench labels include these frames.
- [ ] **19 passes with `Evaluation="successful"`** (instead of `successfullyCompleted`). What are they? They are counted as successful for now.
- [ ] **Event clock vs tracking.**
  - The first kick-off event is 0.3–1.6 s before the first tracking frame (TT1 check 13).
  - At the event frame, `BallPossession` agrees with the passing team in only 87–93% of passes (TT1 check 15).
  - The draft searches the kick within ±1 s (`KICK_SEARCH`). Check whether a per-match offset is better.
- [ ] **Ball height (Z):** check its quality before relying on `ball_z_max` and on the vertical fit of the ball path.
- [ ] **Throw-ins are included.** Anzer & Bauer excluded them. Check whether they behave differently (`labels_passes_by_restart.csv`); a restart indicator is already a feature.
- [ ] **Passes blocked within 0.4 s.** Anzer & Bauer model them separately; the draft does not.

## 4. Open questions about the method

- [ ] **Passing-lane width.** Merckx (d/4 below 10 m, 5 m above) and Anzer & Bauer (10 m) say "width" without saying whether it is the total or the half width. Total is assumed (`WIDTH_IS_TOTAL`).
- [ ] **Andrienko pressure.**
  - The paper prints z = (1 − cos Θ)/2, but its Fig. 1 matches z = (1 + cos Θ)/2. The draft uses the latter.
  - Only the direction to the goal is used as threat direction. The paper also uses directions towards attacking players.
- [ ] **Rolling deceleration of the ball** (`ROLL_DECEL`) is not given by Anzer & Bauer. Calibrate it on our tracking, from the speed decay of ground passes.
- [ ] **Player movement model.** The draft uses the Team Tech 1 time-to-arrival model with Spearman's parameters (5 m/s, 7 m/s²). Run a sensitivity check with Pfaff's parameters, as in TT1.
- [ ] **`PRIOR_SUCCESS` (0.79)** is computed on all six matches: a small leak. Compute it on the training matches only.
- [ ] **effort40** follows the course definition, from raw positions. It is noisier than the smoothed TT1 acceleration; compare the two.
- [ ] **Level B, cutoffs.** We take one every 5 s, with the ball in play only. How does Codabench choose its cutoffs? Check `public_data`.
- [ ] **Level B, threshold.** Tune `SWITCH_THRESHOLD` in validation: F1 (timing) and MAE (count) may prefer different values.
- [ ] **Level B, hazard model vs the staff ridge.** The draft has both. The staff ridge is approximated until we have the starting kit.
- [ ] **Level B, optional extras:**
  - the level A risk of recent passes as a level B feature (needs nested training);
  - Lasso and Elastic Net, which are slow on about 150k rows.

## 5. Codabench (final deliverable, 14/12)

- [ ] Download `starting_kit.zip` and `public_data.zip`. Check the keys of `event_attributes`, the meaning of `event_available_time`, and the staff baseline.
- [ ] Write a converter from our matches to the Codabench dictionary. Then compute the level B features **from the dictionary only**:
  - the ball has no height;
  - events are available only after `event_available_time`;
  - `control`, speeds, accelerations and effort40 are provided.
- [ ] `ForecastModel.predict` with NumPy only, loading `forecastB_final_model.npz`.

## 6. Report (TT2, max 5 pages)

- [ ] **Task 1:**
  - data and labels;
  - baselines;
  - level A: table features × regularisation, calibration, Lasso selection, group importance;
  - level B: baselines vs hazard model, with and without load.
- [ ] **Tasks 2 and 3:** not covered by this draft. Ideas for task 2 (forecast of the home Voronoi share; the Codabench target is the organisers' Voronoi):
  - baselines: persistence and mean share;
  - extrapolating positions with velocities for the first seconds;
  - ball position and possession as features (Fernandez & Bornn);
  - effort40 as the "effort buys control" question.
- [ ] **Strategic synthesis:** when pushing hard pays off in possession and control, and when the team keeps the ball without burning load. Fernandez & Bornn's active vs passive space gain is a useful frame.
- [ ] **Deadline:** confirm the extended deadline with the course staff. Remember the peer review of team contributions: without it the TT2 scores zero.

Never commit data, cache or outputs larger than 100 MB.
