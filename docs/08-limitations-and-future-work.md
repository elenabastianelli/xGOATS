# 8. Limitations and future work

[← Development history](07-development-history.md) · [Documentation index](README.md)

## 8.1 Limitations

**Selection on the hidden match.** The last settings of both final models (sample weights, decoding thresholds, the
Task 2 blend, shrinkage and mean reversion) were selected by comparing submissions on the hidden match, as the
organisers allowed. The reported hidden-match scores (Task 1: 0.631; Task 2: 8.11) are the best of many attempts and
are therefore optimistic (winner's curse, [§2.5](02-methods.md#25-two-report-cards-and-the-winners-curse)). On another
busy match somewhat lower scores should be expected; on a calm match, settings closer to version 4 would probably
perform better.

**Few and similar matches.** Only six matches were available, five of them with the same home team. Results may not
transfer to other teams, competitions or playing styles.

**Dependent windows.** Forecasting windows are often one second apart and share most of their future. The 1,839
windows are far from 1,839 independent observations, so differences of 0.001–0.002 in F1 cannot be resolved.

**The far future.** At 30–40 seconds the Task 1 model is slightly below persistence on the six matches
(macro F1 0.575 against 0.592). Beyond a few seconds, the timing of possession changes is largely unpredictable from
the current state of play.

**Timing versus count.** The Task 1 model predicts the number of changes well but places them poorly within the
window: it outperforms persistence in only 38 % of windows, although by a larger margin when it does.

**Reconstructed Task 2 training.** The leave-one-match-out numbers of the final Task 2 model come from a close
reconstruction of its training, and the movement model was trained on all six matches
([§4.6](04-task2-pitch-control.md#46-reproducibility-note)). They are slightly optimistic.

**Voronoi pitch control.** The competition's definition ignores player speed and direction. Conclusions about "space"
refer to this definition, not to more realistic models of pitch control.

## 8.2 Future work

1. **Better timing.** Features describing the next two or three seconds (an imminent tackle, a pass likely to be
   intercepted) could improve Stage 1 of the Task 1 model, which is the weak point of the forecast.
2. **Match-type adaptation.** The best settings differ between calm and busy matches. A model that first estimates the
   type of match and then chooses its settings might perform well on both; a first attempt (five tempo-specific
   models) failed, and more matches would be needed.
3. **More matches, more teams.** This would benefit every task, especially the rare events of Task 3.
4. **A richer movement model.** The learned movement model already outperforms constant-velocity and static
   forecasts; knowledge of player roles or of the likely next pass could improve it, and with it the pitch-control
   forecast.
5. **Physical load over longer time scales.** Fatigue may affect play over halves rather than over 40 seconds;
   locomotor-demand models (Mortensen & Bornn, 2020) and longer windows are natural next steps.

---

[← Development history](07-development-history.md) · [Documentation index](README.md)
