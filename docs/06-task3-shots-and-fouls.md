# 6. Task 3: shots and fouls

[← Physical load](05-physical-load.md) · [Documentation index](README.md) · [Next: Development history →](07-development-history.md)

**Question.** Will a shot occur in the next 30 seconds? Will a foul occur? For each question a model may answer yes
(+3 points if right, −1 if wrong), no (same scoring) or abstain (0 points).
**Code.** `submission/event_model.py` (the official baseline); studies: `experiments/task3_*.py`.

## 6.1 Base rates and the decision rule

Shots and fouls are rare. In the 284 Task 3 windows of the six matches, a shot followed in 45 (16 %) and a foul in 39
(14 %). Always answering "no" is therefore right 84–86 % of the time and earns 672 points for shots and 696 for fouls
over the six matches.

If *p* is the true probability of the event in a window, the expected points of each answer are

$$
E[\text{points} \mid \text{yes}] = 3p - (1 - p) = 4p - 1,
\qquad
E[\text{points} \mid \text{no}] = 3(1 - p) - p = 3 - 4p .
$$

"Yes" is the better answer only when 4*p* − 1 > 3 − 4*p*, that is when **p > 0.5**: the event must be more likely than
not.

<p align="center">
  <img src="figures/task3_points.png" width="70%" alt="Expected points of each answer"><br>
  <sub><b>Figure 6.1.</b> Expected points of a "yes" and of a "no" as a function of the true probability of a shot.</sub>
</p>

A typical window has a 16 % probability of a shot. The most dangerous windows that any combination of features could
identify had a shot about one time in three. For instance, a rule written in advance (the ball has advanced at least
20 metres towards goal in the last 10 seconds, it is within 30 metres of goal, and an attacker near goal is unmarked)
doubles the base rate, but remains far below 50 %, so answering "yes" in those windows loses points.

## 6.2 What was tried

- 54 configurations of small logistic regressions (different features, training subsets, with and without physical
  load), with calibration checks and per-match evaluation;
- football features defined in advance: momentum towards goal, unmarked attackers near goal, ball in the penalty
  area, duels, load of the players nearest the ball, time since the last change of possession;
- two hand-written rules.

No model beat "always no" overall and in at least four of the six matches. The best gained 4 points (one correct
"yes") in a single match, which is consistent with chance. Shot models reached a per-match AUC of about 0.58–0.59 at the
30-second horizon; foul models were indistinguishable from chance (AUC ≈ 0.50). The submitted model therefore keeps the
course's baseline answer: "no" to both questions, always.

## 6.3 How far ahead can danger be seen?

Although a "yes" never pays at 30 seconds, the features do detect danger. The same models were refitted for shorter
horizons, as a descriptive study.

<p align="center">
  <img src="figures/task3_horizons.png" width="80%" alt="Shot rate by horizon"><br>
  <sub><b>Figure 6.2.</b> Grey: share of windows followed by a shot within each horizon. Green: the same share in the
  2 % of windows rated most dangerous by the model.</sub>
</p>

Close to the event, danger is easier to recognise: the per-match AUC for shots falls from 0.82 at 5 seconds to 0.63
at 30 seconds, and within 5 seconds the riskiest windows are followed by a shot almost eight times more often than
average. Even then, this happens only about one time in four, so a "yes" never becomes a good bet.

## 6.4 Who shoots and who fouls?

The following counts use the official team sheets of the six matches. They are descriptive only: the competition
data do not include team sheets, so no model uses them.

<p align="center">
  <img src="figures/task3_roles.png" width="80%" alt="Shots and fouls per starting player by role"><br>
  <sub><b>Figure 6.3.</b> Shots and fouls per starting player, by role (substitutes not counted, so the rates are
  approximate).</sub>
</p>

- Forwards shoot the most per player, followed by midfielders and defenders.
- Forwards also commit the most fouls per player, about twice as many as defenders and midfielders: they press high up
  the pitch and often arrive late.
- 82 % of fouls are committed by the team without the ball. Since one team is always defending, possession alone does
  not indicate *when* a foul will occur.

---

[← Physical load](05-physical-load.md) · [Documentation index](README.md) · [Next: Development history →](07-development-history.md)
