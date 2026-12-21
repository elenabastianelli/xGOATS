# `experiments/final_week/`: tests of the final evaluation phase (18–19 December)

During the final evaluation phase, ideas were tested on top of the **18 December model** (in the code: "Day 3", the
model submitted on the third day of the phase; hidden-match macro F1 0.6291). Each idea was evaluated twice:
leave-one-match-out on the six matches and, when promising, by a submission to the hidden match
([§2.5](../../docs/02-methods.md#25-two-report-cards-and-the-winners-curse)). Only the time-varying decoding threshold
was retained ([§3.10](../../docs/03-task1-possession.md#310-ideas-that-were-not-retained)).

| Script | Idea | Mean per-match F1, six matches (18 Dec model: 0.6476) | Hidden match (18 Dec model: 0.6291) |
|---|---|---|---|
| `weighting_variants.py` | Other sample-weight settings: tempo³ in the PCA weights; change weight 1.5 in the PCA; 0.25 in the regressions | 0.6469 / 0.6475 / 0.6477 | 0.6267 / 0.6284 / 0.6274 |
| `fewer_features_and_tempo_models.py` | D: PCA on 16 features (without pressure, support and ball movement); E: five tempo-specific models instead of tempo² weights | 0.6465 / 0.6419 | 0.6204 / 0.5869 |
| `player_speed_variants.py` | Filtered player speeds at the cutoff: F as six columns, G inside the PCA, H as their own components | 0.6483 / 0.6469 / 0.6492 | F below 0.60; H 0.6238 |
| `group_pca.py` | One PCA per feature group (eigenvalue > 1 rule) | 0.6460 | not submitted |
| `group_pca_all_features.py` | Every feature inside group PCAs; with player speeds; with pass direction | 0.6400 / 0.6411 / 0.6410 | lower |
| `team_identity.py` | One indicator per team (+1 in possession, −1 defending) | 0.6460 | lower |

Feature builders and helpers:

| File | Purpose |
|---|---|
| `t1_speed_features.py`, `build_speed_features.py` | Savitzky–Golay filtered player velocities at the cutoff, for every window |
| `t1_pass_direction.py`, `build_pass_direction_features.py` | Direction of the ball in flight relative to the attacking direction |
| `build_team_identity_weights.py` | Weights of the team-identity variant |
| `packages/<variant>/forecast_model.py` | The Task 1 entry point of each submitted variant (otherwise identical to `submission/`) |

Usage: the scripts take the repository root, the starting-kit folder and an output folder as arguments, for example
`python experiments/final_week/weighting_variants.py . PATH/TO/starting_kit_v2 outputs/final_week`.
