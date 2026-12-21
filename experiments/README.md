# `experiments/`: the studies behind each modelling decision

Each script answers one question with the leave-one-match-out protocol of
[§2.4](../docs/02-methods.md#24-leave-one-match-out-validation) (every setting chosen inside the training matches,
official scoring code). Each script states its question, method, inputs and outputs in its header. Most need the
outputs of [`pipeline/`](../pipeline/README.md) and are run from the repository root. Dates are 2026.

The last week of the competition has its own folder: [`final_week/`](final_week/README.md).

## Task 1: possession

| Script | Question | Outcome | Documentation |
|---|---|---|---|
| `task1_initial_ideas.py` | Do decision rules, count models or a hazard formulation beat the starting model? (10 Dec) | No clear gain; the "how many changes" problem identified | [§3.1](../docs/03-task1-possession.md#31-what-happens-after-the-cutoff) |
| `task1_feature_blocks.py` | Do lagged features (change over the last 3 s) help? (10 Dec) | Small gain, kept | [ch. 7](../docs/07-development-history.md) |
| `task1_load_check.py` | Does load help the proposed Task 1 model? (10 Dec) | Slightly; kept at the time | [ch. 5](../docs/05-physical-load.md) |
| `task1_new_features.py` | Do new feature blocks (reach, ball in flight, options, players behind the ball) help? (11 Dec) | Ball in flight helps; others not | [ch. 7](../docs/07-development-history.md) |
| `task1_penalty_per_band.py` | A separate penalty for each 10-s band? (11 Dec) | Small gain in F1, worse switch count | [ch. 7](../docs/07-development-history.md) |
| `task1_nested_threshold.py` | What decision threshold, chosen fairly inside the training matches? (11 Dec) | No threshold improves F1 | – |
| `task1_ablation.py` | Each 11 Dec idea added one at a time | Small F1 gains, worse switch count | – |
| `task1_nested_group_selection.py` | Backward elimination of feature groups, chosen inside the training matches | Exploratory, not adopted | – |
| `task1_group_contributions.py` | What is each feature group worth, in both tasks? | Exploratory | – |
| `task1_recipes_a.py`, `_b.py`, `_c.py` | Alternative recipes, new candidate features and a two-part count model (12 Dec) | None beats the reference by more than 0.006; features do not predict the count | [ch. 7](../docs/07-development-history.md) |
| `task1_build_candidate_features.py` | Builds the candidate features of 12 Dec (`submission/phase8_features.py`) | – | – |
| `task1_staff_baseline_mixes.py` | Mixing the staff baseline's recipe and features with our model (12 Dec) | No mix adopted | – |
| `task1_possession_label_check.py` | How is the possession label assigned at the moment of a change? | Label timing documented | – |
| `task1_vs_kit_baseline.py` | The staff baseline as distributed, on each of the six matches | Our two-step model better on 4 of 5 unseen matches (F1) and 5 of 5 (switch count) | – |
| `task1_count_scaling.py` | Should the predicted count be scaled up or down? | F1 flat in the scale factor | [§3.6](../docs/03-task1-possession.md#36-stage-2-how-many-changes) |
| `task1_football_features_pca.py` | 37 football features, with PCA (13 Dec) | No robust gain | [§3.10](../docs/03-task1-possession.md#310-ideas-that-were-not-retained) |
| `task1_football_features_one_by_one.py` | The same 37 features one at a time, with random control features (13 Dec) | Only the long-pass share helps robustly | [§3.10](../docs/03-task1-possession.md#310-ideas-that-were-not-retained) |
| `task1_variants_with_football_features.py` | The four two-step variants with pass shares and players behind/ahead of the ball | +0.012–0.014 mean per-match F1; adopted | [§3.3](../docs/03-task1-possession.md#33-features) |
| `task1_make_variant_packages.py` | Builds and checks one competition package per Task 1 variant | – | – |
| `v4_evaluation.py` | Version 4 (match momentum; tempo of the last 5 min in Task 2) against version 3 (14 Dec) | Task 1 0.661 → 0.669; Task 2 8.37 → 8.16 | [ch. 7](../docs/07-development-history.md) |
| `v4_check_submission.py` | Acceptance checks of the version-4 package | Passed | – |

## Task 2: pitch control

| Script | Question | Outcome | Documentation |
|---|---|---|---|
| `task2_ridge_ideas.py` | Interpolating the forecast at frame level (10 Dec) | 0–10 s error 3.96 → 3.94; adopted | [ch. 7](../docs/07-development-history.md) |
| `task2_feature_ladder.py` | Team Tech 2 feature ladder on the competition windows (10 Dec) | Best without load (8.39); adding load 8.53 | [ch. 5](../docs/05-physical-load.md) |
| `task2_load_variants.py` | Which kind of effort matters for pitch control? Control with offside (12 Dec) | No variant consistently better | [ch. 5](../docs/05-physical-load.md) |
| `task2_control_level.py` | Exact control at the cutoff as the starting point; the match's control level (13 Dec) | Exact start adopted (0–10 s 3.94 → 3.87); level mixed | [ch. 7](../docs/07-development-history.md) |

## Physical load

| Script | Question | Outcome | Documentation |
|---|---|---|---|
| `load_analysis.py` | Hierarchical comparison and ablation of load, both tasks (10 Dec) | Task 1: small help; Task 2: better without load | [ch. 5](../docs/05-physical-load.md) |
| `load_build_measures.py`, `load_alternative_measures.py` | Five alternative load measures, defined before testing | None better | [§5.2](../docs/05-physical-load.md#52-what-load-added) |
| `load_first_ladder.py` | Models with load as the first feature group, then the others one at a time | Load alone ≈ persistence | [§5.2](../docs/05-physical-load.md#52-what-load-added) |
| `load_savitzky_golay.py` | Load from Savitzky–Golay filtered positions (14 Dec) | The raw measure was mostly noise; filtered load adopted | [§5.1](../docs/05-physical-load.md#51-measuring-load-from-tracking-data) |

## Task 3: shots and fouls

| Script | Question | Outcome | Documentation |
|---|---|---|---|
| `task3_build_features.py` | Windows, labels and features fixed in advance (11 Dec) | – | [ch. 6](../docs/06-task3-shots-and-fouls.md) |
| `task3_check_inputs.py` | Are the supplied input variables computed from the past only? | Yes, after recomputation | – |
| `task3_single_feature_screening.py` | Event rate in the most "dangerous" windows of each feature (descriptive) | At most about twice the base rate | [§6.1](../docs/06-task3-shots-and-fouls.md#61-base-rates-and-the-decision-rule) |
| `task3_models.py` | 54 logistic-regression configurations against "always no" | None better consistently | [§6.2](../docs/06-task3-shots-and-fouls.md#62-what-was-tried) |
| `task3_round2_build.py`, `task3_round2_models.py` | Football features and rules fixed in advance (12 Dec) | No gain | [§6.2](../docs/06-task3-shots-and-fouls.md#62-what-was-tried) |
| `task3_horizons.py`, `task3_horizon_figure.py` | How far ahead can shots and fouls be seen? (descriptive) | AUC 0.82 at 5 s → 0.63 at 30 s | [§6.3](../docs/06-task3-shots-and-fouls.md#63-how-far-ahead-can-danger-be-seen) |
| `task3_descriptive_facts.py` | Who shoots and who fouls? (descriptive) | 82 % of fouls by the defending team | [§6.4](../docs/06-task3-shots-and-fouls.md#64-who-shoots-and-who-fouls) |
| `task3_figures.py` | Figures of the Task 3 results | – | – |

## Validation and figures

| Script | Purpose |
|---|---|
| `overfitting_check.py`, `overfitting_figures.py` | Training versus validation scores, penalty curves, coefficient stability (11 Dec; [§2.6](../docs/02-methods.md#26-overfitting-checks)) |
| `build_staff_baseline_features.py` | The staff baseline's 44 features for every window, for comparisons |
| `figures_results_10dec.py`, `figures_candidate_features.py` | Figures of the 10 and 12 December results (superseded by `evaluation/make_figures.py`) |
