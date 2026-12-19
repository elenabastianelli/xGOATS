# Day 3 tests (18–19 Dec): scripts

Results and lessons: `../../RESULTS_DAY3_TESTS.md`. None of these variants beat Day 3; they are kept so the tests can
be repeated.

Run from `final_team_tech/` with Python 3.11 + numpy (the kit's environment). `KIT` = the starting kit folder
(`starting_kit_v2`), `OUT` = any output folder. The window tables must exist first (the 4 build scripts listed in the
main README, "How to run").

| Script | Test | Command |
|---|---|---|
| `day3_variants.py` | Day 3 training with the weight settings as arguments; LOMO of A, B, C and the info rows; weights for A, B, C. Shared by all the other scripts | `python harness/day3_tests/day3_variants.py . KIT OUT` |
| `variants2.py` | D (PCA on 16 variables), E (tempo similarity models) | `python harness/day3_tests/variants2.py . KIT OUT` |
| `build_speed.py` | the 6 speed clues for every window (`t1_speed_features.py`) | `python harness/day3_tests/build_speed.py . harness/day3_tests OUT/speed.npz` |
| `variants3.py` | F, G, H (speeds) | `python harness/day3_tests/variants3.py . KIT OUT OUT/speed.npz` |
| `groups_pca.py` | correlations by group, block PCA I | `python harness/day3_tests/groups_pca.py . KIT OUT OUT/speed.npz OUT/correlations.csv` |
| `build_passdir.py` | the 2 pass direction clues (`t1_pass_direction.py`) | `python harness/day3_tests/build_passdir.py . harness/day3_tests OUT/passdir.npz` |
| `variants5.py` | V1, V2, V3 (block PCA with all variables) | `python harness/day3_tests/variants5.py . KIT OUT OUT/speed.npz OUT/passdir.npz` |
| `variants6.py` | LOMO of the team columns (T) | `python harness/day3_tests/variants6.py . KIT OUT` |
| `build_teams.py` | final weights of T (team columns) | `python harness/day3_tests/build_teams.py . KIT OUT` |

`packages/` holds the `forecast_model.py` of the variants that needed new code (the others only change
`task1_two_step.npz`). To rebuild a package: copy the 14 files of `submission/`, replace `task1_two_step.npz` with the
script's output, and for E, F/H, V1–V3 and T also replace `forecast_model.py` with the one in `packages/`. F/H also
need `t1_speed_features.py`; V1–V3 need both `t1_speed_features.py` and `t1_pass_direction.py` (imported at the top).
The files must sit at the root of the zip.
