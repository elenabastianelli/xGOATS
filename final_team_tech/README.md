# xGOATs Final Team Tech: working folder

**Final models, 18 Dec (the version in `submission/`):** Flavio's Day 3 upload, file for file
(`flavio_submission/T1_G4__T2combo_day3`, Codabench Final Evaluation Day 3: Task 1 F1 0.6291, switch MAE 1.71;
Task 2 4.38 / 9.35 / 10.65 / 10.76), our best score. v5 (the same files plus Mila's count-consistent decoder in
`forecast_model.py`, `mila_submission/T55fix_T2reach`) scored slightly lower on Day 3, so `submission/` went back to
Day 3 the same evening. The weights are the same in both, so the `*_v5_*` scripts below rebuild them.

**18–19 Dec: 14 more Task 1 variants tested on top of Day 3; none beat it on Codabench.** What was tried, the scores and
the lessons: `RESULTS_DAY3_TESTS.md` (read it before trying new Task 1 ideas); scripts in `harness/day3_tests/`.

| Task | Final model (Flavio's Day 3) |
|---|---|
| 1. Possession | Two-step model on Mila's `pca_role_noload_plus` base (no load, no momentum), C = 0.001, 3-s smoothing. Training windows weighted towards high-tempo moments: tempo² × (1 + 0.3 × changes) for the 40 regressions, tempo² × (1 + 1.0 × changes) for the PCA. Count of changes = Poisson k × tempo of the last 5 and 10 minutes. Decoding (hybrid): first change where P(keep) < 0.55, the other N − 1 after it (when they do not all fit, the window gets fewer than N; forcing exactly N, as in v5, scored lower) |
| 2. Pitch control | v4 Ridge + 12 clues of `t2_extra.py` (control projected 1–4 s ahead, control against its recent history, recent trend); model without effort for 0–10 s, with effort for 10–40 s; weights tempo⁴; predicted change shrunk and pulled slightly towards 50/50 from 10 s on |
| 3. Shots and fouls | Official baseline [0, 0] |

Weights: `harness/train_v5_task1.py` and `harness/train_v5_task2.py` (Flavio's `train_t1.py` / `train_t2.py`,
writing into `submission/`); checks: `harness/check_v5.py`. See "How to run". **Warning:** `harness/train_final.py`,
`harness/train_two_step.py` and `harness/check_final.py` still build and check the v4 model: running the first two
overwrites the v5 weights in `submission/` (undo with `git checkout submission/`).

**v4 models (14 Dec; load first and kept in both models; Task 1 = two-step model since 12 Dec), kept for history:**

| Task | Final model |
|---|---|
| 1. Possession | Two-step model (`two_step.py`, weights `task1_two_step.npz`, see `RESULTS_TWO_STEP.md`): 40 logistic regressions (load first, then 6 principal components of the other 24 variables, then the ball carrier's role) say WHERE the changes are likely; k × tempo of the last 10 minutes says HOW MANY; exact decoding with that many changes. 0.695 / 1.86 (each match left out once). The 10 Dec model (logistic, threshold 0.5) is kept in `final_weights.npz` for comparison only |
| 2. Pitch control | Ridge, TT2 step S5 = all TT2 variables WITH load (effort_home, effort_away first); smooth (interpolated) output |
| 3. Shots and fouls | Official baseline [0, 0] |

Mila's 10 Dec proposal for Task 2 was S4 without load (0–40 s 8.39 vs 8.53). The team keeps load because the course
asks what effort buys; the "without load" model stays as a check in `harness/load_first.py`.
Upload file: build it with the starter kit's own `package` command (see below); `*.zip` files are not in git.

**Teammates: start with `START_HERE.md`** (results, graphs, and the one file to run: `run_final.py`). This README is for developers. Every step is recorded in `CHANGELOG.md`.

| Folder / file | What it is |
|---|---|
| `START_HERE.md`, `run_final.py`, `figures/` | The page for teammates, the one file to run, the graphs (`harness/make_figures.py`) |
| `reference_tt2/` | **Team Tech 2 reference, frozen** (team code + results, 8 Dec Codabench version) |
| `converter/convert_to_codabench.py` | Phase 1.1: our 6 DFL matches → the exact Codabench data format (`data_codabench/`) |
| `converter/check_against_public.py` | Phase 1.2: our converted J03WMX compared with the official public data |
| `harness/` | Phase 1.4b–1.7: NumPy models (`npmodels.py`), window table (`build_windows.py`), harness with baselines and starting model (`harness.py`) |
| `RESULTS_PHASE1.md` | Phase 1 results |
| `RESULTS_TASK1.md`, `harness/phase2_task1.py` | Phase 2 (Task 1) results and script |
| `RESULTS_TASK2.md`, `harness/phase3_*.py`, `harness/phase4_*.py` | Task 2 results, load analysis |
| `submission/` | The Codabench files with the **final models (Flavio's Day 3)** (`task1_two_step.npz` for Task 1, `final_weights.npz` for Task 2); the 8 Dec version is in `reference_tt2/` |
| `harness/train_v5_task1.py`, `harness/train_v5_task2.py`, `harness/check_v5.py` | 18 Dec: Flavio's Day 3 training scripts writing into `submission/` (same weights for Day 3 and v5), and checks 2–5 of `check_final.py` on the models in `submission/` |
| `RESULTS_DAY3_TESTS.md`, `harness/day3_tests/` | 18–19 Dec: Task 1 variants tested on top of Day 3 (weights, fewer variables, speeds, group PCAs, pass direction, team identity), none better; scores, lessons and scripts |
| `flavio_submission/`, `mila_submission/` | The Final Evaluation uploads of 17–18 Dec, each folder exactly as uploaded, with its README and training script |
| `RESULTS_TWO_STEP.md`, `harness/build_two_step_features.py`, `harness/train_two_step.py`, `harness/make_two_step_packages.py` | Final Task 1 model (12 Dec): tempo + role variables, the 4 variants checked fairly, final weights, one zip per variant (`outputs/packages/`, local kit runs) |
| `harness/train_final.py`, `harness/check_final.py` | Final models fitted on all 6 matches (`--exclude J03WPY`: on 5, for a fair Codabench test leaderboard); acceptance tests of the final submission |
| `harness/load_first.py` | The final models with the variable groups added one at a time, load first, plus the final models without load |
| `paths.py` | The folders outside git (match data, starting kit, public data, converted matches); environment variables override them |
| `data_codabench/`, `outputs/` | Generated data and results (not in git) |

Folders outside git are set in `paths.py`. Default: next to the repository folder (`../../Bundesliga-6games-full-project-data`, `../../starting_kit_v2`, `../../public_data` from here). Otherwise set `XGOATS_DATA_DIR`, `XGOATS_KIT_DIR`, `XGOATS_PUBLIC_DIR` (and `XGOATS_CODABENCH_DIR` for `data_codabench/`). Check with `python paths.py`.

## How to run (environment = the Codabench server)

```bash
# once (as in the course video): Python 3.11 + the kit's requirements.txt
conda create -n xgoats-codabench python=3.11 pip
conda activate xgoats-codabench
python -m pip install -r ../../starting_kit_v2/requirements.txt   # numpy 2.2.6, PyYAML 6.0.3

# from final_team_tech/
python paths.py                              # which folders are used, and whether they exist
python converter/convert_to_codabench.py     # 6 matches -> data_codabench/ (about 6 min)
python converter/check_against_public.py     # compare with the official J03WMX
python harness/build_windows.py              # window table (about 1 min)
python harness/harness.py                    # baselines + starting model, official scoring

# final package (18 Dec, Flavio's Day 3, the version in submission/): weights from the 6 matches, checks
python harness/build_t1_extra.py             # pass in flight for every window
python harness/build_two_step_features.py    # tempo of the last 10 and 5 min, carrier role, momentum for every window
python harness/build_football_features.py    # pass shares, players behind the ball (the '_plus' variables)
python harness/train_v5_task1.py             # -> submission/task1_two_step.npz (--out DIR to write elsewhere)
python harness/train_v5_task2.py             # -> submission/final_weights.npz (task2 and task2b entries; the rest kept)
python harness/check_v5.py                   # future scrambled, match cut, formats, repeatable, no memory

# v4 (14 Dec, history). train_final.py and train_two_step.py write into submission/ and REPLACE the v5 weights
# (undo with: git checkout submission/); check_final.py checks the v4 model
python harness/train_final.py                # -> submission/final_weights.npz (Task 2; its Task 1 part is the 10 Dec model, unused)
python harness/phase17_v4.py                 # v4 against v3, both tasks, each match left out once
python harness/train_two_step.py --evaluate  # the 4 Task 1 variants, each match left out once
python harness/train_two_step.py             # -> submission/task1_two_step.npz (official) + outputs/two_step/
python harness/train_two_step.py --exclude J03WPY   # -> outputs/two_step/*_without_J03WPY.npz (test leaderboard)
python harness/make_two_step_packages.py     # one zip per variant in outputs/packages/ + local kit runs
python harness/train_final.py --exclude J03WPY   # -> outputs/final_weights_without_J03WPY.npz (test leaderboard)
python harness/check_final.py                # training = Codabench, future scrambled, formats, repeatable, no memory
python harness/load_first.py                 # load-first table (about 10 min) -> outputs/load_first/

# the starter kit's own test and the upload file (from the starting_kit_v2 folder; FTT = this folder)
python student.py evaluate --data ../public_data --submission FTT/submission
python student.py package --submission FTT/submission --out FTT/outputs/submission_final.zip
```

Graphs only: environment `xgoats-figures` (same + matplotlib). The NumPy models were checked once against
scikit-learn (same results: Ridge 1.7e-15, logistic 8.9e-8); that one-time script is not included.
