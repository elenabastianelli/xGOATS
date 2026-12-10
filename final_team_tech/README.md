# xGOATs Final Team Tech: working folder

**Final models (10 Dec, in `submission/`):**

| Task | Final model |
|---|---|
| 1. Possession | Direct logistic regression, one per second: the TT2 variables WITH load + 3 lagged variables; threshold 0.5 |
| 2. Pitch control | Ridge, TT2 step S4 = TT2 variables WITHOUT load; smooth (interpolated) output |
| 3. Shots and fouls | Official baseline [0, 0] |

Upload file: `../submission_final_2026-12-10.zip` (built with the starter kit's own `package` command).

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
| `submission/` | The Codabench files with the **final models** (`final_weights.npz`); the 8 Dec version is in `reference_tt2/` |
| `harness/train_final.py`, `harness/check_final.py` | Final models fitted on all 6 matches; acceptance tests of the final submission |
| `data_codabench/`, `outputs/` | Generated data and results (not in git) |

Retraining needs the raw DFL data at the path set at the top of `converter/convert_to_codabench.py` (Mila's folders), and the starting kit in `../starting_kit_v2`.

## How to run (environment = the Codabench server)

```bash
# once (as in the course video): Python 3.11 + the kit's requirements.txt
conda create -n xgoats-codabench python=3.11 pip
conda activate xgoats-codabench
python -m pip install -r ../starting_kit_v2/requirements.txt      # numpy 2.2.6, PyYAML 6.0.3

# from final_project/
python converter/convert_to_codabench.py     # 6 matches -> data_codabench/ (about 6 min)
python converter/check_against_public.py     # compare with the official J03WMX
python harness/build_windows.py              # window table (about 1 min)
python harness/harness.py                    # baselines + starting model, official scoring

# final models (all 6 matches) and their acceptance tests
python harness/train_final.py                # -> submission/final_weights.npz
python harness/check_final.py                # training = Codabench, future scrambled, formats, repeatable, no memory

# the starter kit's own test and the upload file (from ../starting_kit_v2)
python student.py evaluate --data ../public_data --submission ../final_team_tech/submission
python student.py package --submission ../final_team_tech/submission --out ../submission_final_2026-12-10.zip
```

Graphs only: environment `xgoats-figures` (same + matplotlib). The NumPy models were checked once against
scikit-learn (same results: Ridge 1.7e-15, logistic 8.9e-8); that one-time script is not included.
