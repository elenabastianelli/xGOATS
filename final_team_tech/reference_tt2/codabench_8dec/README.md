# team_tech2_codabench: the team's TT2 model, ready for Codabench

`team_tech2.py` (xGOATs, Team Tech 2) with **only the changes needed to upload it to Codabench**.
The features, models and results are the team's. No new ideas or improvements.

## Contents

| File / folder | What it is |
|---|---|
| `team_tech2_codabench.py` | Copy of `From teammates/Team Tech 2/team_tech2.py` + changes marked `[CODABENCH]` |
| `submission/` | **What gets uploaded** (as `submission.zip`) |
| `submission/forecast_model.py` | Task 1: team's final Ridge → 40 one-second shares → ≥ 0.5 keeps the ball → 1,000 labels |
| `submission/control_model.py` | Task 2: team's final Ridge → change of the home share per second → 1,000 × [Home, Away] |
| `submission/event_model.py` | Task 3 (optional): official baseline, always [0, 0] (the team did not do task 3) |
| `submission/tt2_features.py` | The script's feature code (lines 235–496) in NumPy only |
| `submission/tt2_weights.npz` | The team's final models (written by `team_tech2_codabench.py`) |
| `check_port.py` | Local test (not uploaded): NumPy features vs the script's features, window by window |
| `cache/`, `outputs/` | Written by the script (not uploaded) |

## Changes compared with team_tech2.py, and why

| # | Change | Why Codabench needs it |
|---|---|---|
| 1 | Paths: data in `Sport Analytics/Bundesliga-6games-full-project-data`; cache/outputs in this folder | Do not write into the team's folder |
| 2 | Export also saves the centring values of the task 2 features, and copies the weights to `submission/` | Without them the task 2 model cannot predict |
| 3 | Feature code rewritten in NumPy (`tt2_features.py`): grid Voronoi without `cKDTree`, exact Voronoi cell by polygon clipping instead of `scipy.spatial.Voronoi` | The server has only NumPy and PyYAML |
| 4 | Ball cleaned with past frames only | The server never gives future frames (the script's `clean_ball` looked up to 1 s ahead) |
| 5 | Attacking direction = which team stands further left in the first second of the half (kickoff: each team in its own half). Script: the goalkeeper's mean x over the whole half. Same answer in all 24 team-halves | The server gives no roster and no future |
| 6 | effort40 computed from positions, as in the script (not the kit's `effort40` arrays) | The kit's arrays skip dead-ball frames: not what the model was trained on |
| 7 | Possession 0 ("unavailable") at the cutoff → last known team | The script never saw it (it skipped those windows); the server may send it |

## How to use

```bash
# 1. Fit the team's models and write submission/tt2_weights.npz (first run reads the XML: ~17 min)
python team_tech2_codabench.py

# 2. Check that the NumPy features match the script's
python check_port.py

# 3. Official test with the starting kit (only the public match J03WMX is allowed)
cd "../../Final Team Tech/starting_kit_v2"
python student.py evaluate --data ../public_data --submission "../../Team Tech 2/team_tech2_codabench/submission"

# 4. Package for upload
python student.py package --submission "../../Team Tech 2/team_tech2_codabench/submission" --out ../submission_team_tech2.zip
```

Note: J03WMX is one of the six training matches, so its score only shows that the pipeline works,
not how good the model is (that is the team's leave-one-match-out result).

## Test results (8 Dec 2026)

1. `team_tech2_codabench.py` reproduces the team exactly: `task1_results.csv` and `task2_results.csv` identical
   (difference 0.0); final model coefficients equal up to 1e-6.
2. `check_port.py` (3,842 windows): every NumPy feature equals the script's (attacking direction 100 %);
   task 1 labels: 0 of 153,680 seconds change; task 2: at most 0.09 percentage points (ties in the 1 m grid).
3. Official kit test (`student.py evaluate`, both halves of J03WMX, 884 windows): runs without errors in 1 min 43 s,
   also in a clean environment with only Python 3.11 + NumPy 2.2.6 + PyYAML 6.0.3 (the kit's requirements).

| macro F1 | switch-count MAE | control MAE 0–10 | 10–20 | 20–30 | 30–40 | shot points | foul points |
|---|---|---|---|---|---|---|---|
| 0.639 | 2.75 | 4.1 | 7.8 | 8.6 | 9.6 | 123 | 147 |

   J03WMX was a training match: these numbers only show that the pipeline works.
4. Upload file: `submission_team_tech2.zip` (5 files, 39 KB: the 3 model files, `tt2_features.py`, `tt2_weights.npz`).
