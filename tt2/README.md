# Team Tech 2: possession (task 1), draft code

**Status: draft, not run yet.** The code passes a syntax check only. Expect small fixes on the first run.

This folder covers task 1 of Team Tech 2: predicting possession switches. It works on two levels.

| Level | Question | Unit | Script |
|---|---|---|---|
| A | How likely is a pass to be unsuccessful? This is the pass-level view used to test our hypotheses. | one DFL `Play` (pass or cross, set pieces included) | `pass_model.py` |
| B | Who has the ball in each frame of the next 40 s? This is the Codabench Task 1 format. | one cutoff every 5 s of play | `forecast.py` |

`possession_labels.py` is a descriptive analysis to run first. It covers:
- ball cleaning;
- switches per match;
- how many switches follow an unsuccessful pass;
- failure rates by pass type;
- the leakage check;
- the persistence baseline.

## Setup

1. Install the packages: `requirements.txt` at the repository root, which now includes `scikit-learn`.
2. Put the data **outside the repository**, because GitHub rejects files over 100 MB. The six DFL matches (XML) are expected in `../Bundesliga-6games-full-project-data`, next to the repository folder. To use another folder, set an environment variable:
   ```bash
   export TT2_DATA_DIR="/path/to/Bundesliga-6games-full-project-data"
   ```
3. The cache (`cache/`, parquet) is written next to the code and is not in git.
   - If you already have the cache of the Team Tech 1 script, it is reused.
   - Otherwise the first run reads the XML files, which takes a few minutes per match.

## Run

From the repository root:

```bash
TT2_QUICK=1 python tt2/possession_labels.py   # quick check on one match (J03WPY)
python tt2/possession_labels.py               # all six matches
python tt2/pass_model.py                      # level A
python tt2/forecast.py                        # level B
```

Every `# %%` block is a cell: in VS Code you can also run them one by one.

Outputs:
- `outputs/tt2/`: tables as CSV, figures as PNG, and the final level-B model as `.npz`;
- `cache/tt2_*`: feature tables, recomputed automatically when a parameter in `config.py` changes.

## Files

| File | Content |
|---|---|
| `config.py` | Paths and **all parameters**, with their source. Choices still to be confirmed are marked `PROPOSAL`. |
| `data.py` | Reading XML and cache (copied from the Team Tech 1 script); per-half arrays; ball cleaning; velocity; effort40; pass table; kick frame |
| `features.py` | Features of a pass (level A) and of a cutoff (level B); feature groups and ladders |
| `models.py` | Penalised logistic regressions; nested leave-one-match-out; metrics; level-B baselines and helpers |
| `possession_labels.py`, `pass_model.py`, `forecast.py` | Runnable scripts (see above) |
| `NEXT_STEPS.md` | What is left to do and the open questions before the TT2 delivery |

## Main design choices

All of these are open for discussion; see `NEXT_STEPS.md`.

### Validation

- The split is **by match, never by frame or pass**: nested leave-one-match-out. Each match is the test match once. The other five rotate as 4 training + 1 validation to choose the regularisation strength.
- Results are reported as mean ± sd over the six test matches.
- J03WMX (Köln–Bayern, 1. Bundesliga) is also reported on its own.

### Models

Four regularisation choices are compared on the same features and the same splits:
- no penalty (the logistic counterpart of OLS);
- Ridge (L2);
- Lasso (L1);
- Elastic Net.

All models are linear, so a trained model is a set of coefficients that NumPy alone can apply. That is all Codabench provides.

### The DFL `Recipient` is never a feature

For unsuccessful passes it is the opponent who got the ball. Instead, an **intended receiver** is estimated in the same way for every pass:
- the ball path is fitted from the first 0.4 s (simplified Anzer & Bauer 2022);
- the intended receiver is the teammate who can reach the playable ball first (time-to-arrival model of Team Tech 1).

The DFL recipient is used only to measure the accuracy of this estimate on successful passes.

### Labels and metrics (level B)

- **Labels:** possession labels include dead-ball frames, because the DFL `BallPossession` is 1 or 2 also when the ball is out of play. The Codabench targets come from the same field.
- **Metrics:** macro F1 over frames and the MAE of the number of switches, as on Codabench. Level A also uses log loss, Brier (skill score), AUC and calibration.

## Sources

The papers are in the repository folder `State-of-the-art/`:
- **Anzer & Bauer 2022**, *Expected passes*: intended receiver, ball physics, passing corridor, location features.
- **Merckx et al. 2021**, *Measuring the effectiveness of pressing*: pressing features, passing-lane rectangle.
- **Andrienko et al. 2017**, *Visual analysis of pressure*: pressure formula.
- **Mortensen & Bornn 2020**: effort40, speed and acceleration bands.
- **Fernandez & Bornn 2018**: pitch control and space. It is more relevant to task 2.
