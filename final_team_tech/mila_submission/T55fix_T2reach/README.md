# T55-fix + Task 2 reach: Codabench Day 2 submission (18 Dec)

**Codabench hidden match (ID 1130352): Task 1 macro-F1 0.6221, switch-count MAE 1.7171.
Task 2 control MAE 4.69 / 10.46 / 11.71 / 11.45 (0–10 / 10–20 / 20–30 / 30–40 s). Task 3 = [0, 0].**

The 13 `.py` / `.npz` files in this folder are exactly the uploaded zip.

## Task 1: T55 with a count-consistent decoder

Base: Flavio's T55 (`flavio_submission/T55_wpcahalf_nswhalf_MAE`, branch `flavio-evalday2-task1`), with its weights
unchanged. One line of `forecast_model.py` changes:

- **Problem found:** the hybrid decoder puts the first change at the first second where P(keep) < 0.55 and then fits
  the other N − 1 changes after it. When that first second comes late, the remaining changes do not fit, and the window
  gets **fewer changes than N**. That happened in 5.9 % of the windows of our 6 matches (2.73 placed vs N = 2.83).
- **Fix (no new tuned number):** use the hybrid only when all N changes fit after its first change; otherwise place the
  N changes with the exact decoder. Every window now has exactly the N changes that the count asks for.

| Model | Macro-F1 | Switch MAE |
|---|---|---|
| T55 | 0.6222 | 1.7303 |
| **T55-fix** | **0.6221** | **1.7171** |

Same F1 and a better switch MAE. The same fix on our rule-based model (RULES-W → RULES-W2) gave F1 0.5942 → 0.5958
and MAE 1.8355 → 1.7171.

## Task 2: v4 + who reaches the ball first

`control_model.py` and `final_weights.npz` add one variable to v4's Ridge: `reach_margin_path` (who gets to the ball's
path first, already computed by `t1_extra_features.py`). Locally (each match left out once): main metric 8.244 → 8.213,
better in 5 of 6 matches. The permutation test (p = 0.095 by 2-min block) gives insufficient evidence of a reliable
improvement.

| Codabench | 0–10 s | 10–20 s | 20–30 s | 30–40 s | Mean |
|---|---|---|---|---|---|
| v4 | 4.6903 | 10.5154 | 11.6083 | 11.4284 | 9.5606 |
| v4 + reach | 4.6865 | 10.4624 | 11.7075 | 11.4505 | 9.5767 |

The result is mixed on the hidden match: better in 0–20 s, worse in 20–40 s, and slightly worse on the mean.

## Checks (kit, public match J03WMX)

- Task 1 predictions are identical to T55-fix, and Task 2 predictions are identical to the v4 + reach build.
- Task 3 is [0, 0].
- Two runs give identical predictions in all 3 tasks.
- The only shared file that differs from v4 is `two_step.py` (T55's hybrid threshold 0.55). Task 2 only uses `tempo`
  from it.

## Limitations

- This is one hidden match. T55's settings were chosen by comparing uploads on it, so new matches may score lower.
