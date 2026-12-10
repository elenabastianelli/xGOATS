# Phase 1 results: the Codabench baseline workflow

xGOATs Final Team Tech · 9 December 2026 · team plan, Phase 1 (Elena's critical path)

**Verdict: Phase 1 is complete.** Our 6 matches are in the exact Codabench format, every model is now tested the way
Codabench scores it, and what we test is exactly what Codabench runs.

## What was done

| Step | Result |
|---|---|
| 1.1 Converter (`converter/convert_to_codabench.py`) | The 6 DFL matches in the exact kit format, in 6 minutes: 12 halves, 1,839 windows for Tasks 1–2 |
| 1.2 Check against the official public match J03WMX (`converter/check_against_public.py`) | **Identical**: positions, ball, possession, in play, time, speed, acceleration, coverage, control, events, windows and targets (rounding ≤ 1e-7; effort40 ≤ 5e-5). Two fixes found and made: DFL "Delete" records are not events; the corrected time (CalculatedFrame) is used only for shots |
| 1.3 effort40 | Our TT2 effort and the kit's effort40 are identical in most windows (median difference 0); they differ where tracking jumps occur (ours removes them). The starting model keeps ours; the kit's goes to Phase 4 as an alternative load measure |
| 1.4 Windows | Official rule found and reproduced exactly (see below) |
| 1.4b Models in NumPy (`harness/npmodels.py`) | Same results as scikit-learn (Ridge 1.7e-15, logistic 8.9e-8); scikit-learn no longer used |
| 1.5 Harness (`harness/build_windows.py`, `harness/harness.py`) | Variables from the Codabench code on the match cut at each cutoff; each match left out once; the kit's own scoring code; runs in 4 seconds |
| 1.6a Prefix test | Pass (60 cutoffs near restarts, spell edges, start of halves) |
| 1.6b Training = Codabench (test of the 8 Dec version; script not included) | Pass: the kit's ingestion program gives the same predictions as the harness (0 of 442,000 Task 1 labels differ; Task 2 1e-16) |
| 1.6 / 1.7 Baselines and starting model | Table below |

## The official windows (important)

Tasks 1 and 2 use every in-play spell of at least 80 s. Inside it, there is one cutoff per second, so the ball is in
play for the **40 s before and the 40 s after** every cutoff. The team's TT2 windows did not require this (their 40 s
often included throw-ins, goal kicks and other restarts). Consequences:

- 1,839 windows in the 6 matches (TT2: 3,842); on average **2.84 switches** per 40-s window; 18 % have none.
- **Persistence is much stronger** here (macro F1 0.685 vs 0.585 on the TT2 windows).

## Baselines and starting model (6 matches, each left out once, official scoring)

| Model | Macro F1 ↑ | Switch MAE ↓ | Control 0–10 s ↓ | 10–20 s ↓ | 20–30 s ↓ | 30–40 s ↓ |
|---|---|---|---|---|---|---|
| Persistence (baseline) | 0.685 | 2.84 | 5.13 | 9.69 | 11.56 | 13.30 |
| Mean switches / mean control (baseline) | 0.542 | **1.96** | 11.87 | 12.41 | 13.11 | 13.77 |
| Staff baseline (kit's model, trained on our matches) | 0.599 | 2.33 | 5.14 | 9.98 | 12.39 | 13.18 |
| **Starting model (TT2 Ridge models)** | **0.686** | 2.60 | **3.96** | **8.32** | **10.14** | **11.72** |

Control in percentage points. Ridge penalty chosen inside the training matches: Task 1 alpha 1000 (all 6 matches),
Task 2 alpha 100 (5 of 6). Match-by-match scores: `outputs/phase1/scores.json`.

## What it means for the next phases

- **Task 2:** the starting model beats every baseline in every band. Phase 3 (interpolation) starts from here.
- **Task 1:** on the official windows the Ridge only **matches persistence** on F1 (0.686 vs 0.685) and improves the
  switch count a little (2.60 vs 2.84). The target for Phase 2 is to beat persistence clearly. The Codabench
  leaderboard is consistent with this: two teams have exactly the same Task 1 scores (0.6556 / 2.19), most likely
  persistence, and our uploaded TT2 model (trained on the TT2 windows) scored below them (0.598).
- The Task 1 practice results of 9 Dec (TT2 windows) are not valid for these windows, as expected.
