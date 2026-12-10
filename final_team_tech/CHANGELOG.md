# Changelog (final project)

One line per change: what changed, its effect on the scores (before → after), kept or not, why.

| Date | Plan step | Change | Effect | Kept? |
|---|---|---|---|---|
| 9 Dec | 1.4b | Models in NumPy (median filling + standardising, Ridge, L2 logistic) | Same as scikit-learn: Ridge max diff 1.7e-15, logistic 8.9e-08 | Yes: scikit-learn no longer used |
| 9 Dec | 1.1 | Converter: 6 DFL matches into the exact Codabench format (6 min) | 12 halves, 1839 windows for tasks 1–2 | Yes |
| 9 Dec | 1.2 | Check against the official public match J03WMX | All arrays, windows and targets identical (rounding ≤ 1e-7; effort40 ≤ 5e-5). Fixed: drop DFL "Delete" events; CalculatedFrame only for shots | Yes |
| 9 Dec | 1.3 | effort40: keep our TT2 effort for the starting model (identical to the kit in most windows; ours removes tracking jumps) | — | Yes; kit effort40 tested in Phase 4 |
| 9 Dec | 1.4–1.5 | Official window rule (every in-play spell ≥ 80 s, cutoff every 1 s, 40 s in play before and after); harness with the kit scoring | 1,839 windows; 2.84 switches per window | Yes |
| 9 Dec | 1.6a–b | Prefix test; training = Codabench (kit ingestion) | Both pass (0 of 442,000 labels differ) | Yes |
| 9 Dec | 1.6–1.7 | Baselines and starting model in the harness | Starting model 0.686 / 2.60 / 3.96 / 8.32 / 10.14 / 11.72; persistence 0.685 / 2.84 / 5.13 / 9.69 / 11.56 / 13.30 | Reference for Phases 2–4 |
| 10 Dec | Env | Conda environment `xgoats-codabench` = Python 3.11 + numpy 2.2.6 + PyYAML 6.0.3 (kit requirements); `xgoats-figures` for graphs | All of Phase 1 re-run inside it: same results (max diff 2.5e-14), tests pass | Yes: all code runs there |
| 10 Dec | Phase 2 A, B, C, E | Task 1 ideas in the harness (official windows) | Start 0.686 / 2.60; persistence 0.685 / 2.84; A 0.667 / 2.31; B 0.613 / 2.19; C 0.685 / 2.48 (MAE better 6/6); E = start | No clear gain; C at 0.5 candidate; next: D |
| 10 Dec | Phase 2 D / FE | Lagged block (D) and feature-engineering block (FE), 3 variables each | D: Ridge 0.688 / 2.57 (F1 better 6/6), C+D 0.686 / 2.46; FE: F1 worse in most matches | D kept as candidate; FE no |
| 10 Dec | Phase 3 A | Task 2 frame-level interpolation (block averages at the middle of each second, from the current control) | 0–10 s 3.96 → 3.94 (better 6/6); other bands equal or −0.001 | Yes (free) |
| 10 Dec | Phase 4 | Load analysis (hierarchical comparison + ablation, both tasks) | Task 1: load adds a little (switch MAE −0.06, 5/6); Task 2: model better WITHOUT load (0–40 s 8.53 → 8.39, 5/6) | Recorded; Task 2 "without load" = candidate |
| 10 Dec | Reference | Team Tech 2 code and results + 8 Dec Codabench version copied to `reference_tt2/` (frozen), tagged `tt2-reference` | — | Yes |
| 10 Dec | Phase 4 L1–L5 | 5 alternative load measures, both tasks | Task 1: none better than current load. Task 2: none better than no load over 0–40 s; L1 (last 10 s) better at 10–20 s in 6/6 but worse later; L2, L3 worse in 6/6 | Task 2 model: without load; Task 1 keeps effort40 |
| 10 Dec | Phase 3 | Task 2 ladder S0–S5 on Codabench windows (TT2 Table 6 format) | S4 best: 3.92 / 8.24 / 9.87 / 11.53 (0–40 s 8.39); S5 (+ load) 8.53 | Proposal: S4 + smooth output |
| 10 Dec | Code review | Fixes: Spearman average ranks; strict converter check (passes); closing speed uses the carrier's old position; wording (load not "buys"; preprocessing caveat; pressure-change limitation) | Model scores unchanged except FE block (still negative) | Yes |
| 10 Dec | Review: load on final T1 model | Direct logistic + lags, with vs without load | With 0.686 / 2.46; without 0.683 / 2.54; MAE better 6/6, F1 4/6 | Keep load (final Task 1 model) |
| 10 Dec | Phase 6 (release) | Final models fitted on all 6 matches (`harness/train_final.py`, `submission/final_weights.npz`); Codabench files rewritten; old weights removed from `submission/` (kept in `reference_tt2/`) | Tests (`harness/check_final.py`): training = Codabench (0 of 870,000 labels differ), future scrambled / match cut identical at 41 cutoffs, formats, repeatable, no memory: PASS. Kit evaluate (J03WMX, a training match): 0.678 / 2.88 / 3.9 / 7.7 / 8.3 / 8.6 | Ready to upload |
| 10 Dec | Sharing | `START_HERE.md` (one page for teammates), `run_final.py` (the one file to run: final models on the public match with the starting kit, 2 min), 3 graphs (`figures/`, made by `harness/make_figures.py` from the results pages) | No model change; `run_final.py` gives 0.678 / 2.88 / 3.92 / 7.66 / 8.31 / 8.63 (= kit evaluate) | For Mila to review before GitHub |
