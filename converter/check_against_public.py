"""
Project plan, phase 1.2: compare our converted J03WMX (data_codabench/J03WMX) with the official public data.

For every array of both halves: same shape, same blank (NaN) pattern, largest difference (numbers) or number of
different entries (text). Then the windows (manifest) and the reference targets of tasks 1 and 2.
Run from the repository root:  python converter/check_against_public.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paths import CODABENCH_DIR, PUBLIC_DIR  # noqa: E402  (folders outside git: see paths.py)
OURS = CODABENCH_DIR / "J03WMX"
OFFICIAL = PUBLIC_DIR

rows = []
PROBLEMS = []                     # [review fix 10 Dec] any unexpected difference makes the check fail loudly
for half in ("firstHalf", "secondHalf"):
    a, b = np.load(OURS / f"{half}.npz"), np.load(OFFICIAL / f"{half}.npz")
    for k in b.files:
        if k not in a.files:
            PROBLEMS.append(f"{half} {k}: missing"); rows.append((half, k, "MISSING", "", "")); continue
        x, y = a[k], b[k]
        if x.shape != y.shape:
            PROBLEMS.append(f"{half} {k}: shape {x.shape} vs {y.shape}"); rows.append((half, k, f"shape {x.shape} vs {y.shape}", "", "")); continue
        if k == "control":
            # ours is computed only inside in-play spells >= 80 s. [review fix 10 Dec] The frames that matter are
            # those every task 1 / task 2 window reads: 40 s of history and 40 s of target around each cutoff.
            man = json.loads((OFFICIAL / "manifest.json").read_text())
            needed = np.zeros(len(y), bool)
            for w in man["windows"]["task1"]:
                if w["half"] == half:
                    c = w["cutoff_index"]; needed[max(c - 999, 0):c + 1001] = True
            ours_ok, off_ok = np.isfinite(x[:, 0]), np.isfinite(y[:, 0])
            missing = int((needed & off_ok & ~ours_ok).sum())       # official has a value, ours does not
            extra = int((needed & ours_ok & ~off_ok).sum())         # ours has a value, official does not
            both = ours_ok & off_ok
            diff = float(np.abs(x - y)[both].max())
            PROBLEMS.extend([f"{half} control: {missing} needed frames blank in ours"] if missing else [])
            PROBLEMS.extend([f"{half} control: {extra} needed frames blank in official only"] if extra else [])
            PROBLEMS.extend([f"{half} control: max |diff| {diff:.3g}"] if diff > 1e-9 else [])
            rows.append((half, k, "ok" if not (missing or extra) else "PROBLEM",
                         f"needed frames: {int(needed.sum())}",
                         f"max |diff| {diff:.3g}; needed frames blank in ours: {missing}; blank only in official: {extra}"))
            continue
        if y.dtype.kind in "fc":
            same_nan = bool((np.isnan(x) == np.isnan(y)).all())
            both = np.isfinite(x) & np.isfinite(y)
            diff = float(np.abs(x - y)[both].max()) if both.any() else 0.0
            tol = 1e-4 if "effort40" in k else 1e-6          # effort40: sum of 1,000 terms (rounding)
            if not same_nan or diff > tol:
                PROBLEMS.append(f"{half} {k}: same NaN pattern {same_nan}, max |diff| {diff:.3g}")
            rows.append((half, k, "ok" if same_nan and diff <= tol else "PROBLEM", f"same NaN pattern: {same_nan}", f"max |diff| {diff:.3g}"))
        else:
            n = int((x != y).sum())
            PROBLEMS.extend([f"{half} {k}: {n} different entries"] if n else [])
            rows.append((half, k, "ok" if n == 0 else "PROBLEM", "", f"different entries: {n}"))
for r in rows:
    print(f"{r[0]:10s} {r[1]:24s} {r[2]:10s} {r[3]:26s} {r[4]}")

mo, mb = json.loads((OURS / "manifest.json").read_text()), json.loads((OFFICIAL / "manifest.json").read_text())
for task in ("task1", "task2"):          # Task 3: official baseline, the converter writes no Task 3 windows
    same = mo["windows"].get(task) == mb["windows"][task]
    print(f"windows {task}: ours {len(mo['windows'].get(task, []))}, official {len(mb['windows'][task])}, identical: {same}")
    PROBLEMS.extend([f"windows {task} differ"] if not same else [])
    for half in ("firstHalf", "secondHalf"):
        a = np.load(OURS / "reference" / f"{task}_{half}.npz")
        b = np.load(OFFICIAL / "reference" / f"{task}_{half}.npz")
        ids = bool((a["sample_ids"] == b["sample_ids"]).all()) if a["sample_ids"].shape == b["sample_ids"].shape else False
        if a["target"].shape == b["target"].shape:
            ta, tb = a["target"].astype(float), b["target"].astype(float)
            same_nan = bool((np.isnan(ta) == np.isnan(tb)).all())
            d = float(np.nanmax(np.abs(ta - tb))) if ta.size else 0.0
            print(f"   targets {task} {half}: same ids {ids}, same NaN pattern {same_nan}, max |diff| {d:.3g}")
            if not ids or not same_nan or d > 1e-9:
                PROBLEMS.append(f"targets {task} {half}: ids {ids}, NaN pattern {same_nan}, max |diff| {d:.3g}")
        else:
            print(f"   targets {task} {half}: shape {a['target'].shape} vs {b['target'].shape}")
            PROBLEMS.append(f"targets {task} {half}: shape {a['target'].shape} vs {b['target'].shape}")


if PROBLEMS:
    print("\nCHECK FAILED:"); [print("  -", p) for p in PROBLEMS]; raise SystemExit(1)
print("\nCHECK PASSED: our converted J03WMX equals the official public data (control: every frame the windows read)")
