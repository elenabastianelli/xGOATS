"""
Project plan, phase 1.5 (part 1): the window table of the harness.

For each converted match (data_codabench/<match>) and each official window of tasks 1 and 2:
  1. the match is cut at the cutoff with the kit's prefix()  (= exactly what predict() receives on Codabench);
  2. the variables are computed with submission/tt2_features.py  (= the same code that runs on Codabench);
  3. variables, window ids, the official targets, the exact control at the cutoff and the kit's staff-baseline
     variables (starting_kit_v2/submission/features.py) are saved in outputs/windows/<match>.npz.
NumPy only (+ the kit's own files). Run from the repository root:  python pipeline/build_windows.py [MATCH ...]
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paths import CODABENCH_DIR, KIT_DIR as KIT  # noqa: E402  (folders outside git: see paths.py)
sys.path.insert(0, str(ROOT / "submission"))
sys.path.insert(0, str(KIT / "ingestion_program"))
import tt2_features  # noqa: E402
from history import prefix  # noqa: E402
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("kit_features", KIT / "submission" / "features.py")
kit_features = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(kit_features)

DATA = CODABENCH_DIR
OUT = ROOT / "outputs" / "windows"
MATCHES = ["J03WMX", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
FEATS = ["time_since_switch", "switches_40s", "switches_120s", "poss_share_60s", "poss_share_300s", "ball_x",
         "ball_y_abs", "control_home_now", "control_P", "proximity_ratio", "pressure_carrier", "support_area",
         "ball_speed", "ball_free", "near_touchline", "near_goalline", "out_soon", "control_trend", "proj_change_2s",
         "proj_change_5s", "effort_P", "effort_D", "effort_home", "effort_away"]
EXTRA = ["pressure_change_3s", "ball_progress_3s", "control_change_3s", "opponent_closing_speed",
         "numerical_superiority_10m"]


def build(match):
    man = json.loads((DATA / match / "manifest.json").read_text())
    rows, ids, halves, p0, y1, y2, c_now, staff, extra = [], [], [], [], [], [], [], [], []
    for half in man["halves"]:
        with np.load(DATA / match / f"{half}.npz", allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
        ws = [w for w in man["windows"]["task1"] if w["half"] == half]
        r1 = np.load(DATA / match / "reference" / f"task1_{half}.npz")
        r2 = np.load(DATA / match / "reference" / f"task2_{half}.npz")
        assert list(r1["sample_ids"]) == [w["id"] for w in ws] == list(r2["sample_ids"])
        for w in ws:
            tr = prefix(data, w["cutoff_index"])
            f = tt2_features.cutoff_features(tr)
            rows.append([f[k] for k in FEATS]); p0.append(f["p0"])
            c_now.append(tr["control"][-1, 0])                      # exact control at the cutoff
            staff.append(kit_features.feature_vector(tr))          # the kit's staff-baseline variables
            e = {**tt2_features.lagged_features(f, tr), **tt2_features.closing_and_superiority(tr, f)}
            extra.append([e[k] for k in EXTRA])                    # Task 1 blocks D and feature engineering
        ids += [w["id"] for w in ws]; halves += [half] * len(ws)
        y1.append(r1["target"]); y2.append(r2["target"][:, :, 0])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{match}.npz", features=np.array(rows, dtype=float), feature_names=np.array(FEATS),
                        ids=np.array(ids), half=np.array(halves), p0=np.array(p0, dtype=np.int8),
                        task1_target=np.concatenate(y1), task2_target=np.concatenate(y2),
                        control_at_cutoff=np.array(c_now), staff_features=np.array(staff),
                        extra_features=np.array(extra, dtype=float), extra_names=np.array(EXTRA))
    return f"{match}: {len(ids)} windows"


if __name__ == "__main__":
    todo = sys.argv[1:] or MATCHES
    with Pool(min(len(todo), 6)) as pool:
        for msg in pool.imap_unordered(build, todo):
            print(msg, flush=True)
