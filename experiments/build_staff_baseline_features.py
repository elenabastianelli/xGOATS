"""
[TESTS, 12 Dec] The staff baseline's 44 variables (starting kit, submission/features.py feature_vector) for every
official window, from the kit's own prefix() (= what predict() receives).
Run from the repository root:  python experiments/build_staff_baseline_features.py      Output: outputs/windows_staff/<match>.npz
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paths import CODABENCH_DIR, KIT_DIR  # noqa: E402


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


history = load("history", KIT_DIR / "ingestion_program" / "history.py")
kit_features = load("kit_features", KIT_DIR / "submission" / "features.py")
MATCHES = ["J03WMX", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
OUT = ROOT / "outputs" / "windows_staff"; OUT.mkdir(parents=True, exist_ok=True)
for m in MATCHES:
    ids = np.load(ROOT / "outputs" / "windows" / f"{m}.npz")["ids"]
    man = json.loads((CODABENCH_DIR / m / "manifest.json").read_text())
    rows = {}
    for half in man["halves"]:
        with np.load(CODABENCH_DIR / m / f"{half}.npz", allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
        for win in [x for x in man["windows"]["task1"] if x["half"] == half]:
            rows[win["id"]] = kit_features.feature_vector(history.prefix(data, win["cutoff_index"]))
    X = np.array([rows[i] for i in ids], dtype=float)
    np.savez_compressed(OUT / f"{m}.npz", ids=ids, features=X)
    print(m, X.shape, flush=True)
