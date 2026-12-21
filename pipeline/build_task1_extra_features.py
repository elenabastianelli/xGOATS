"""
[TASK 1 FEATURES, 11 Dec] Build the new Task 1 variables (submission/t1_extra_features.py) for every official window
of the 6 matches, with the kit's own prefix() (= exactly what predict() receives). Needs the converted matches
(converter/, CODABENCH_DIR in paths.py) and outputs/windows/*.npz (p0 and time since the last switch).
Run from the repository root:  python pipeline/build_task1_extra_features.py      Output: outputs/windows_t1extra/<match>.npz
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "submission"))
from paths import CODABENCH_DIR, KIT_DIR  # noqa: E402
import t1_extra_features as tx  # noqa: E402

_s = importlib.util.spec_from_file_location("history", KIT_DIR / "ingestion_program" / "history.py")
history = importlib.util.module_from_spec(_s); _s.loader.exec_module(history)
MATCHES = ["J03WMX", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
OUT = ROOT / "outputs" / "windows_t1extra"; OUT.mkdir(parents=True, exist_ok=True)
only = sys.argv[1:] or MATCHES
for m in only:
    t0 = time.time()
    w = np.load(ROOT / "outputs" / "windows" / f"{m}.npz")
    names = list(w["feature_names"]); tss = w["features"][:, names.index("time_since_switch")]
    info = {i: (int(p), float(s)) for i, p, s in zip(w["ids"], w["p0"], tss)}
    man = json.loads((CODABENCH_DIR / m / "manifest.json").read_text())
    ids, rows = [], []
    for half in man["halves"]:
        with np.load(CODABENCH_DIR / m / f"{half}.npz", allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
        for win in [x for x in man["windows"]["task1"] if x["half"] == half]:
            tr = history.prefix(data, win["cutoff_index"])
            p0, ts = info[win["id"]]
            assert int(tr["possession"][-1]) == p0 or int(tr["possession"][-1]) == 0
            f = tx.extra_features(tr, p0, ts)
            ids.append(win["id"]); rows.append([f[n] for n in tx.NAMES])
    order = {i: k for k, i in enumerate(ids)}
    X = np.array([rows[order[i]] for i in w["ids"]], dtype=float)       # same order as outputs/windows
    np.savez_compressed(OUT / f"{m}.npz", ids=w["ids"], names=np.array(tx.NAMES), features=X)
    print(f"{m}: {len(X)} windows, {time.time() - t0:.0f} s; missing share {np.isnan(X).mean():.3f}", flush=True)
