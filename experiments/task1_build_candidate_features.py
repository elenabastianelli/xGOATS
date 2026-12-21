"""
[TESTS, 12 Dec] Build the variables of submission/phase8_features.py for every official window of the 6 matches,
with the kit's own prefix() (= exactly what predict() receives). Needs the converted matches (converter/,
CODABENCH_DIR in paths.py) and outputs/windows/*.npz.
Run from the repository root:  python experiments/task1_build_candidate_features.py      Output: outputs/windows_phase8/<match>.npz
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
import phase8_features as p8  # noqa: E402

_s = importlib.util.spec_from_file_location("history", KIT_DIR / "ingestion_program" / "history.py")
history = importlib.util.module_from_spec(_s); _s.loader.exec_module(history)
MATCHES = ["J03WMX", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
OUT = ROOT / "outputs" / "windows_phase8"; OUT.mkdir(parents=True, exist_ok=True)
for m in sys.argv[1:] or MATCHES:
    t0 = time.time()
    w = np.load(ROOT / "outputs" / "windows" / f"{m}.npz")
    p0 = {i: int(p) for i, p in zip(w["ids"], w["p0"])}
    man = json.loads((CODABENCH_DIR / m / "manifest.json").read_text())
    rows = {}
    for half in man["halves"]:
        with np.load(CODABENCH_DIR / m / f"{half}.npz", allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
        for win in [x for x in man["windows"]["task1"] if x["half"] == half]:
            tr = history.prefix(data, win["cutoff_index"])
            f = p8.phase8_features(tr, p0[win["id"]]); f.update(p8.phase8_features2(tr, p0[win["id"]]))
            rows[win["id"]] = [f[n] for n in p8.NAMES + p8.NAMES2]
    X = np.array([rows[i] for i in w["ids"]], dtype=float)            # same order as outputs/windows
    np.savez_compressed(OUT / f"{m}.npz", ids=w["ids"], names=np.array(p8.NAMES + p8.NAMES2), features=X)
    print(f"{m}: {len(X)} windows, {time.time() - t0:.0f} s; missing share by variable "
          + " ".join(f"{n}={np.isnan(X[:, k]).mean():.2f}" for k, n in enumerate(p8.NAMES + p8.NAMES2)), flush=True)
