"""
[TWO-STEP, 12 Dec] The two new inputs of the two-step Task 1 model for every official window of the 6 matches:
the tempo of the last 10 minutes (part B) and the ball carrier's role (part A); v4 (14 Dec): also the tempo of the last
5 minutes (Task 2, tempo_5min) and the momentum of the match (part A, two_step.momentum). Computed with
submission/two_step.py on
the kit's own prefix() (= exactly what predict() receives on Codabench), so training and Codabench use the same code.
Needs the converted matches (CODABENCH_DIR in paths.py) and outputs/windows/*.npz (window ids and p0).
Run from the repository root:  python pipeline/build_two_step_features.py      Output: outputs/windows_twostep/<match>.npz
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "submission"))
from paths import CODABENCH_DIR, KIT_DIR  # noqa: E402
import two_step as ts  # noqa: E402

_s = importlib.util.spec_from_file_location("history", KIT_DIR / "ingestion_program" / "history.py")
history = importlib.util.module_from_spec(_s); _s.loader.exec_module(history)
MATCHES = ["J03WMX", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
NAMES = ["tempo_10min"] + ts.ROLE + ["tempo_5min"] + ts.MOMENTUM
OUT = ROOT / "outputs" / "windows_twostep"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for m in sys.argv[1:] or MATCHES:
        w = np.load(ROOT / "outputs" / "windows" / f"{m}.npz")
        p0 = dict(zip(w["ids"], w["p0"]))
        man = json.loads((CODABENCH_DIR / m / "manifest.json").read_text())
        rows = {}
        for half in man["halves"]:
            with np.load(CODABENCH_DIR / m / f"{half}.npz", allow_pickle=False) as d:
                data = {k: d[k] for k in d.files}
            for win in [x for x in man["windows"]["task1"] if x["half"] == half]:
                tr = history.prefix(data, win["cutoff_index"])
                role = ts.carrier_role(tr, p0[win["id"]])
                mom = ts.momentum(tr, p0[win["id"]])
                rows[win["id"]] = ([ts.tempo(tr)] + [role[k] for k in ts.ROLE] + [ts.tempo(tr, ts.TEMPO5_FRAMES)] +
                                   [mom[k] for k in ts.MOMENTUM])
        X = np.array([rows[i] for i in w["ids"]], float)
        np.savez_compressed(OUT / f"{m}.npz", ids=w["ids"], names=np.array(NAMES), features=X)
        print(m, X.shape, "NaN per column:", np.isnan(X).sum(axis=0), flush=True)
