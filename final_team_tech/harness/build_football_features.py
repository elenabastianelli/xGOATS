"""
[TASK 1, 13 Dec, Elena's list] Elena's football variables (submission/t1_football_features.py) for every official
window of the 6 matches, computed on the kit's own prefix() (= exactly what predict() receives on Codabench).
Needs the converted matches (CODABENCH_DIR in paths.py) and outputs/windows/*.npz (window ids and p0).
Run from final_team_tech/:  python harness/build_football_features.py      Output: outputs/windows_football/<match>.npz (features = NAMES, features2 = NAMES2)
"""
import importlib.util
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "submission"))
from paths import CODABENCH_DIR, KIT_DIR  # noqa: E402
import t1_football_features as ff  # noqa: E402

_s = importlib.util.spec_from_file_location("history", KIT_DIR / "ingestion_program" / "history.py")
history = importlib.util.module_from_spec(_s); _s.loader.exec_module(history)
MATCHES = ["J03WMX", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
OUT = ROOT / "outputs" / "windows_football"


def build(m):
    w = np.load(ROOT / "outputs" / "windows" / f"{m}.npz")
    p0 = dict(zip(w["ids"], w["p0"]))
    man = json.loads((CODABENCH_DIR / m / "manifest.json").read_text())
    rows = {}
    for half in man["halves"]:
        with np.load(CODABENCH_DIR / m / f"{half}.npz", allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
        for win in [x for x in man["windows"]["task1"] if x["half"] == half]:
            tr = history.prefix(data, win["cutoff_index"])
            f = ff.football_features(tr, int(p0[win["id"]]))
            f.update(ff.more_features(tr, int(p0[win["id"]])))
            rows[win["id"]] = [f[k] for k in ff.NAMES + ff.NAMES2]
    X = np.array([rows[i] for i in w["ids"]], float)
    n1 = len(ff.NAMES)
    np.savez_compressed(OUT / f"{m}.npz", ids=w["ids"], names=np.array(ff.NAMES), features=X[:, :n1],
                        names2=np.array(ff.NAMES2), features2=X[:, n1:])
    return m, X.shape, np.isnan(X).sum(axis=0)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(6) as pool:
        for m, shape, nan in pool.map(build, sys.argv[1:] or MATCHES):
            print(m, shape, "NaN per column:", dict((n, int(k)) for n, k in zip(ff.NAMES + ff.NAMES2, nan) if k), flush=True)
