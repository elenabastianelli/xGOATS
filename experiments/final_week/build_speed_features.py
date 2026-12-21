"""Speed clues (t1_speed_features.py) for every window of the 6 matches, with the same function as at forecast time.
Usage (from the repository root): python experiments/final_week/build_speed_features.py . experiments/final_week outputs/final_week/speed.npz"""
import json, sys
from pathlib import Path
import numpy as np
FTT, CODE, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path[:0] = [str(CODE), str(FTT / "submission"), str(FTT / "pipeline")]
import train_two_step as tt  # noqa
from paths import CODABENCH_DIR  # noqa
from t1_speed_features import SPEED_NAMES, speed_features  # noqa
ids = [str(i) for i in tt.D["ids"]]; pos = {i: k for k, i in enumerate(ids)}
X = np.full((len(ids), len(SPEED_NAMES)), np.nan)
for m in sorted(set(tt.MATCH)):
    man = json.loads((CODABENCH_DIR / m / "manifest.json").read_text())
    for h in man["halves"]:
        with np.load(CODABENCH_DIR / m / f"{h}.npz") as z:
            Z = {k: z[k] for k in z.files}
        for w in man["windows"]["task1"]:
            if w["half"] != h or w["id"] not in pos:
                continue
            e = w["cutoff_index"] + 1
            tr = {k: (v[:e] if v.ndim > 0 else v) for k, v in Z.items()}
            k = pos[w["id"]]
            o = speed_features(tr, int(tt.P0[k]))
            X[k] = [o[n] for n in SPEED_NAMES]
np.savez(OUT, X=X, names=np.array(SPEED_NAMES), ids=np.array(ids))
print("NaN per column:", np.isnan(X).sum(0), "| medians:", np.round(np.nanmedian(X, 0), 2))
print("corr matrix:\n", np.round(np.corrcoef(np.nan_to_num(X, nan=0).T), 2))
