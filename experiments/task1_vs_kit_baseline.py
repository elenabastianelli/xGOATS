"""The kit's baseline AS SHIPPED (trained on J03WMX first half) on each of the 6 matches, with the kit's ingestion;
compared with our official two-step model (each match left out once) and persistence. Run from the repository root."""
import json
import sys
from pathlib import Path

import numpy as np

sys.argv = ["x"]; sys.path.insert(0, "pipeline")
import task1_make_variant_packages as mk  # noqa: E402
import train_two_step as T  # noqa: E402

S = Path("outputs/shipped_baseline")
MS = T.hs.MATCHES
y, M, p0 = T.D["task1_target"], T.MATCH, T.P0
e = json.loads(Path("outputs/two_step/evaluation.json").read_text())


def sw(a):
    return np.sum(np.diff(a, axis=1) != 0, axis=1)


lab = np.zeros_like(y)
out = {}
for m in MS:
    inp = mk.holdout_input(m)
    mk.run_kit(mk.KIT_DIR / "submission", inp, S / m)
    man = json.loads((inp / "manifest.json").read_text())
    lab[M == m] = np.concatenate([np.load(S / m / "predictions" / f"task1_{h}.npz")["prediction"] for h in man["halves"]])
pers = np.repeat(p0[:, None], 1000, axis=1)
print(f"{'match':8s} {'kit F1':>7s} {'kit MAE':>7s} {'kit chg':>7s} | {'ours F1':>7s} {'ours MAE':>8s} | {'persist F1':>10s} {'real chg':>8s}")
for m in MS:
    r = M == m
    f = T.hs.kit_scoring.macro_f1(y[r], lab[r]); mae = float(np.mean(np.abs(sw(y[r]) - sw(lab[r]))))
    o = e["pca_role_load"]["by_match"][m]
    out[m] = {"kit_f1": f, "kit_mae": mae, "ours_f1": o["f1"], "ours_mae": o["switch_mae"],
              "persist_f1": T.hs.kit_scoring.macro_f1(y[r], pers[r])}
    print(f"{m:8s} {f:7.3f} {mae:7.2f} {sw(lab[r]).mean():7.2f} | {o['f1']:7.3f} {o['switch_mae']:8.2f} | "
          f"{out[m]['persist_f1']:10.3f} {sw(y[r]).mean():8.2f}" + ("   <- kit trained here" if m == "J03WMX" else ""))
r = M != "J03WMX"
print("5 matches without J03WMX, pooled: kit F1 %.3f MAE %.2f" % (T.hs.kit_scoring.macro_f1(y[r], lab[r]),
                                                                 np.mean(np.abs(sw(y[r]) - sw(lab[r])))))
for k in ("kit_f1", "ours_f1", "persist_f1"):
    print(k, "mean of the 5 matches without J03WMX:", round(float(np.mean([out[m][k] for m in MS if m != "J03WMX"])), 3))
(S / "by_match.json").write_text(json.dumps(out, indent=1))
