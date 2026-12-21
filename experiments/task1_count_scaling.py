"""Official two-step variant, each match left out once (same C as evaluation.json): F1 and switch MAE by match when the
count is scaled, N = round(lam * k * tempo). lam = 1 is the official model. Run from the repository root."""
import json
import sys
from pathlib import Path

import numpy as np

sys.argv = ["x"]; sys.path.insert(0, "pipeline")
import train_two_step as T  # noqa: E402

e = json.loads(Path("outputs/two_step/evaluation.json").read_text())
v = T.VARIANTS["pca_role_load"]
y, M = T.D["task1_target"], T.MATCH
LAMS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]


def sw(a):
    return np.sum(np.diff(a, axis=1) != 0, axis=1)


res = {lam: np.zeros_like(y) for lam in LAMS}
for m in T.hs.MATCHES:
    tr, te = M != m, M == m
    w = T.fit_part_b(tr, T.fit_part_a(tr, v, e["pca_role_load"]["C_chosen"][m]))
    Q = T.ts.probabilities(T.design_rows(w, te), w)
    for lam in LAMS:
        w2 = dict(w); w2["tempo_k"] = lam * float(w["tempo_k"])
        N = np.array([T.ts.n_changes(t, w2) for t in T.TEMPO[te]])
        res[lam][te] = T.ts.frame_labels(T.ts.decode(Q, N), T.P0[te])
print("lam   pooled F1  MAE | F1 by match " + " ".join(f"{m[-2:]:>6s}" for m in T.hs.MATCHES) + " | mean")
for lam in LAMS:
    f = [T.hs.kit_scoring.macro_f1(y[M == m], res[lam][M == m]) for m in T.hs.MATCHES]
    print(f"{lam:4.2f}  {T.hs.kit_scoring.macro_f1(y, res[lam]):9.3f} {np.mean(np.abs(sw(y) - sw(res[lam]))):4.2f} |"
          f"             " + " ".join(f"{x:6.3f}" for x in f) + f" | {np.mean(f):.3f}")
