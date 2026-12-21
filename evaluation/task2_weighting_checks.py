"""Task 2: effect of the tempo^4 training weights (leave-one-match-out). Runs after reconstruct_final_task2.py.
Usage, from the repository root:  python evaluation/task2_weighting_checks.py [OUT]"""
import sys, runpy, json
from pathlib import Path
g = runpy.run_path(str(Path(__file__).resolve().parent / "reconstruct_final_task2.py"), run_name="lib")
np = g["np"]; hs = g["hs"]; MATCH = g["MATCH"]; fit_all = g["fit_all"]; pipeline = g["pipeline"]; bands = g["bands"]
base_names = g["base_names"]; SETS = g["SETS"]; ids = g["ids"]; tt2 = g["tt2"]; C_NOW = g["C_NOW"]; table = g["table"]
fit_ridge_w = g["fit_ridge_w"]; T2 = g["T2"]; HOME = g["HOME"]
res = {}
def lomo(power, sets, stage):
    pred = np.zeros((len(ids), 1000))
    for m in hs.MATCHES:
        te = MATCH == m
        wf, _ = fit_all(~te, power, sets)
        for k in ("task2", "task2b", "task2c"):
            if k not in sets:
                wf.update({f"{k}_{x}": wf[f"task2_{x}"] for x in ("median", "mean", "scale", "coef", "intercept", "features")})
        pred[te] = pipeline(wf, te, stage, recentre=~te)
    b = bands(pred, np.ones(len(ids), bool)); return b, float(np.mean(b)), {m: float(np.mean(100 * np.abs(pred[MATCH == m] - HOME[MATCH == m]))) for m in hs.MATCHES}
for name, power, sets, stage in (("v4 recipe (one Ridge, base clues, no weights)", 0.0, {"task2": base_names}, "ridge"),
                                 ("final, no tempo weights", 0.0, SETS, "all"),
                                 ("final ridge only, no tempo weights", 0.0, SETS, "ridge"),
                                 ("v4 recipe + tempo^4", 4.0, {"task2": base_names}, "ridge")):
    b, mn, bm = lomo(power, sets, stage); res[name] = {"bands": b, "mean_0_40": mn, "by_match": bm}
    print(f"{name:48s}", [round(x, 2) for x in b], round(mn, 3), flush=True)
g["OUT"].mkdir(parents=True, exist_ok=True)
(g["OUT"] / "t2_checks.json").write_text(json.dumps(res, indent=1))
