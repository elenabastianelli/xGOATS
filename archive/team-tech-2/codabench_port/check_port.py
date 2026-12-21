"""
Local check (not uploaded): does the NumPy port (submission/tt2_features.py) reproduce the features that
team_tech2_codabench.py (= team_tech2.py) computed for its 3,842 training windows? Uses the script's own functions to
build the per-half arrays, turns them into Codabench-style dictionaries (raw ball, as the server gives it), and
compares feature by feature and the final Task 1 / Task 2 predictions.
Needs the windows cached by team_tech2_codabench.py (run it first).

Run from the repository root:  python archive/team-tech-2/codabench_port/check_port.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "submission"))
import tt2_features as port   # noqa: E402

src = (ROOT / "team_tech2_codabench.py").read_text()
team = {"__file__": str(ROOT / "team_tech2_codabench.py"), "__name__": "team"}
exec(compile(src[:src.index("# %% load all windows")], "team_tech2_codabench.py", "exec"), team)
team["voronoi_home"] = lambda h, frames: np.full(len(frames), np.nan)     # not needed: features come from the cache

MATCHES = ["J03WMX", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
FEATS = ["p0", "time_since_switch", "switches_40s", "switches_120s", "poss_share_60s", "poss_share_300s", "ball_x",
         "ball_y_abs", "control_home_now", "control_P", "proximity_ratio", "pressure_carrier", "support_area",
         "ball_speed", "ball_free", "near_touchline", "near_goalline", "out_soon", "control_trend", "proj_change_2s",
         "proj_change_5s", "effort_P", "effort_D", "effort_home", "effort_away"]

rows = []
for m in MATCHES:
    W = pd.read_parquet(team["CACHE_DIR"] / f"tt2_windows_{m}.parquet")
    pos, roster, info = team["load_tracking"](m)
    side_of = roster.set_index("PersonId")["side"].to_dict()
    gk = set(roster.loc[roster["position"] == "TW", "PersonId"])
    for half in ("firstHalf", "secondHalf"):
        h = team["build_half"](pos, side_of, gk, half)
        p = pos[pos["GameSection"].astype(str) == half]
        b = p[p["TeamId"].astype(str) == "BALL"].sort_values("N").drop_duplicates("N")
        data = {"home": h["Home"]["xy"], "away": h["Away"]["xy"], "ball": b[["X", "Y"]].to_numpy(float),
                "possession": h["possession"], "active": h["active"]}
        for _, w in W[W["half"] == half].iterrows():
            c = int(w["frame"])
            f = port.cutoff_features({k: v[:c + 1] for k, v in data.items()})
            rows.append({"match": m, "half": half, "frame": c, **{f"team_{k}": w[k] for k in FEATS},
                         **{f"port_{k}": f[k] for k in FEATS},
                         "attack_team": h["Home" if w["p0"] == 1 else "Away"]["attack"],
                         "attack_port": port.attack_sign(data["home" if w["p0"] == 1 else "away"][:c + 1],
                                                        data["away" if w["p0"] == 1 else "home"][:c + 1])})
        print(m, half, "done", flush=True)

R = pd.DataFrame(rows)
R.to_parquet(team["OUT_DIR"] / "check_port_features.parquet")
print(f"\n{len(R)} windows compared (team: 3,842)")
print(f"attacking direction identical: {np.mean(R.attack_team == R.attack_port):.4%}")
out = []
for k in FEATS:
    a, b = R[f"team_{k}"].to_numpy(float), R[f"port_{k}"].to_numpy(float)
    both = np.isfinite(a) & np.isfinite(b)
    d = np.abs(a - b)[both]
    out.append({"feature": k, "same NaN pattern": float(np.mean(np.isfinite(a) == np.isfinite(b))),
                "max |diff|": d.max() if len(d) else np.nan, "share |diff| > 1e-6": float(np.mean(d > 1e-6)),
                "team sd": np.nanstd(a)})
print(pd.DataFrame(out).to_string(index=False))

# effect on the final predictions
w = dict(np.load(ROOT / "submission" / "tt2_weights.npz"))
centre = dict(zip(w["task2_centre_names"].tolist(), w["task2_centre_values"].tolist()))
d1, d2, flips = [], [], 0
for _, r in R.iterrows():
    ft = {k: r[f"team_{k}"] for k in FEATS}; fp = {k: r[f"port_{k}"] for k in FEATS}
    for f_ in (ft, fp):
        f_["on_ball"] = "Home" if f_["p0"] == 1 else "Away"
    s_t, s_p = port.ridge_predict(w, "task1", ft), port.ridge_predict(w, "task1", fp)
    d1.append(np.abs(s_t - s_p).max()); flips += int(np.sum((s_t >= 0.5) != (s_p >= 0.5)))
    d2.append(np.abs(port.ridge_predict(w, "task2", port.task2_row(ft, centre))
                     - port.ridge_predict(w, "task2", port.task2_row(fp, centre))).max())
print(f"\nTask 1: max |share difference| {max(d1):.6f}; seconds whose label flips: {flips} of {40 * len(R)}")
print(f"Task 2: max |control difference| {100 * max(d2):.4f} percentage points")
