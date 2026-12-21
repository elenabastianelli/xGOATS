"""Team identity test (19 Dec) on the final-day Task 1 model: extra columns appended to the design of part A.
T = one column per team, +1 when that team has the ball at the cutoff, -1 when it defends, 0 when it does not play.
info = home team on the ball (+1/-1). Leave one match out on our 6 matches, weights and decoding as in the 18 Dec model.
Usage: python team_identity.py FTT KIT OUTDIR  (OUTDIR is not written to)"""
import sys
from pathlib import Path
import numpy as np
FTT, KIT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(Path(__file__).parent), str(FTT / "pipeline"), str(FTT / "submission"), str(KIT / "scoring_program")]
import weighting_variants as dv  # noqa
tt = dv.tt
TEAMS = {"J03WMX": ("Koln", "Bayern"), "J03WOH": ("Dusseldorf", "Regensburg"), "J03WOY": ("Dusseldorf", "Rostock"),
         "J03WPY": ("Dusseldorf", "Nurnberg"), "J03WQQ": ("Dusseldorf", "St Pauli"), "J03WR9": ("Dusseldorf", "Kaiserslautern")}
NAMES = sorted({t for pair in TEAMS.values() for t in pair})
n = len(tt.MATCH)
TEAMX = np.zeros((n, len(NAMES)))
for i, (m, p0) in enumerate(zip(tt.MATCH, tt.P0)):
    home, away = TEAMS[str(m)]
    on, off = (home, away) if p0 == 1 else (away, home)
    TEAMX[i, NAMES.index(on)], TEAMX[i, NAMES.index(off)] = 1.0, -1.0
HOMEX = np.where(tt.P0 == 1, 1.0, -1.0)[:, None]
EXTRA = {"18 Dec model": None, "T: teams (7 columns)": TEAMX, "T2: Dusseldorf only": TEAMX[:, [NAMES.index("Dusseldorf")]],
         "info: home team on the ball": HOMEX}
_design = tt.design_rows
CUR = {"x": None}

def design_rows(w, rows):
    Z = _design(w, rows)
    return Z if CUR["x"] is None else np.column_stack([Z, CUR["x"][rows]])

tt.design_rows = design_rows

if __name__ == "__main__":
    for m in dv.MATCHES:
        r = tt.MATCH == m
        print(f"{m} {TEAMS[m][0]:>10s} - {TEAMS[m][1]:<14s} windows {r.sum():3d}  changes per window {tt.NSW[r].mean():.2f}  "
              f"home team on the ball at the cutoff {np.mean(tt.P0[r] == 1):.0%}")
    res = {}
    for name, x in EXTRA.items():
        CUR["x"] = x
        res[name] = {m: dv.scores(dv.Y[tt.MATCH == m], dv.predict(dv.fit(tt.MATCH != m), tt.MATCH == m)) for m in dv.MATCHES}
        if x is not None:
            w = dv.fit(np.ones(n, bool)); k = x.shape[1]
            print(f"{name}: coefficients of the team column(s) at seconds 1, 10, 20, 40 (all six matches)")
            labels = NAMES if k == len(NAMES) else (["Dusseldorf"] if "Dussel" in name else ["home"])
            for j, lab in enumerate(labels):
                c = w["coef"][:, -k + j]
                print(f"   {lab:15s} " + " ".join(f"{c[b]:+.3f}" for b in (0, 9, 19, 39)))
    CUR["x"] = None
    b = res["18 Dec model"]
    print(f"\n{'version':36s} mean F1  better/6  swMAE   per match ({' '.join(dv.MATCHES)})")
    for name, per in res.items():
        f1 = np.array([per[m][0] for m in dv.MATCHES]); mae = np.array([per[m][1] for m in dv.MATCHES])
        bb = np.array([b[m][0] for m in dv.MATCHES])
        print(f"{name:36s} {f1.mean():.4f}   {int((f1 > bb).sum())}/6    {mae.mean():.3f}   " + " ".join(f"{v:.4f}" for v in f1))
