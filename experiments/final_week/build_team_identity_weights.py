"""Day 3 + team columns: final weights on all 6 matches for the zip, harness predictions for the kit check.
Teams are identified by player codes (home_ids / away_ids of the input), labelled by club code.
Usage: python build_team_identity_weights.py FTT KIT OUTDIR [DATA]  (DATA: the converted matches, default paths.CODABENCH_DIR)"""
import sys
from pathlib import Path
import numpy as np
FTT, KIT, OUTDIR = (Path(a) for a in sys.argv[1:4])
DATA_ARG = sys.argv[4] if len(sys.argv) > 4 else None
sys.argv = sys.argv[:4]
sys.path[:0] = [str(Path(__file__).parent), str(FTT / "pipeline"), str(FTT / "submission"), str(KIT / "scoring_program")]
import weighting_variants as dv  # noqa
from paths import CODABENCH_DIR  # noqa
DATA6 = Path(DATA_ARG) if DATA_ARG else CODABENCH_DIR
tt = dv.tt
CLUBS = {"J03WMX": ("DFL-CLU-000008", "DFL-CLU-00000G"), "J03WOH": ("DFL-CLU-00000P", "DFL-CLU-000011"),
         "J03WOY": ("DFL-CLU-00000P", "DFL-CLU-00000Q"), "J03WPY": ("DFL-CLU-00000P", "DFL-CLU-000005"),
         "J03WQQ": ("DFL-CLU-00000P", "DFL-CLU-00000H"), "J03WR9": ("DFL-CLU-00000P", "DFL-CLU-00000I")}
CODES = sorted({c for pair in CLUBS.values() for c in pair})
players = {}
for m, (home, away) in CLUBS.items():
    for h in ("firstHalf", "secondHalf"):
        z = np.load(DATA6 / m / f"{h}.npz")
        for side, club in (("home_ids", home), ("away_ids", away)):
            for p in z[side]:
                assert players.setdefault(str(p), club) == club, p
n = len(tt.MATCH)
X = np.zeros((n, len(CODES)))
for i, (m, p0) in enumerate(zip(tt.MATCH, tt.P0)):
    home, away = CLUBS[str(m)]
    on, off = (home, away) if p0 == 1 else (away, home)
    X[i, CODES.index(on)], X[i, CODES.index(off)] = 1.0, -1.0
_design = tt.design_rows
tt.design_rows = lambda w, rows: np.column_stack([_design(w, rows), X[rows]])
ALL = np.ones(n, bool)
w = dv.fit(ALL)
pc = sorted(players)
w["team_codes"] = np.array(CODES)
w["team_player_codes"] = np.array(pc)
w["team_player_index"] = np.array([CODES.index(players[p]) for p in pc])
w["team_min_players"] = 4
w["variant"] = "pca_role_noload_plus_team"
OUTDIR.mkdir(parents=True, exist_ok=True)
np.savez(OUTDIR / "task1_two_step.npz", **w)
np.save(OUTDIR / "harness_predictions.npy", dv.predict(w, ALL))
print("teams", len(CODES), "players", len(pc), "coef", w["coef"].shape)
