"""
Team Tech 2, possession task: paths and parameters.

Every modelling choice that the team still has to confirm is a parameter in this file, with a note on where
the value comes from. Change values here, not inside the code.

Paths can be overridden with environment variables (useful on Colab or on another computer):
    TT2_DATA_DIR   folder with the six DFL matches (XML files)
    TT2_CACHE_DIR  folder for the parquet cache (the same folder as the Team Tech 1 script, so its cache is reused)
    TT2_OUT_DIR    folder for the figures and tables of these scripts
    TT2_QUICK=1    quick first run on one match only (sanity checks, no leave-one-match-out)
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent                      # repository root (the folder that contains tt2/)
DATA_DIR = Path(os.environ.get("TT2_DATA_DIR", ROOT.parent / "Bundesliga-6games-full-project-data"))
CACHE_DIR = Path(os.environ.get("TT2_CACHE_DIR", ROOT / "cache"))
OUT_DIR = Path(os.environ.get("TT2_OUT_DIR", ROOT / "outputs" / "tt2"))

# ---------------------------------------------------------------- matches
MATCHES = ["J03WMX", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
QUICK = os.environ.get("TT2_QUICK", "0") == "1"
QUICK_MATCH = "J03WPY"                                              # match used by the quick run
MATCHES_RUN = [QUICK_MATCH] if QUICK else MATCHES
OUT_OF_DISTRIBUTION = "J03WMX"                                      # Köln–Bayern (1. Bundesliga): also reported on its own

# ---------------------------------------------------------------- pitch and time
FPS = 25
DT = 1 / FPS
HALVES = ("firstHalf", "secondHalf")
HALF_L, HALF_W = 52.5, 34.0                                         # tracking origin at the centre spot (m)
GOAL_HALF_WIDTH = 3.66                                              # goal posts at y = ±3.66 m
RESTARTS = ["OpenPlay", "ThrowIn", "FreeKick", "CornerKick", "GoalKick", "KickOff"]   # wrapper of a Play event

# ---------------------------------------------------------------- tracking cleaning (thresholds of Team Tech 1)
PLAYER_MAX_SPEED = 12.5          # m/s: a faster one-frame step of a player is a tracking jump (TT1 V_MAX)
BALL_MAX_SPEED = 50.0            # m/s: a faster one-frame step of the ball is a jump (TT1 check 12)
BALL_DEAD_NEAR = 3               # frames: a ball jump with the ball dead within ±3 frames is a restart, not an error
BALL_SPIKE_MAX = 25              # PROPOSAL: frames between two live-play jumps closer than this (1 s) are removed
BALL_INTERP_MAX = 25             # PROPOSAL: ball gaps up to 1 s are filled by linear interpolation
SG_WINDOW, SG_ORDER = 13, 2      # Savitzky–Golay velocity, as in Team Tech 1 (13 frames = 0.52 s)

# ---------------------------------------------------------------- physical load
EFFORT_FRAMES = 1000             # effort40 = sum of |a| dt over the last 1,000 frames (course definition,
                                 # adapted from Mortensen & Bornn 2020)
HIGH_SPEED = 5.7                 # m/s: "very high speed" band (Mortensen & Bornn 2020, from Dwyer & Gabbett 2012)
HIGH_ACC = 2.77                  # m/s²: highest acceleration band (Mortensen & Bornn 2020, from Johnston et al. 2014)

# ---------------------------------------------------------------- pass events
KICK_SEARCH = 25                 # ± frames around the event time searched for the kick (event clock vs tracking
                                 # differs by up to ~1.6 s at kick-off, TT1 check 13)
KICK_BALL_DIST = 3.0             # m: the passer must be this close to the ball at the kick frame

# ---------------------------------------------------------------- intended receiver (simplified Anzer & Bauer 2022)
RECEIVER_FRAMES = 10             # frames after the kick used for the initial ball velocity (0.4 s, A&B Sect. 3.1)
BALL_REACH_HEIGHT = 1.5          # m: the ball can be played only below this height (A&B Sect. 3.3)
BALL_SIM_SECONDS = 4.0           # s of simulated ball flight
GRAVITY = 9.8                    # m/s² (A&B footnote 4)
AIR_DENSITY = 1.22               # kg/m³ (A&B)
DRAG_COEF = 0.25                 # (A&B)
BALL_MASS = 0.4                  # kg (A&B)
BALL_AREA = 0.038                # m² (A&B)
ROLL_DECEL = 1.0                 # PROPOSAL: m/s² rolling deceleration on grass (not given by A&B; calibrate on tracking)
TTA_MAX_SPEED, TTA_ACC = 5.0, 7.0   # player motion model of Team Tech 1 (Spearman's parameters, decision P3)

# ---------------------------------------------------------------- passing lane
LANE_SHORT_PASS = 10.0           # m (Merckx et al. 2021, App. A note 3)
LANE_WIDTH_SHORT = 0.25          # width = d/4 for passes shorter than 10 m (Merckx)
LANE_WIDTH_LONG = 5.0            # width = 5 m for longer passes (Merckx)
CORRIDOR_WIDTH = 10.0            # corridor of Anzer & Bauer (Table 2, row 18)
WIDTH_IS_TOTAL = True            # both papers say "width" without saying total or half width: total assumed (±w/2)

# ---------------------------------------------------------------- pressure (Andrienko et al. 2017, Sect. 3.1)
PRESSURE_D_FRONT = 9.0           # m
PRESSURE_D_BACK = 3.0            # m
PRESSURE_Q = 1.75
# The paper prints z = (1 − cos Θ)/2, but the values of its Fig. 1 are reproduced only by z = (1 + cos Θ)/2,
# which is also what the text describes (longest reach when the presser is in the threat direction): we use the latter.

# ---------------------------------------------------------------- local pitch control
GRID_CELL = 2.0                  # m, grid of Team Tech 1 (1,802 cells)
PC_RADIUS = 4.0                  # m around passer and receiver (Merckx et al. 2021)

# ---------------------------------------------------------------- front-line acceleration (team hypothesis)
FRONT_LINE_PLAYERS = 3           # PROPOSAL: the most advanced outfield players of the pressing team
FRONT_LINE_LAG = 25              # frames (1 s) between the two speeds used for the acceleration

# ---------------------------------------------------------------- history features
SHRINK_K = 20                    # PROPOSAL: pseudo-passes of the shrinkage of a passer's success rate
PRIOR_SUCCESS = 0.79             # prior completion rate for a team's first passes (≈ rate in the six matches)

# ---------------------------------------------------------------- forecast windows (Codabench format)
HORIZON = 1000                   # frames predicted after the cutoff (40 s)
BLOCK = 25                       # frames per block (1 s)
EARLY_BLOCKS = 5                 # feature effects are allowed to differ in the first 5 s
CUTOFF_STEP = 5 * FPS            # PROPOSAL: one cutoff every 5 s of a half
CUTOFF_MIN_HISTORY = 10 * FPS    # first cutoff 10 s after the start of a half
CUTOFF_ACTIVE_ONLY = True        # PROPOSAL: cutoffs only with the ball in play (the guide suggests active play)
SWITCH_THRESHOLD = 0.5           # a switch is placed when the expected count passes 0.5, 1.5, ... (tune in validation)

# ---------------------------------------------------------------- models
SEED = 0
C_GRID = [0.01, 0.1, 1.0]        # C = 1 / regularisation strength (lambda)
L1_RATIO = 0.5                   # Elastic Net mix (0 = Ridge, 1 = Lasso)
PASS_MODELS = ["none", "ridge", "lasso", "elasticnet"]   # level A: all four (the comparison proposed by the team)
FORECAST_MODELS = ["none", "ridge"]                      # level B: L1/EN are slow on ~150k rows; add them if needed
