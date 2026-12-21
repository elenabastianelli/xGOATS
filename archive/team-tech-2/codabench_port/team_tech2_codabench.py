"""
[STARTING POINT OF THE FINAL PROJECT] team_tech2_codabench.py = team_tech2.py (xGOATs, TT2), ported to Codabench
on 8 Dec (changes marked [CODABENCH]), with physical load moved to the first step of the feature ladder (changes
marked [LOAD FIRST]). Features, models and penalty grids are those of TT2; the final models have the same features.

[LOAD FIRST] (staff feedback at a lab session: put load first, so that its effect on the model is seen directly)
  - The ladder now starts from load alone: S0 load -> S1 + state -> S2 + zone & control -> S3 + proximity & pressing
    -> S4 + support area -> S5 + ball movement (= the full TT2 model, same features as TT2's S5).
  - One more model, "full without load" (= TT2's S4), so the effect of load on top of everything else is still
    measured. Tables load_effect.csv and task<1|2>_load_correlation.csv summarise both views.
  - In the final models and in the exported weights the load features are the first columns.

[CODABENCH] changes (8 Dec; see README.md):
  1. Paths: cache/ and outputs/ at the repository root, the data next to the repository (overridable with the
     environment variables TT2_DATA_DIR, TT2_CACHE_DIR, TT2_OUT_DIR).
  2. Final-model export (end of the script): also saves the centring values of the task 2 features (the team's
     export left them out, and the task 2 model cannot predict without them), and copies final_models.npz to
     submission/tt2_weights.npz.
  3. submission/ holds the Codabench files: forecast_model.py (task 1), control_model.py (task 2), event_model.py
     (task 3, official baseline: the team did not do task 3) and tt2_features.py = the feature code of this script
     rewritten in NumPy only (the Codabench server has only NumPy and PyYAML). See README.md.

Team Tech 2 (football): forecasting possession and home pitch control over the next 40 seconds.

One self-contained script for the TT2 analysis (tasks 1 and 2). The plan behind each choice is in
archive/team-tech-2/README.md.

What it does
1. Reads the six DFL matches: from the Team Tech 1 cache in cache/ if present, otherwise from the XML files.
2. Builds one window every 5 s with the ball in play at the cutoff. Each window has the features at the cutoff and
   the targets of the next 40 s (1,000 frames at 25 Hz):
   - task 1: the DFL BallPossession of every frame (1 = Home, 2 = Away, dead-ball frames included, as on Codabench);
   - task 2: the simple Voronoi home share (pitch 105 x 68 m, goalkeepers included), at 5 Hz.
3. Task 1, possession. Baselines: persistence and the mean number of switches. Models:
   - multi-output linear models on the 40 one-second blocks (OLS, Ridge, Lasso, Elastic Net). Each block's
     target is the share of the block in which the team on the ball at the cutoff still has it; >= 0.5 keeps it;
   - a discrete-time hazard model: a logistic regression (ridge penalty) gives the probability of a switch in
     each one-second block. Switches are placed where the expected count passes 0.5, 1.5, ...
4. Task 2, pitch control. Baselines: persistence and the mean home share. Models: multi-output linear models
   (OLS, Ridge, Lasso, Elastic Net) of the change of the home share in each of the 40 one-second blocks.
5. Features are added in steps [LOAD FIRST]: S0 load -> S1 + state -> S2 + zone & control -> S3 + proximity &
   pressing -> S4 + support area (area of the Voronoi cells of the 2 teammates nearest the carrier) -> S5 + ball
   movement (task 2: + control trend and players projected ahead). S0 vs the baselines answers "what does load alone
   predict?"; S5 vs "full without load" answers "does load help once everything else is known?". With all features,
   task 1 also has the
   hazard model with trees (gradient boosting) as a non-linear comparison (not NumPy-only, so not for Codabench as is).
   Task 1 also has two decision rules chosen in validation ("tuned rule"): for the Ridge, a threshold and a margin
   against flickering; for the hazard model, the expected count at which switches are placed.
   Load = effort40 (Codabench definition), team mean over the players on the pitch.
6. Validation: nested leave-one-match-out. Each match is the test match once. The penalty is chosen among the
   other five matches, rotating 4 training + 1 validation match. The split is always by match.

Metrics: task 1 macro F1 (pooled over frames) and switch-count MAE (Codabench), plus RMSE on the block shares and
the AUC of "the team on the ball loses it within 5 s"; task 2 control MAE in percentage points in the bands
0-10, 10-20, 20-30, 30-40 s (Codabench), plus RMSE.

Run from the repository root:
    python archive/team-tech-2/codabench_port/team_tech2_codabench.py               # all six matches
    TT2_QUICK=1 python archive/team-tech-2/codabench_port/team_tech2_codabench.py   # quick check on one match (its two halves are the folds)
The data folder (six DFL matches, XML) is expected next to the repository, in ../Bundesliga-6games-full-project-data;
another folder can be set with the environment variable TT2_DATA_DIR.
Outputs: tables (CSV) and figures (PNG) in outputs/tt2_codabench/; final Ridge coefficients in
outputs/tt2_codabench/final_models.npz and archive/team-tech-2/codabench_port/submission/tt2_weights.npz (read by Codabench);
per-match windows cached in cache/tt2_windows_<match>.*
Requirements: numpy, pandas, scipy, matplotlib, pyarrow, scikit-learn (training only: the submission needs NumPy).
"""

# %% setup
import json
import os
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")                      # run as a script: figures are only saved
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.spatial import Voronoi, cKDTree
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="invalid value encountered")

# [CODABENCH] paths: cache/ and outputs/ at the repository root (both ignored by git), the data next to the repository,
# the Codabench files in archive/team-tech-2/codabench_port/submission/
try:
    HERE = Path(__file__).resolve().parent
except NameError:                              # run cell by cell: the working folder is archive/team-tech-2/codabench_port/ or the root
    HERE = Path.cwd() / "archive" / "team-tech-2" / "codabench_port" if (Path.cwd() / "archive").is_dir() else Path.cwd()
ROOT = HERE.parents[2]                       # repository root (archive/team-tech-2/codabench_port/)
DATA_DIR = Path(os.environ.get("TT2_DATA_DIR", ROOT.parent / "Bundesliga-6games-full-project-data"))
CACHE_DIR = Path(os.environ.get("TT2_CACHE_DIR", ROOT / "cache"))
OUT_DIR = Path(os.environ.get("TT2_OUT_DIR", ROOT / "outputs" / "tt2_codabench"))
SUBMISSION_DIR = HERE / "submission"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MATCHES = ["J03WMX", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]   # J03WMX = Köln-Bayern (Bundesliga)
QUICK = os.environ.get("TT2_QUICK") == "1"
if QUICK:
    MATCHES = ["J03WPY"]
FOLD = "half" if QUICK else "match"            # outer and inner folds of the validation

# ---------------------------------------------------------------- parameters
FPS = 25
DT = 1 / FPS
HALVES = ("firstHalf", "secondHalf")
SIDES = ("Home", "Away")
OTHER = {"Home": "Away", "Away": "Home"}
HALF_L, HALF_W = 52.5, 34.0                    # half length and half width of the pitch (m)

HORIZON = 1000                                 # frames forecast after the cutoff (40 s)
BLOCK = 25                                     # frames per block (1 s)
N_BLOCKS = HORIZON // BLOCK
CUTOFF_STEP = 5 * FPS                          # one cutoff every 5 s ...
CUTOFF_MIN_HISTORY = 10 * FPS                  # ... from 10 s after the start of a half ...
CUTOFF_ACTIVE_ONLY = True                      # ... with the ball in play at the cutoff

EFFORT_FRAMES = 1000                           # effort40: sum of |a| dt over the last 1,000 frames (Codabench)
PLAYER_MAX_STEP = 12.5 * DT                    # a faster one-frame step of a player is a tracking jump (Team Tech 1)
MIN_COVERAGE = 0.5                             # players with coverage40 below this are left out of team effort

BALL_MAX_STEP = 50.0 * DT                      # a faster one-frame step of the ball is a jump (Team Tech 1 check 12)
BALL_DEAD_NEAR = 3                             # a jump with the ball dead within ±3 frames is a restart
BALL_SPIKE_MAX = 25                            # frames between two live-play jumps closer than this are removed
BALL_INTERP_MAX = 25                           # ball gaps up to 1 s are interpolated

VORONOI_EVERY = 5                              # Voronoi home share every 5 frames (5 Hz)
VORONOI_CELL = 1.0                             # grid cell (m)

PRESS_D_FRONT, PRESS_D_BACK, PRESS_Q = 9.0, 3.0, 1.75   # Andrienko et al. (2017)
NEAREST_K = 3                                  # players used in the proximity ratio

EARLY_BLOCKS = 5                               # hazard model: features may weigh differently in the first 5 s
HAZARD_BANDS = [(1, 2), (3, 5), (6, 10), (11, 20), (21, 40)]   # horizon bands (s) with their own intercept
SWITCH_THRESHOLD = 0.5
CONTROL_BANDS = [(0, 10), (10, 20), (20, 30), (30, 40)]        # Codabench task 2 bands (s)

L1_RATIO = 0.5                                 # Elastic Net mix
GRIDS = {                                      # penalty strengths tried in the inner validation loop
    "task1": {"ols": [None], "ridge": [1.0, 10.0, 100.0, 1000.0],
              "lasso": [1e-4, 1e-3, 1e-2], "elasticnet": [1e-4, 1e-3, 1e-2]},
    "task2": {"ols": [None], "ridge": [1.0, 10.0, 100.0, 1000.0],
              "lasso": [1e-5, 1e-4, 1e-3], "elasticnet": [1e-5, 1e-4, 1e-3]},
    "hazard": [0.01, 0.1, 1.0],                # C = 1 / penalty of the logistic regression
}
LINEAR_MODELS = ["ols", "ridge", "lasso", "elasticnet"]
LINE_SCALE = 5.0                               # m: "near the line" features decay over about 5 m
OUT_SCALE = 2.0                                # s: "ball about to go out" decays over about 2 s
PROJECTION_SECONDS = (2.0, 5.0)                # task 2: players projected forward along their velocity
# Decision rules (task 1), chosen in the inner validation loop with a score that weighs the two official metrics
# equally: relative gain in macro F1 over persistence + relative reduction of the switch-count error.
RULE_GRID = [(t, m) for t in (0.40, 0.45, 0.50, 0.55) for m in (0.0, 0.05, 0.10)]   # linear: threshold, margin
HAZARD_RULE_GRID = [0.5, 0.75, 1.0, 1.5, 2.0]  # hazard: expected count at which the first switch is placed
SUPPORT_K = 2                                  # teammates nearest the carrier whose Voronoi cells are measured
GB_PARAMS = dict(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=200,
                 l2_regularization=1.0, random_state=0)   # hazard with trees (comparison only)
CACHE_VERSION = 5                              # increase after changing the window or feature code

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f} s] {msg}", flush=True)


# %% readers (copied from the Team Tech 1 script, so its cache in cache/ is reused)

def xml_path(match, kind):
    for path in sorted(DATA_DIR.iterdir()):
        if f"DFL-MAT-{match}" in path.name and kind in path.name and path.name.endswith(".xml"):
            return path
    raise FileNotFoundError(f"No {kind} file for {match} in {DATA_DIR}")


def read_match_info(path):
    root = ET.parse(path).getroot()
    mi = root.find("MatchInformation")
    g, env = mi.find("General").attrib, mi.find("Environment").attrib
    info = {"match": g["MatchId"].replace("DFL-MAT-", ""), "competition": g["CompetitionName"],
            "matchday": int(g["MatchDay"]), "home": g["HomeTeamName"], "away": g["GuestTeamName"],
            "home_id": g["HomeTeamId"], "away_id": g["GuestTeamId"], "result": g["Result"],
            "kickoff_utc": g["KickoffTime"], "pitch_x": float(env["PitchX"]), "pitch_y": float(env["PitchY"])}
    rows = []
    for team in mi.find("Teams").findall("Team"):
        side = "Home" if team.get("Role") == "home" else "Away"
        for p in team.find("Players").findall("Player"):
            rows.append({"PersonId": p.get("PersonId"), "player": p.get("Shortname"), "shirt": int(p.get("ShirtNumber")),
                         "position": p.get("PlayingPosition"), "starting": p.get("Starting") == "true",
                         "TeamId": team.get("TeamId"), "team": team.get("TeamName"), "side": side,
                         "lineup": team.get("LineUp")})
    return info, pd.DataFrame(rows)


def load_raw_positions(path):
    cols = {k: [] for k in ("GameSection", "TeamId", "PersonId", "N", "T", "X", "Y", "Z", "D", "S", "A", "M",
                            "BallPossession", "BallStatus")}
    current = None
    for event, el in ET.iterparse(path, events=("start", "end")):
        if event == "start" and el.tag == "FrameSet":
            current = (el.get("GameSection"), el.get("TeamId"), el.get("PersonId"))
        elif event == "end" and el.tag == "Frame":
            a = el.attrib
            for k, v in zip(("GameSection", "TeamId", "PersonId"), current):
                cols[k].append(v)
            cols["N"].append(int(a["N"])); cols["T"].append(a["T"])
            cols["X"].append(float(a["X"])); cols["Y"].append(float(a["Y"]))
            cols["Z"].append(float(a["Z"]) if "Z" in a else np.nan)
            cols["D"].append(float(a["D"])); cols["S"].append(float(a["S"])); cols["A"].append(float(a["A"]))
            cols["M"].append(int(a["M"]))
            cols["BallPossession"].append(a.get("BallPossession")); cols["BallStatus"].append(a.get("BallStatus"))
            el.clear()
        elif event == "end" and el.tag == "FrameSet":
            el.clear()
    df = pd.DataFrame(cols)
    for k in ("GameSection", "TeamId", "PersonId", "BallPossession", "BallStatus"):
        df[k] = df[k].astype("category")
    df["N"] = df["N"].astype("int32")
    df["M"] = df["M"].astype("int16")
    for k in ("Z", "D", "S", "A"):
        df[k] = df[k].astype("float32")
    df["T"] = pd.to_datetime(df["T"], utc=True, format="ISO8601")
    return df


POS_COLUMNS = ["GameSection", "TeamId", "PersonId", "N", "X", "Y", "BallPossession", "BallStatus"]


def load_tracking(match):
    # Positions, roster and match information (Team Tech 1 cache layout)
    files = {w: CACHE_DIR / f"{match}_{w}.parquet" for w in ("positions", "roster")}
    info_file = CACHE_DIR / f"{match}_info.json"
    if all(f.exists() for f in files.values()) and info_file.exists():
        return (pd.read_parquet(files["positions"], columns=POS_COLUMNS), pd.read_parquet(files["roster"]),
                json.loads(info_file.read_text(encoding="utf-8")))
    log(f"{match}: reading the XML files (a few minutes, only the first time)")
    info, roster = read_match_info(xml_path(match, "matchinformation"))
    pos = load_raw_positions(xml_path(match, "positions_raw"))
    pos.to_parquet(files["positions"]); roster.to_parquet(files["roster"])
    info_file.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return pos[POS_COLUMNS], roster, info


# %% per-half arrays: ball, possession, players, effort40, Voronoi

def interpolate_gaps(arr, max_len):
    # Linear interpolation of NaN runs of at most max_len frames with valid values on both sides (each column)
    out = arr.copy()
    for c in range(out.shape[1]):
        v = out[:, c]
        idx = np.flatnonzero(np.isnan(v))
        if len(idx) == 0 or len(idx) == len(v):
            continue
        starts = idx[np.r_[True, np.diff(idx) > 1]]
        ends = idx[np.r_[np.diff(idx) > 1, True]]
        for a, b in zip(starts, ends):
            if b - a + 1 <= max_len and a > 0 and b < len(v) - 1:
                v[a:b + 1] = np.interp(np.arange(a, b + 1), [a - 1, b + 1], [v[a - 1], v[b + 1]])
    return out


def clean_ball(xy, active):
    """
    Ball (x, y) without live-play tracking errors. A jump is a one-frame step longer than 2 m (50 m/s). A jump with
    the ball dead within ±3 frames is a restart and is kept. Two live-play jumps less than 1 s apart delimit a spike:
    the frames in between are removed. Gaps up to 1 s are then interpolated. An isolated jump is only counted.
    """
    step = np.r_[0.0, np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))]
    jump = np.nan_to_num(step) > BALL_MAX_STEP
    k = BALL_DEAD_NEAR
    dead_near = np.convolve((~active).astype(int), np.ones(2 * k + 1, dtype=int), mode="same") > 0
    live = np.flatnonzero(jump & ~dead_near)
    bad = np.zeros(len(xy), dtype=bool)
    for a, b in zip(live[:-1], live[1:]):
        if b - a <= BALL_SPIKE_MAX:
            bad[a:b] = True
    out = xy.copy()
    out[bad] = np.nan
    out = interpolate_gaps(out, BALL_INTERP_MAX)
    return out, {"ball jumps at restarts": int((jump & dead_near).sum()), "ball jumps in live play": len(live),
                 "ball frames removed": int(bad.sum())}


def rolling_sum(a, frames):
    # Sum over the last `frames` frames (current frame included), along axis 0
    cs = np.cumsum(a, axis=0)
    out = cs.copy()
    out[frames:] -= cs[:-frames]
    return out


def effort40(xy):
    """
    effort40 as defined on Codabench (Week 7 guide, adapted from Mortensen & Bornn 2020): s_k = |x_k - x_k-1| / dt,
    a_k = (s_k - s_k-1) / dt, effort = sum of |a_k| dt over the last 1,000 frames; coverage = valid samples / 1,000.
    Steps faster than 12.5 m/s (tracking jumps) are not valid samples.
    """
    n_players = xy.shape[1]
    step = np.hypot(np.diff(xy[..., 0], axis=0), np.diff(xy[..., 1], axis=0))
    step[np.nan_to_num(step, nan=np.inf) > PLAYER_MAX_STEP] = np.nan
    speed = np.vstack([np.full((1, n_players), np.nan), step / DT])
    acc = np.vstack([np.full((1, n_players), np.nan), np.diff(speed, axis=0) / DT])
    contrib = np.abs(acc) * DT
    valid = np.isfinite(contrib)
    effort = rolling_sum(np.where(valid, contrib, 0.0), EFFORT_FRAMES)
    coverage = rolling_sum(valid.astype(float), EFFORT_FRAMES) / EFFORT_FRAMES
    return effort, coverage


GRID = np.stack(np.meshgrid(np.arange(-HALF_L + VORONOI_CELL / 2, HALF_L, VORONOI_CELL),
                            np.arange(-HALF_W + VORONOI_CELL / 2, HALF_W, VORONOI_CELL)), axis=-1).reshape(-1, 2)


def voronoi_home(h, frames):
    # Simple Voronoi home share (Codabench task 2 definition): each grid cell of the 105 x 68 m pitch goes to the
    # nearest player, goalkeepers included; missing players are ignored
    out = np.full(len(frames), np.nan)
    for k, f in enumerate(frames):
        home, away = h["Home"]["xy"][f], h["Away"]["xy"][f]
        home = home[np.isfinite(home).all(axis=1)]
        away = away[np.isfinite(away).all(axis=1)]
        if len(home) and len(away):
            _, owner = cKDTree(np.vstack([home, away])).query(GRID)
            out[k] = np.mean(owner < len(home))
    return out


def build_half(pos, side_of, gk_ids, half):
    p = pos[pos["GameSection"].astype(str) == half]
    team = p["TeamId"].astype(str)
    b = p[(team == "BALL").to_numpy()].sort_values("N").drop_duplicates("N")
    n = b["N"].to_numpy()
    h = {"name": half, "n": n,
         "possession": pd.to_numeric(b["BallPossession"].astype(str), errors="coerce").fillna(0).astype(int).to_numpy(),
         "active": b["BallStatus"].astype(str).eq("1").to_numpy()}
    h["ball"], h["ball_log"] = clean_ball(b[["X", "Y"]].to_numpy(dtype=float), h["active"])
    h["frame_gaps"] = int((np.diff(n) != 1).sum())
    pl = p[(team != "BALL").to_numpy()]
    side = pl["PersonId"].astype(str).map(side_of).to_numpy()
    for s in SIDES:
        q = pl[side == s]
        qid = q["PersonId"].astype(str).to_numpy()
        ids = sorted(set(qid))
        cols = pd.Index(ids).get_indexer(qid)
        qn = q["N"].to_numpy()
        fi = np.searchsorted(n, qn)
        ok = (fi < len(n)) & (n[np.minimum(fi, len(n) - 1)] == qn)
        xy = np.full((len(n), len(ids), 2), np.nan)
        xy[fi[ok], cols[ok], 0] = q["X"].to_numpy(dtype=float)[ok]
        xy[fi[ok], cols[ok], 1] = q["Y"].to_numpy(dtype=float)[ok]
        effort, coverage = effort40(xy)
        gk = [j for j, i in enumerate(ids) if i in gk_ids]
        x_def = np.nanmean(xy[:, gk, 0]) if gk else np.nanmean(xy[..., 0])
        h[s] = {"xy": xy, "effort": effort, "coverage": coverage, "attack": 1 if x_def < 0 else -1}
    h["voronoi_frames"] = np.arange(0, len(n), VORONOI_EVERY)
    h["voronoi_home"] = voronoi_home(h, h["voronoi_frames"])
    return h


def stoppages(h, match):
    # What DFL BallPossession does while the ball is dead (one row per stoppage inside the half)
    poss, dead = h["possession"], ~h["active"]
    starts = np.flatnonzero(dead & np.r_[True, ~dead[:-1]])
    ends = np.flatnonzero(dead & np.r_[~dead[1:], True])
    rows = []
    for a, e in zip(starts, ends):
        if a == 0 or e == len(dead) - 1:
            continue
        before, seg, after = poss[a - 1], poss[a:e + 1], poss[e + 1]
        rows.append({"match": match, "half": h["name"], "dead_s": (e - a + 1) / FPS,
                     "team_changes": bool(after != before), "change_at_first_dead_frame": bool(seg[0] != before),
                     "changes_during_stoppage": int((np.diff(seg) != 0).sum()),
                     "change_at_restart": bool(after != seg[-1]), "possession_0": int((seg == 0).sum())})
    return rows


# %% features at a cutoff

def andrienko_pressure(carrier, goal, defenders):
    # Andrienko et al. (2017): pressure on the ball carrier, summed over the defenders. A defender between the
    # carrier and the goal presses from up to 9 m, one behind from up to 3 m. z = (1 + cos θ) / 2 (pressure model after Andrienko et al., 2017)
    v = defenders - carrier
    d = np.hypot(v[:, 0], v[:, 1])
    g = goal - carrier
    cos = (v @ g) / np.maximum(d * np.hypot(*g), 1e-9)
    z = (1 + cos) / 2
    reach = PRESS_D_BACK + (PRESS_D_FRONT - PRESS_D_BACK) * (z ** 3 + 0.3 * z) / 1.3
    return float(100 * np.sum(np.clip(1 - d / reach, 0, None) ** PRESS_Q))


def team_effort(h, side, c):
    # Team mean of effort40 / coverage40 over the players on the pitch with coverage40 >= MIN_COVERAGE
    e, cov = h[side]["effort"][c], h[side]["coverage"][c]
    on = np.isfinite(h[side]["xy"][c]).all(axis=1)
    ok = on & (cov >= MIN_COVERAGE)
    return float(np.mean(e[ok] / cov[ok])) if ok.any() else np.nan


def voronoi_cell_areas(points):
    """
    Exact Voronoi cell area (m²) of each point, clipped to the 105 x 68 m pitch. The points are mirrored across the
    two touchlines and the two goal lines: the cells of the original points then end exactly at the lines.
    """
    # players outside the pitch are moved 1 cm inside the line; a tiny offset separates players on the same spot
    p = np.column_stack([np.clip(points[:, 0], -HALF_L + 0.01, HALF_L - 0.01),
                         np.clip(points[:, 1], -HALF_W + 0.01, HALF_W - 0.01)]) + np.arange(len(points))[:, None] * 1e-6
    mirrored = [p, np.column_stack([2 * HALF_L - p[:, 0], p[:, 1]]), np.column_stack([-2 * HALF_L - p[:, 0], p[:, 1]]),
                np.column_stack([p[:, 0], 2 * HALF_W - p[:, 1]]), np.column_stack([p[:, 0], -2 * HALF_W - p[:, 1]])]
    vor = Voronoi(np.vstack(mirrored))
    areas = np.full(len(p), np.nan)
    for i in range(len(p)):
        region = vor.regions[vor.point_region[i]]
        if not region or -1 in region:
            continue
        v = vor.vertices[region]
        centre = v.mean(axis=0)
        v = v[np.argsort(np.arctan2(v[:, 1] - centre[1], v[:, 0] - centre[0]))]      # vertices in order
        areas[i] = 0.5 * abs(np.dot(v[:, 0], np.roll(v[:, 1], -1)) - np.dot(v[:, 1], np.roll(v[:, 0], -1)))
    return areas


def support_area(own, opp, carrier):
    # log of the total Voronoi cell area (m²) of the SUPPORT_K teammates nearest the ball carrier (the log tames the
    # few very large cells: median about 280 m², maximum about 4,000 m²)
    areas = voronoi_cell_areas(np.vstack([own, opp]))[:len(own)]
    dist = np.hypot(*(own - own[carrier]).T)
    dist[carrier] = np.inf
    return float(np.log(areas[np.argsort(dist)[:SUPPORT_K]].sum()))


def projected_home_share(h, c, secs):
    # Voronoi home share with every player moved `secs` seconds forward along his velocity (last 0.2 s)
    pts = []
    for s in SIDES:
        now, before = h[s]["xy"][c], h[s]["xy"][max(c - 5, 0)]
        ok = np.isfinite(now).all(axis=1)
        v = np.where(np.isfinite(before).all(axis=1)[:, None], (now - before) / (5 * DT), 0.0)
        pts.append((now + v * secs)[ok])
    if not len(pts[0]) or not len(pts[1]):
        return np.nan
    _, owner = cKDTree(np.vstack(pts)).query(GRID)
    return float(np.mean(owner < len(pts[0])))


def cutoff_features(h, c, pre):
    p0 = int(h["possession"][c])
    P = "Home" if p0 == 1 else "Away"
    D = OTHER[P]
    sign = h[P]["attack"]
    f = {"p0": p0, "on_ball": P}
    # state: possession history up to the cutoff
    f["time_since_switch"] = min((c - pre["last_change"][c]) * DT, 120.0)
    for sec in (40, 120):
        f[f"switches_{sec}s"] = float(pre["cum_change"][c] - pre["cum_change"][max(c - sec * FPS, 0)])
    cum = pre["cum_home"] if P == "Home" else pre["cum_away"]
    for sec in (60, 300):
        a = max(c + 1 - sec * FPS, 0)
        f[f"poss_share_{sec}s"] = (cum[c + 1] - cum[a]) / (c + 1 - a)
    # zone, in the attacking direction of the team on the ball
    ball = h["ball"][c]
    f["ball_x"] = sign * ball[0]
    f["ball_y_abs"] = abs(ball[1])
    # control: Voronoi home share, mean of the last second (5 samples at 5 Hz)
    k = c // VORONOI_EVERY
    f["control_home_now"] = float(np.nanmean(h["voronoi_home"][max(k - 4, 0):k + 1]))
    f["control_P"] = f["control_home_now"] if P == "Home" else 1 - f["control_home_now"]
    # proximity and pressing
    own, opp = h[P]["xy"][c], h[D]["xy"][c]
    own, opp = own[np.isfinite(own).all(axis=1)], opp[np.isfinite(opp).all(axis=1)]
    f["proximity_ratio"] = f["pressure_carrier"] = f["support_area"] = np.nan
    if np.isfinite(ball).all() and len(own) > NEAREST_K and len(opp) >= NEAREST_K:
        d_own = np.hypot(*(own - ball).T)
        j = int(np.argmin(d_own))                                  # ball carrier: the P player nearest the ball
        d_mates = np.sort(np.delete(d_own, j))[:NEAREST_K]
        d_opp = np.sort(np.hypot(*(opp - ball).T))[:NEAREST_K]
        f["proximity_ratio"] = float(np.log(max(d_opp.mean(), 0.5) / max(d_mates.mean(), 0.5)))
        f["pressure_carrier"] = andrienko_pressure(own[j], np.array([sign * HALF_L, 0.0]), opp)
        f["support_area"] = support_area(own, opp, j)
    # ball movement and lines: is the ball in flight? is it close to a line, or about to go out?
    vel = (ball - h["ball"][max(c - 5, 0)]) / (5 * DT)            # ball velocity over the last 0.2 s
    f["ball_speed"] = float(np.hypot(*vel)) if np.isfinite(vel).all() else np.nan
    f["ball_free"] = f["near_touchline"] = f["near_goalline"] = f["out_soon"] = np.nan
    if np.isfinite(ball).all():
        everyone = np.vstack([own, opp])
        if len(everyone):
            f["ball_free"] = float(min(np.hypot(*(everyone - ball).T).min(), 20.0))   # distance to nearest player
        d_touch, d_goal = max(HALF_W - abs(ball[1]), 0.0), max(HALF_L - abs(ball[0]), 0.0)
        f["near_touchline"] = float(np.exp(-d_touch / LINE_SCALE))
        f["near_goalline"] = float(np.exp(-d_goal / LINE_SCALE))
        t_out = np.inf                                             # seconds to the nearest line at this velocity
        if np.isfinite(vel).all():
            if vel[1] * np.sign(ball[1]) > 0:
                t_out = min(t_out, d_touch / abs(vel[1]))
            if vel[0] * np.sign(ball[0]) > 0:
                t_out = min(t_out, d_goal / abs(vel[0]))
        f["out_soon"] = float(np.exp(-t_out / OUT_SCALE))
    # control dynamics (task 2): change over the last 5 s, and the Voronoi share with players moved forward
    k5 = k - 5 * FPS // VORONOI_EVERY
    f["control_trend"] = (f["control_home_now"] - float(np.nanmean(h["voronoi_home"][k5 - 4:k5 + 1]))
                          if k5 >= 4 else np.nan)
    for secs in PROJECTION_SECONDS:
        f[f"proj_change_{int(secs)}s"] = projected_home_share(h, c, secs) - h["voronoi_home"][k]
    # physical load: effort40
    f["effort_P"], f["effort_D"] = team_effort(h, P, c), team_effort(h, D, c)
    f["effort_home"] = f["effort_P"] if P == "Home" else f["effort_D"]
    f["effort_away"] = f["effort_D"] if P == "Home" else f["effort_P"]
    return f


def build_windows(match):
    pos, roster, info = load_tracking(match)
    side_of = roster.set_index("PersonId")["side"].to_dict()
    gk_ids = set(roster.loc[roster["position"] == "TW", "PersonId"])
    rows, labels, control, desc, stops = [], [], [], [], []
    for hname in HALVES:
        h = build_half(pos, side_of, gk_ids, hname)
        poss = h["possession"]
        n_frames = len(poss)
        idx = np.arange(n_frames)
        change = np.r_[False, poss[1:] != poss[:-1]]
        pre = {"cum_change": np.cumsum(change), "last_change": np.maximum.accumulate(np.where(change, idx, 0)),
               "cum_home": np.r_[0, np.cumsum(poss == 1)], "cum_away": np.r_[0, np.cumsum(poss == 2)]}
        stops += stoppages(h, match)
        n_win = 0
        for c in range(CUTOFF_MIN_HISTORY, n_frames - HORIZON, CUTOFF_STEP):
            if CUTOFF_ACTIVE_ONLY and not h["active"][c]:
                continue
            y = poss[c + 1:c + 1 + HORIZON]
            if poss[c] not in (1, 2) or not np.isin(y, (1, 2)).all():
                continue
            k = c // VORONOI_EVERY
            v = h["voronoi_home"][k + 1:k + 1 + HORIZON // VORONOI_EVERY]
            f = cutoff_features(h, c, pre)
            f.update({"match": match, "half": hname, "frame": c,
                      "minute": c / FPS / 60 + (45 if hname == HALVES[1] else 0)})
            rows.append(f)
            labels.append(y.astype(np.int8))
            control.append(v.astype(np.float32))
            n_win += 1
        desc.append({"match": match, "half": hname, "frames": n_frames,
                     "minutes ball in play": h["active"].sum() / FPS / 60, "windows": n_win,
                     "possession switches": int(change.sum()), "frame-number gaps": h["frame_gaps"], **h["ball_log"]})
        del h
    return pd.DataFrame(rows), np.array(labels), np.array(control), pd.DataFrame(desc), pd.DataFrame(stops)


def windows_for(match):
    # Windows of one match, from the cache or built (a few minutes per match the first time)
    base = CACHE_DIR / f"tt2_windows_{match}"
    params = {"version": CACHE_VERSION, "step": CUTOFF_STEP, "min_history": CUTOFF_MIN_HISTORY,
              "active_only": CUTOFF_ACTIVE_ONLY, "min_coverage": MIN_COVERAGE, "voronoi_cell": VORONOI_CELL}
    meta = base.with_suffix(".json")
    if meta.exists() and json.loads(meta.read_text()) == params:
        arrays = np.load(base.with_suffix(".npz"))
        return (pd.read_parquet(base.with_suffix(".parquet")), arrays["labels"], arrays["control"],
                pd.read_csv(f"{base}_desc.csv"), pd.read_csv(f"{base}_stoppages.csv"))
    log(f"{match}: building windows")
    W, Y, V, desc, stops = build_windows(match)
    W.to_parquet(base.with_suffix(".parquet"))
    np.savez_compressed(base.with_suffix(".npz"), labels=Y, control=V)
    desc.to_csv(f"{base}_desc.csv", index=False)
    stops.to_csv(f"{base}_stoppages.csv", index=False)
    meta.write_text(json.dumps(params))
    return W, Y, V, desc, stops


# %% load all windows
parts = [windows_for(m) for m in MATCHES]
W = pd.concat([p[0] for p in parts], ignore_index=True)
Y = np.vstack([p[1] for p in parts])                 # (windows, 1000) labels 1 = Home, 2 = Away
V = np.vstack([p[2] for p in parts]).astype(float)   # (windows, 200) Voronoi home share at 5 Hz
DESC = pd.concat([p[3] for p in parts], ignore_index=True)
STOPS = pd.concat([p[4] for p in parts], ignore_index=True)
W["fold"] = W[FOLD]
FOLDS = sorted(W["fold"].unique())
P0 = W["p0"].to_numpy()
log(f"windows: {len(W)} from {len(MATCHES)} match(es); folds by {FOLD}: {FOLDS}")


def save_table(df, name, index=False):
    df.to_csv(OUT_DIR / f"{name}.csv", index=index)
    print(f"\n== {name}\n{df.to_string(index=index)}")


# %% descriptive tables: data, windows, possession at dead ball
d = DESC.groupby("match").agg(frames=("frames", "sum"), minutes_ball_in_play=("minutes ball in play", "sum"),
                             windows=("windows", "sum"), switches=("possession switches", "sum"),
                             ball_jumps_live=("ball jumps in live play", "sum"),
                             ball_frames_removed=("ball frames removed", "sum"),
                             frame_number_gaps=("frame-number gaps", "sum"))
sw = pd.Series((np.diff(Y, axis=1) != 0).sum(axis=1), index=W.index).groupby(W["match"]).mean()
d["mean_switches_per_40s_window"] = sw
save_table(d.round(2), "descriptive_matches", index=True)

st = STOPS
dead_ball = pd.DataFrame({
    "stoppages": [len(st)],
    "possession 0 during stoppages (frames)": [int(st["possession_0"].sum())],
    "share where the team changes": [st["team_changes"].mean()],
    "of which at the first dead frame": [(st["team_changes"] & st["change_at_first_dead_frame"]).sum()
                                         / max(st["team_changes"].sum(), 1)],
    "stoppages with a change during the stoppage": [int((st["changes_during_stoppage"] > 0).sum())],
    "stoppages with a change at the restart": [int(st["change_at_restart"].sum())],
    "dead-ball minutes per match": [st["dead_s"].sum() / 60 / st["match"].nunique()],
})
save_table(dead_ball.round(3), "possession_at_dead_ball")

# %% feature sets and ladders
STATE = ["time_since_switch", "switches_40s", "switches_120s", "poss_share_60s", "poss_share_300s"]
BALL = ["ball_speed", "ball_free", "near_touchline", "near_goalline", "out_soon"]
DYNAMICS = ["control_trend", "proj_change_2s", "proj_change_5s"]
T1_GROUPS = {"load": ["effort_P", "effort_D"],                 # [LOAD FIRST]
             "state": STATE, "zone & control": ["ball_x", "ball_y_abs", "control_P"],
             "proximity & pressing": ["proximity_ratio", "pressure_carrier"], "support": ["support_area"],
             "movement": BALL}
SIGNED = STATE + ["ball_x", "ball_y_abs", "proximity_ratio", "pressure_carrier", "support_area"] + BALL
T2_GROUPS = {"load": ["effort_home", "effort_away"],          # [LOAD FIRST]
             "state": ["control_now", "home_on_ball"] + [f"home_on_ball_x_{f}" for f in STATE],
             "zone & control": [f"home_on_ball_x_{f}" for f in ("ball_x", "ball_y_abs")],
             "proximity & pressing": [f"home_on_ball_x_{f}" for f in ("proximity_ratio", "pressure_carrier")],
             "support": ["home_on_ball_x_support_area"],
             "movement": [f"home_on_ball_x_{f}" for f in BALL] + DYNAMICS}
# [LOAD FIRST] the ladder starts from load alone; TT2 started from state and added load last (TT2's S5 = S5 here)
LADDER = [("S0 load", ["load"]),
          ("S1 + state", ["load", "state"]),
          ("S2 + zone & control", ["load", "state", "zone & control"]),
          ("S3 + proximity & pressing", ["load", "state", "zone & control", "proximity & pressing"]),
          ("S4 + support area", ["load", "state", "zone & control", "proximity & pressing", "support"]),
          ("S5 + ball movement", ["load", "state", "zone & control", "proximity & pressing", "support", "movement"])]
# [LOAD FIRST] the full model without load (= TT2's S4): S5 vs this answers "does load help once everything is known?"
NO_LOAD = ("full without load", ["state", "zone & control", "proximity & pressing", "support", "movement"])
# S4 "support area": log of the total area (m²) of the exact Voronoi cells of the 2 teammates nearest the carrier.
# S5 "ball movement": task 1 = ball speed, ball free, near the lines, about to go out;
# task 2 = the same, plus control trend over 5 s and the Voronoi share with players projected 2 s and 5 s ahead


def ladder_features(groups, names):
    return [f for g in names for f in groups[g]]


# task 2 design: everything seen from the home team. s = +1 if home has the ball, -1 if away has it;
# features of the team on the ball enter multiplied by s, after centring (otherwise s * x would mostly repeat s)
s_home = np.where(W["on_ball"] == "Home", 1.0, -1.0)
X2 = pd.DataFrame({"control_now": W["control_home_now"] - 0.5, "home_on_ball": s_home})
for f in SIGNED:
    X2[f"home_on_ball_x_{f}"] = s_home * (W[f] - W[f].mean())
for f in DYNAMICS:
    X2[f] = W[f]
X2["effort_home"], X2["effort_away"] = W["effort_home"], W["effort_away"]

# %% targets
SAME = (Y.reshape(len(Y), N_BLOCKS, BLOCK) == P0[:, None, None])
F1_TARGET = SAME.mean(axis=2)                                  # task 1: share of each 1-s block kept by P
Z = np.hstack([P0[:, None], Y])
SWITCH_BLOCK = (Z[:, 1:] != Z[:, :-1]).reshape(len(Y), N_BLOCKS, BLOCK).any(axis=2).astype(int)   # hazard target
LOSS_5S = (Y[:, :5 * FPS] != P0[:, None]).any(axis=1).astype(int)
SAMPLES_PER_BLOCK = BLOCK // VORONOI_EVERY
C_NOW = W["control_home_now"].to_numpy()
V_BLOCK = np.nanmean(V.reshape(len(V), N_BLOCKS, SAMPLES_PER_BLOCK), axis=2)
T2_TARGET = V_BLOCK - C_NOW[:, None]                           # task 2: change of the home share in each block
OK2 = np.isfinite(V).all(axis=1) & np.isfinite(C_NOW)           # windows usable for task 2
log(f"task 2 windows with a complete Voronoi target: {OK2.sum()} of {len(W)}")


# %% metrics

def macro_f1(y_true, y_pred):
    scores = []
    for c in (1, 2):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        scores.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(scores))


def switch_counts(labels):
    return (np.diff(labels, axis=1) != 0).sum(axis=1)


def switch_mae(y_true, y_pred):
    return float(np.mean(np.abs(switch_counts(y_true) - switch_counts(y_pred))))


def auc(y, score):
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    pos, neg = y == 1, y == 0
    if pos.sum() == 0 or neg.sum() == 0 or np.allclose(score, score[0]):
        return np.nan
    r = rankdata(score)
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def labels_from_keep(keep_blocks, p0):
    # keep_blocks: (n, 40) booleans "P still has the ball" -> (n, 1000) labels 1/2
    lab = np.where(keep_blocks, p0[:, None], 3 - p0[:, None]).astype(np.int8)
    return np.repeat(lab, BLOCK, axis=1)


def labels_from_hazard(p_blocks, p0, threshold=SWITCH_THRESHOLD):
    # Expected switches up to block k = cumulative sum of the block probabilities. A switch is placed in the middle
    # of the block where the expected count passes threshold, threshold + 1, ...
    out = np.repeat(p0[:, None], HORIZON, axis=1).astype(np.int8)
    expected = np.cumsum(p_blocks, axis=1)
    for i in range(len(p_blocks)):
        if expected[i, -1] < threshold:
            continue
        last = -1
        for s in range(int(np.floor(expected[i, -1] - threshold)) + 1):
            b = int(np.argmax(expected[i] >= threshold + s))
            frame = max(b * BLOCK + BLOCK // 2, last + 1)
            if frame >= HORIZON:
                break
            out[i, frame:] = 3 - out[i, frame:]
            last = frame
    return out


def keep_prob_from_hazard(p_blocks):
    # Probability that P has the ball at the end of each block, if at most one switch happens per block
    q = np.empty_like(p_blocks)
    prev = np.ones(len(p_blocks))
    for b in range(p_blocks.shape[1]):
        prev = prev * (1 - p_blocks[:, b]) + (1 - prev) * p_blocks[:, b]
        q[:, b] = prev
    return q


def task1_scores(mask, labels, keep_share, loss_score):
    y = Y[mask]
    return {"windows": int(mask.sum()), "macro_f1": macro_f1(y, labels), "switch_mae": switch_mae(y, labels),
            "rmse_blocks": float(np.sqrt(np.mean((keep_share - F1_TARGET[mask]) ** 2))),
            "auc_loss_5s": auc(LOSS_5S[mask], loss_score)}


def control_scores(mask, pred_blocks):
    # pred_blocks: (n, 40) predicted home share; scored on the 5-Hz samples, in percentage points
    pred = np.repeat(np.clip(pred_blocks, 0, 1), SAMPLES_PER_BLOCK, axis=1)
    err = np.abs(pred - V[mask]) * 100
    out = {"windows": int(mask.sum())}
    for lo, hi in CONTROL_BANDS:
        out[f"mae_{lo}_{hi}s"] = float(err[:, lo * FPS // VORONOI_EVERY:hi * FPS // VORONOI_EVERY].mean())
    out["mae_0_40s"] = float(err.mean())
    out["rmse"] = float(np.sqrt(np.mean(err ** 2)))
    return out


# %% models and nested leave-one-match-out

def make_linear(kind, alpha):
    est = {"ols": LinearRegression(), "ridge": Ridge(alpha=alpha),
           "lasso": Lasso(alpha=alpha, max_iter=5000),
           "elasticnet": ElasticNet(alpha=alpha, l1_ratio=L1_RATIO, max_iter=5000)}[kind]
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), est)


def nested_cv(rows, grid, fit, predict, loss, keep_inner=False):
    """
    Nested leave-one-fold-out on the windows in `rows` (boolean mask). For each test fold, the penalty is the grid
    value with the lowest mean validation loss over the other folds (each in turn the validation fold, the rest
    training); the model is then refitted on all the other folds.
    Returns {test fold: (mask, prediction, model, value, inner)}; `inner` holds the validation predictions of the
    chosen value [(validation mask, prediction), ...], used to choose the decision rule without touching the test.
    """
    fold = W["fold"].to_numpy()
    out = {}
    for test in FOLDS:
        te = rows & (fold == test)
        pool = [f for f in FOLDS if f != test]
        best, inner_best = grid[len(grid) // 2], []
        if (len(grid) > 1 or keep_inner) and len(pool) >= 2:
            score, inner = {}, {}
            for g in grid:
                losses, preds = [], []
                for val in pool:
                    tr = rows & np.isin(fold, [f for f in pool if f != val])
                    va = rows & (fold == val)
                    pred = predict(fit(tr, g), va)
                    losses.append(loss(va, pred))
                    preds.append((va, pred))
                score[g], inner[g] = np.mean(losses), preds
            best = min(score, key=score.get)
            inner_best = inner[best]
        model = fit(rows & (fold != test), best)
        out[test] = (te, predict(model, te), model, best, inner_best)
    return out


def labels_hysteresis(share, p0, threshold, margin):
    # Decision rule for the linear models: the team on the ball loses it when the predicted share drops below
    # threshold - margin, and gets it back only when the share rises above threshold + margin (no flickering)
    keep = np.ones_like(share, dtype=bool)
    state = np.ones(len(share), dtype=bool)
    for b in range(share.shape[1]):
        state = np.where(state, share[:, b] >= threshold - margin, share[:, b] > threshold + margin)
        keep[:, b] = state
    return labels_from_keep(keep, p0)


def balanced_score(y, labels, p0):
    # Equal weight to the two official metrics, as gains over persistence (higher = better)
    base = np.repeat(p0[:, None], HORIZON, axis=1)
    f1_base, mae_base = macro_f1(y, base), float(switch_counts(y).mean())
    return (macro_f1(y, labels) - f1_base) / f1_base + (mae_base - switch_mae(y, labels)) / mae_base


def choose_rule(inner, make_labels, grid, default):
    # Decision rule with the best balanced score on the validation predictions (never on the test match)
    if not inner:
        return default
    y = np.vstack([Y[va] for va, _ in inner])
    p0 = np.concatenate([P0[va] for va, _ in inner])
    score = {r: balanced_score(y, np.vstack([make_labels(pred, P0[va], r) for va, pred in inner]), p0)
             for r in grid}
    return max(score, key=score.get)


def block_design(Zw):
    # One row per window and 1-s block: features, features x "first 5 s", intercepts of the horizon bands
    k = np.tile(np.arange(1, N_BLOCKS + 1), len(Zw))
    Xr = np.repeat(Zw, N_BLOCKS, axis=0)
    early = (k <= EARLY_BLOCKS).astype(float)[:, None]
    bands = np.column_stack([((k >= lo) & (k <= hi)) for lo, hi in HAZARD_BANDS[1:]]).astype(float)
    return np.hstack([Xr, Xr * early, bands])


ALL = np.ones(len(W), dtype=bool)


def run_task1():
    records, pooled, coefs, haz = [], {}, {}, {}

    def record(name, step, fold, mask, labels, keep_share, loss_score, value=None):
        records.append({"model": name, "features": step, "fold": fold, "penalty": value,
                        **task1_scores(mask, labels, keep_share, loss_score)})
        pooled.setdefault((name, step), []).append((np.flatnonzero(mask), labels, keep_share, loss_score))

    # baselines
    fold = W["fold"].to_numpy()
    for test in FOLDS:
        te, tr = fold == test, fold != test
        lab = np.repeat(P0[te][:, None], HORIZON, axis=1).astype(np.int8)
        record("persistence", "-", test, te, lab, np.ones((te.sum(), N_BLOCKS)), np.zeros(te.sum()))
        n_sw = int(round(switch_counts(Y[tr]).mean()))
        lab = np.repeat(P0[te][:, None], HORIZON, axis=1).astype(np.int8)
        for s in range(1, n_sw + 1):
            fr = int(HORIZON * s / (n_sw + 1))
            lab[:, fr:] = 3 - lab[:, fr:]
        keep = (lab.reshape(len(lab), N_BLOCKS, BLOCK) == P0[te][:, None, None]).mean(axis=2)
        record("mean switches", "-", test, te, lab, keep, np.zeros(te.sum()))

    for step, groups in LADDER + [NO_LOAD]:                    # [LOAD FIRST] + the full model without load
        feats = ladder_features(T1_GROUPS, groups)
        X = W[feats].to_numpy(dtype=float)
        # multi-output linear models on the 40 block shares (a model family proposed within the team; the staff baseline is a Ridge)
        for kind in LINEAR_MODELS:
            res = nested_cv(ALL, GRIDS["task1"][kind],
                            fit=lambda m, a, kind=kind: make_linear(kind, a).fit(X[m], F1_TARGET[m]),
                            predict=lambda model, m: model.predict(X[m]),
                            loss=lambda m, pred: float(np.mean((pred - F1_TARGET[m]) ** 2)),
                            keep_inner=(kind == "ridge"))
            for test, (te, pred, model, value, inner) in res.items():
                share = np.clip(pred, 0, 1)
                record(kind, step, test, te, labels_from_keep(share >= 0.5, P0[te]), share,
                       1 - share[:, :EARLY_BLOCKS].mean(axis=1), value)
                coefs.setdefault((kind, step), []).append(model[-1].coef_.mean(axis=0))
                if kind == "ridge":                 # same Ridge, decision rule chosen in validation
                    t, mg = choose_rule(inner, lambda pr, q, r: labels_hysteresis(np.clip(pr, 0, 1), q, *r),
                                        RULE_GRID, (0.5, 0.0))
                    record("ridge, tuned rule", step, test, te, labels_hysteresis(share, P0[te], t, mg), share,
                           1 - share[:, :EARLY_BLOCKS].mean(axis=1), f"alpha {value}; threshold {t}, margin {mg}")
        # discrete-time hazard (logistic, ridge penalty)

        def fit_h(m, C):
            imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(X[m])
            sc = StandardScaler().fit(imp.transform(X[m]))
            clf = LogisticRegression(C=C, max_iter=1000).fit(block_design(sc.transform(imp.transform(X[m]))),
                                                             SWITCH_BLOCK[m].ravel())
            return imp, sc, clf

        def predict_h(model, m):
            imp, sc, clf = model
            return clf.predict_proba(block_design(sc.transform(imp.transform(X[m]))))[:, 1].reshape(-1, N_BLOCKS)

        res = nested_cv(ALL, GRIDS["hazard"], fit_h, predict_h,
                        loss=lambda m, p: log_loss(SWITCH_BLOCK[m].ravel(), p.ravel()), keep_inner=True)
        for test, (te, p, model, value, inner) in res.items():
            record("hazard", step, test, te, labels_from_hazard(p, P0[te]), keep_prob_from_hazard(p),
                   1 - np.prod(1 - p[:, :EARLY_BLOCKS], axis=1), value)
            thr = choose_rule(inner, labels_from_hazard, HAZARD_RULE_GRID, SWITCH_THRESHOLD)
            record("hazard, tuned rule", step, test, te, labels_from_hazard(p, P0[te], thr), keep_prob_from_hazard(p),
                   1 - np.prod(1 - p[:, :EARLY_BLOCKS], axis=1), f"C {value}; first switch at {thr}")
            coefs.setdefault(("hazard", step), []).append(model[2].coef_[0][:len(feats)])
            haz.setdefault(step, []).append((np.flatnonzero(te), p))
        if step == LADDER[-1][0]:
            # the same hazard model with trees (gradient boosting) instead of a logistic regression: a comparison
            # that can capture non-linear effects and interactions (full feature set only)
            def design_tree(m):
                return np.column_stack([np.repeat(X[m], N_BLOCKS, axis=0), np.tile(np.arange(1, N_BLOCKS + 1), m.sum())])

            def fit_gb(m, _):
                return HistGradientBoostingClassifier(**GB_PARAMS).fit(design_tree(m), SWITCH_BLOCK[m].ravel())

            def predict_gb(model, m):
                return model.predict_proba(design_tree(m))[:, 1].reshape(-1, N_BLOCKS)

            res = nested_cv(ALL, [None], fit_gb, predict_gb,
                            loss=lambda m, p: log_loss(SWITCH_BLOCK[m].ravel(), p.ravel()), keep_inner=True)
            for test, (te, p, model, value, inner) in res.items():
                record("hazard, trees", step, test, te, labels_from_hazard(p, P0[te]), keep_prob_from_hazard(p),
                       1 - np.prod(1 - p[:, :EARLY_BLOCKS], axis=1))
                thr = choose_rule(inner, labels_from_hazard, HAZARD_RULE_GRID, SWITCH_THRESHOLD)
                record("hazard, trees, tuned rule", step, test, te, labels_from_hazard(p, P0[te], thr),
                       keep_prob_from_hazard(p), 1 - np.prod(1 - p[:, :EARLY_BLOCKS], axis=1),
                       f"first switch at {thr}")
        log(f"task 1: {step} done")
    return pd.DataFrame(records), pooled, coefs, haz


def run_task2():
    records, pooled, coefs = [], {}, {}
    fold = W["fold"].to_numpy()

    def record(name, step, test, mask, pred_blocks, value=None):
        records.append({"model": name, "features": step, "fold": test, "penalty": value,
                        **control_scores(mask, pred_blocks)})
        pooled.setdefault((name, step), []).append((np.flatnonzero(mask), pred_blocks))

    for test in FOLDS:
        te, tr = OK2 & (fold == test), OK2 & (fold != test)
        record("persistence", "-", test, te, np.repeat(C_NOW[te][:, None], N_BLOCKS, axis=1))
        record("mean home share", "-", test, te, np.full((te.sum(), N_BLOCKS), np.nanmean(V[tr])))

    for step, groups in LADDER + [NO_LOAD]:                    # [LOAD FIRST] + the full model without load
        feats = ladder_features(T2_GROUPS, groups)
        X = X2[feats].to_numpy(dtype=float)
        for kind in LINEAR_MODELS:
            res = nested_cv(OK2, GRIDS["task2"][kind],
                            fit=lambda m, a, kind=kind: make_linear(kind, a).fit(X[m], T2_TARGET[m]),
                            predict=lambda model, m: C_NOW[m][:, None] + model.predict(X[m]),
                            loss=lambda m, pred: control_scores(m, pred)["mae_0_40s"])
            for test, (te, pred, model, value, _) in res.items():
                record(kind, step, test, te, pred, value)
                coefs.setdefault((kind, step), []).append(model[-1].coef_)      # (40, features)
        log(f"task 2: {step} done")
    return pd.DataFrame(records), pooled, coefs


def summarise(R, pooled, metrics, pooled_fn):
    rows = []
    for (name, step), d in R.groupby(["model", "features"], sort=False):
        row = {"model": name, "features": step}
        for mtr in metrics:
            row[f"{mtr} mean"] = d[mtr].mean()
            row[f"{mtr} sd"] = d[mtr].std(ddof=1)
        row.update(pooled_fn(pooled[(name, step)]))
        row["penalty chosen"] = ", ".join(str(v) for v in d["penalty"]) if d["penalty"].notna().any() else ""
        rows.append(row)
    return pd.DataFrame(rows)


def pooled_task1(parts):
    idx = np.concatenate([p[0] for p in parts])
    lab = np.vstack([p[1] for p in parts])
    keep = np.vstack([p[2] for p in parts])
    score = np.concatenate([p[3] for p in parts])
    return {"pooled macro_f1": macro_f1(Y[idx], lab), "pooled switch_mae": switch_mae(Y[idx], lab),
            "pooled rmse_blocks": float(np.sqrt(np.mean((keep - F1_TARGET[idx]) ** 2))),
            "pooled auc_loss_5s": auc(LOSS_5S[idx], score)}


def pooled_task2(parts):
    idx = np.concatenate([p[0] for p in parts])
    mask = np.zeros(len(W), dtype=bool)
    mask[idx] = True
    order = np.argsort(idx)                                     # control_scores reads V[mask] in window order
    pred = np.vstack([p[1] for p in parts])[order]
    return {f"pooled {k}": v for k, v in control_scores(mask, pred).items() if k != "windows"}


# %% task 1: possession
log("task 1: fitting (baselines, 4 linear models and the hazard model, 6 feature steps + full without load)")
R1, POOLED1, COEF1, HAZ1 = run_task1()
save_table(R1.round(4), "task1_results_by_test_match")
S1 = summarise(R1, POOLED1, ["macro_f1", "switch_mae", "rmse_blocks", "auc_loss_5s"], pooled_task1)
save_table(S1.round(4), "task1_results")

# %% task 2: home pitch control (Voronoi)
log("task 2: fitting (baselines and 4 linear models, 6 feature steps + full without load)")
R2, POOLED2, COEF2 = run_task2()
save_table(R2.round(3), "task2_results_by_test_match")
S2 = summarise(R2, POOLED2, ["mae_0_10s", "mae_10_20s", "mae_20_30s", "mae_30_40s", "mae_0_40s", "rmse"],
               pooled_task2)
save_table(S2.round(3), "task2_results")

# %% coefficients (full feature set): mean and sd over the test folds, standardised features
FULL = LADDER[-1][0]
LOAD_ONLY = LADDER[0][0]                                      # [LOAD FIRST]
PRE_LOAD = NO_LOAD[0]                                         # [LOAD FIRST] full model without load (was TT2's S4)
F1_FEATS = ladder_features(T1_GROUPS, LADDER[-1][1])
F2_FEATS = ladder_features(T2_GROUPS, LADDER[-1][1])
rows = []
for kind in LINEAR_MODELS + ["hazard"]:
    c = np.array(COEF1[(kind, FULL)])
    for j, f in enumerate(F1_FEATS):
        rows.append({"model": kind, "feature": f, "coef mean": c[:, j].mean(), "coef sd": c[:, j].std(ddof=1),
                     "share of folds non-zero": np.mean(np.abs(c[:, j]) > 1e-8)})
coef1 = pd.DataFrame(rows)
save_table(coef1.pivot(index="feature", columns="model", values="coef mean").loc[F1_FEATS].round(4),
           "task1_coefficients", index=True)
save_table(coef1[coef1["model"] == "lasso"].set_index("feature")[["share of folds non-zero"]].round(2),
           "task1_lasso_selection", index=True)
# Linear models: effect on the share of each block kept by the team on the ball (mean over the 40 blocks).
# Hazard: effect on the log-odds of a switch in a block (positive = more switches).

rows = []
for kind in LINEAR_MODELS:
    c = np.array(COEF2[(kind, FULL)])                           # (folds, 40, features)
    for j, f in enumerate(F2_FEATS):
        rows.append({"model": kind, "feature": f, "coef mean": c[:, :, j].mean(),
                     "coef sd over folds": c[:, :, j].mean(axis=1).std(ddof=1),
                     "share non-zero": np.mean(np.abs(c[:, :, j]) > 1e-10)})
coef2 = pd.DataFrame(rows)
save_table(coef2.pivot(index="feature", columns="model", values="coef mean").loc[F2_FEATS].round(5),
           "task2_coefficients", index=True)
save_table(coef2[coef2["model"] == "lasso"].set_index("feature")[["share non-zero"]].round(2),
           "task2_lasso_selection", index=True)
# Task 2 coefficients: change of the home share (fraction of the pitch) per standard deviation of the feature.

# %% correlation matrices (full feature sets)
CORR1 = W[F1_FEATS].corr()
CORR2 = X2[F2_FEATS].corr()
save_table(CORR1.round(2), "task1_feature_correlation", index=True)
save_table(CORR2.round(2), "task2_feature_correlation", index=True)
# [LOAD FIRST] how load correlates with the other features (the TA's question), strongest first
for task, corr, load in [("task1", CORR1, T1_GROUPS["load"]), ("task2", CORR2, T2_GROUPS["load"])]:
    lc = corr[load].drop(index=load)
    save_table(lc.loc[lc.abs().max(axis=1).sort_values(ascending=False).index].round(2),
               f"{task}_load_correlation", index=True)


# [LOAD FIRST] the effect of load in one table: load alone vs the baselines, and the full model with vs without load
def load_effect(R, S, model, metrics, baselines):
    rows = []
    for name, step in [(b, "-") for b in baselines] + [(model, LOAD_ONLY), (model, PRE_LOAD), (model, FULL)]:
        row = S[(S["model"] == name) & (S["features"] == step)].iloc[0]
        rows.append({"model": name, "features": step, **{m: row[f"pooled {m}"] for m in metrics}})
    out = pd.DataFrame(rows)
    a = R[(R["model"] == model) & (R["features"] == PRE_LOAD)].set_index("fold")
    b = R[(R["model"] == model) & (R["features"] == FULL)].set_index("fold")
    better = {m: int((b[m] > a[m]).sum()) if m in ("macro_f1", "auc_loss_5s") else int((b[m] < a[m]).sum())
              for m in metrics}
    count = {"model": model, "features": f"test matches where adding load helps (of {len(a)})", **better}
    return pd.concat([out, pd.DataFrame([count])], ignore_index=True)


save_table(pd.concat([load_effect(R1, S1, m, ["macro_f1", "switch_mae", "auc_loss_5s"], ["persistence", "mean switches"])
                      .assign(task="1") for m in ("ridge", "hazard")]
                     + [load_effect(R2, S2, "ridge", ["mae_0_10s", "mae_10_20s", "mae_20_30s", "mae_30_40s", "mae_0_40s"],
                                    ["persistence", "mean home share"]).assign(task="2")]).round(4), "load_effect")


# %% figures
def plot_corr(corr, title, name):
    fig, ax = plt.subplots(figsize=(0.55 * len(corr) + 3, 0.5 * len(corr) + 2.5))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(corr.iloc[i, j]) > 0.6 else "black")
    fig.colorbar(im, ax=ax, shrink=0.7)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{name}.png", dpi=150)
    plt.close(fig)


plot_corr(CORR1, "Task 1 features: correlation", "fig_task1_correlation")
plot_corr(CORR2, "Task 2 features: correlation", "fig_task2_correlation")


def best_linear(S, metric, lower):
    s = S[(S["features"] == FULL) & S["model"].isin(LINEAR_MODELS)]
    return s.sort_values(metric, ascending=lower)["model"].iloc[0]


# task 1: macro F1 by second of the horizon (test windows pooled)
lin1 = best_linear(S1, "pooled macro_f1", lower=False)
curves = [("persistence", "-"), ("mean switches", "-"), (lin1, LOAD_ONLY), (lin1, PRE_LOAD), (lin1, FULL),
          ("ridge, tuned rule", FULL), ("hazard", FULL), ("hazard, tuned rule", FULL)]
fig, ax = plt.subplots(figsize=(8, 4.5))
for name, step in curves:
    idx = np.concatenate([p[0] for p in POOLED1[(name, step)]])
    lab = np.vstack([p[1] for p in POOLED1[(name, step)]])
    f1s = [macro_f1(Y[idx][:, b * BLOCK:(b + 1) * BLOCK], lab[:, b * BLOCK:(b + 1) * BLOCK]) for b in range(N_BLOCKS)]
    ax.plot(range(1, N_BLOCKS + 1), f1s, label=name if step == "-" else f"{name}, {step}",
            ls="--" if step == "-" else "-")
ax.set(xlabel="seconds after the cutoff", ylabel="macro F1 (test matches)", title="Task 1: macro F1 by horizon")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_task1_by_horizon.png", dpi=150)
plt.close(fig)

# task 1: coefficients of the full model (Ridge on block shares, hazard)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
for ax, kind, xlabel in [(axes[0], "ridge", "Ridge: effect on the share of the block kept (per sd)"),
                         (axes[1], "hazard", "Hazard: effect on the log-odds of a switch (per sd)")]:
    c = coef1[coef1["model"] == kind].set_index("feature").loc[F1_FEATS]
    ax.barh(range(len(c)), c["coef mean"], xerr=c["coef sd"], color="#4C72B0")
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks(range(len(c)), c.index)
    ax.set_xlabel(xlabel, fontsize=9)
axes[0].invert_yaxis()
fig.suptitle("Task 1: coefficients of the full model (mean ± sd over test matches)")
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_task1_coefficients.png", dpi=150)
plt.close(fig)

# task 2: MAE by second of the horizon
lin2 = best_linear(S2, "pooled mae_0_40s", lower=True)
curves = [("persistence", "-"), ("mean home share", "-"), (lin2, LOAD_ONLY), (lin2, PRE_LOAD), (lin2, FULL)]
fig, ax = plt.subplots(figsize=(8, 4.5))
for name, step in curves:
    parts = POOLED2[(name, step)]
    idx = np.concatenate([p[0] for p in parts])
    pred = np.repeat(np.clip(np.vstack([p[1] for p in parts]), 0, 1), SAMPLES_PER_BLOCK, axis=1)
    err = np.abs(pred - V[idx]).reshape(len(idx), N_BLOCKS, SAMPLES_PER_BLOCK).mean(axis=(0, 2)) * 100
    ax.plot(range(1, N_BLOCKS + 1), err, label=name if step == "-" else f"{name}, {step}",
            ls="--" if step == "-" else "-")
for lo, hi in CONTROL_BANDS[1:]:
    ax.axvline(lo + 0.5, color="lightgrey", lw=0.8)
ax.set(xlabel="seconds after the cutoff", ylabel="MAE (percentage points, test matches)",
       title="Task 2: home Voronoi share, error by horizon")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_task2_by_horizon.png", dpi=150)
plt.close(fig)

# task 2: Ridge coefficients by horizon (full model)
c = np.array(COEF2[("ridge", FULL)]).mean(axis=0)                # (40, features)
fig, ax = plt.subplots(figsize=(10, 0.35 * len(F2_FEATS) + 2))
lim = np.abs(c).max()
im = ax.imshow(c.T, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim,
               extent=[0.5, N_BLOCKS + 0.5, len(F2_FEATS) - 0.5, -0.5])
ax.set_yticks(range(len(F2_FEATS)), F2_FEATS, fontsize=8)
ax.set_xlabel("seconds after the cutoff")
fig.colorbar(im, ax=ax, label="change of home share per sd")
ax.set_title("Task 2: Ridge coefficients by horizon (full model, mean over test matches)")
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_task2_coefficients.png", dpi=150)
plt.close(fig)

# does load help once everything else is known? full without load vs full, on each test match
panels = [(R1, "hazard", "macro_f1", "Task 1 hazard: macro F1 (higher = better)"),
          (R1, "hazard", "switch_mae", "Task 1 hazard: switch MAE (lower = better)"),
          (R1, lin1, "macro_f1", f"Task 1 {lin1}: macro F1 (higher = better)"),
          (R2, lin2, "mae_0_40s", f"Task 2 {lin2}: MAE 0-40 s, pp (lower = better)")]
fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
for ax, (R, name, metric, title) in zip(axes, panels):
    a = R[(R["model"] == name) & (R["features"] == PRE_LOAD)].set_index("fold")[metric]
    b = R[(R["model"] == name) & (R["features"] == FULL)].set_index("fold")[metric]
    for f in a.index:
        ax.plot([0, 1], [a[f], b[f]], marker="o", color="#4C72B0", alpha=0.7)
        ax.text(1.04, b[f], str(f), fontsize=7, va="center")
    ax.set_xticks([0, 1], ["without load", "with load"])
    ax.set_xlim(-0.2, 1.35)
    ax.set_title(title, fontsize=9)
fig.suptitle("Does physical load (effort40) improve the forecast? One line per test match")
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_load_effect.png", dpi=150)
plt.close(fig)

# %% more figures: model comparison across feature steps, examples, switch counts, calibration
STEPS = [s for s, _ in LADDER]
SHORT = ["S0", "S1", "S2", "S3", "S4", "S5"]           # [LOAD FIRST] S0 = load alone
COLORS = {"ols": "#8172B3", "ridge": "#4C72B0", "lasso": "#55A868", "elasticnet": "#C44E52", "hazard": "#DD8452",
          "ridge, tuned rule": "#1B3A6B", "hazard, tuned rule": "#8C4A12", "hazard, trees": "#64B5CD",
          "hazard, trees, tuned rule": "#2A7F8F"}
TEAM_CMAP = ListedColormap(["#4C72B0", "#DD8452"])          # 1 = Home (blue), 2 = Away (orange)


def ladder_plot(S, panels, baselines, models, title, name):
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4))
    for ax, (metric, label) in zip(axes, panels):
        for m in models:
            vals = [S[(S["model"] == m) & (S["features"] == st)][metric].iloc[0] for st in STEPS]
            ax.plot(SHORT, vals, marker="o", label=m, color=COLORS[m])
        for b, ls in zip(baselines, ["--", ":"]):
            v = S.loc[S["model"] == b, metric]
            if len(v) and np.isfinite(v.iloc[0]):
                ax.axhline(v.iloc[0], color="black", ls=ls, lw=1, label=f"baseline: {b}")
        ax.set_title(label, fontsize=9)
        ax.set_xlabel("feature step")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"{title}\nS0 load · S1 + state · S2 + zone & control · S3 + proximity & pressing · S4 + support area · S5 + ball movement "
                 "(test matches pooled)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{name}.png", dpi=150)
    plt.close(fig)


ladder_plot(S1, [("pooled macro_f1", "macro F1 (higher = better)"),
                 ("pooled switch_mae", "switch-count MAE (lower = better)"),
                 ("pooled auc_loss_5s", "AUC: ball lost within 5 s (higher = better)"),
                 ("pooled rmse_blocks", "RMSE of block shares (lower = better)")],
            ["persistence", "mean switches"], LINEAR_MODELS + ["ridge, tuned rule", "hazard", "hazard, tuned rule"],
            "Task 1, possession: models vs baselines", "fig_task1_model_comparison")
ladder_plot(S2, [("pooled mae_0_40s", "MAE 0-40 s, pp (lower = better)"),
                 ("pooled mae_0_10s", "MAE 0-10 s, pp"), ("pooled mae_30_40s", "MAE 30-40 s, pp"),
                 ("pooled rmse", "RMSE, pp")],
            ["persistence", "mean home share"], LINEAR_MODELS,
            "Task 2, home Voronoi share: models vs baselines", "fig_task2_model_comparison")

# task 2: MAE in the four Codabench bands, baselines vs full models
names = [("persistence", "-"), ("mean home share", "-")] + [(m, FULL) for m in LINEAR_MODELS]
fig, ax = plt.subplots(figsize=(9, 4.5))
width = 0.8 / len(names)
for j, (name, step) in enumerate(names):
    row = S2[(S2["model"] == name) & (S2["features"] == step)].iloc[0]
    vals = [row[f"pooled mae_{lo}_{hi}s"] for lo, hi in CONTROL_BANDS]
    ax.bar(np.arange(len(CONTROL_BANDS)) + j * width - 0.4 + width / 2, vals, width,
           label=name if step == "-" else f"{name} (full)",
           color="lightgrey" if name == "persistence" else "darkgrey" if step == "-" else COLORS[name])
ax.set_xticks(range(len(CONTROL_BANDS)), [f"{lo}-{hi} s" for lo, hi in CONTROL_BANDS])
ax.set(ylabel="MAE, percentage points (test matches)", title="Task 2: error in the Codabench bands")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_task2_bands.png", dpi=150)
plt.close(fig)


def by_window(pooled, key, item=1):
    parts = pooled[key]
    return dict(zip(np.concatenate([p[0] for p in parts]), np.vstack([p[item] for p in parts])))


# task 1: example windows, observed possession vs forecasts, with the hazard probability of a switch per second
rng = np.random.default_rng(0)
true_sw = switch_counts(Y)
cand = np.flatnonzero((true_sw >= 1) & (true_sw <= 4))
ex = np.sort(rng.choice(cand, size=min(4, len(cand)), replace=False))
series = [("observed", None), ("persistence", by_window(POOLED1, ("persistence", "-"))),
          (f"{lin1}", by_window(POOLED1, (lin1, FULL))),
          ("ridge, tuned rule", by_window(POOLED1, ("ridge, tuned rule", FULL))),
          ("hazard", by_window(POOLED1, ("hazard", FULL))),
          ("hazard, tuned rule", by_window(POOLED1, ("hazard, tuned rule", FULL)))]
hp = dict(zip(np.concatenate([i for i, _ in HAZ1[FULL]]), np.vstack([p for _, p in HAZ1[FULL]])))
fig, axes = plt.subplots(len(ex), 1, figsize=(10, 2.7 * len(ex)), squeeze=False)
for ax, i in zip(axes[:, 0], ex):
    rows_ = np.array([Y[i] if lab is None else lab[i] for _, lab in series])
    ax.imshow(rows_, aspect="auto", cmap=TEAM_CMAP, vmin=1, vmax=2, interpolation="nearest",
              extent=[0, 40, len(rows_) - 0.5, -0.5])
    ax.set_yticks(range(len(rows_)), [s for s, _ in series], fontsize=8)
    ax2 = ax.twinx()
    ax2.plot(np.arange(N_BLOCKS) + 0.5, hp[i], color="black", lw=1.2)
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("hazard: P(switch)\nin each second", fontsize=7)
    ax.set_title(f"{W['match'][i]} {W['half'][i]}, minute {W['minute'][i]:.1f}: {true_sw[i]} switch{'es' if true_sw[i] != 1 else ''} observed",
                 fontsize=9)
axes[-1, 0].set_xlabel("seconds after the cutoff")
fig.legend(handles=[Patch(color="#4C72B0", label="Home has the ball"),
                    Patch(color="#DD8452", label="Away has the ball")],
           loc="upper right", fontsize=8)
fig.suptitle("Task 1: example test windows", fontsize=10)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_task1_examples.png", dpi=150)
plt.close(fig)

# task 2: example windows, observed home share vs forecasts
ex2 = np.sort(rng.choice(np.flatnonzero(OK2), size=min(4, int(OK2.sum())), replace=False))
pred_lin = by_window(POOLED2, (lin2, FULL))
pred_mean = by_window(POOLED2, ("mean home share", "-"))
t5 = np.arange(1, HORIZON // VORONOI_EVERY + 1) * VORONOI_EVERY / FPS
fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), squeeze=False)
for ax, i in zip(axes.ravel(), ex2):
    ax.plot(t5, V[i] * 100, color="black", lw=1.2, label="observed (Voronoi)")
    ax.axhline(C_NOW[i] * 100, color="grey", ls="--", lw=1, label="persistence")
    ax.axhline(pred_mean[i][0] * 100, color="grey", ls=":", lw=1, label="mean home share")
    ax.plot(t5, np.repeat(np.clip(pred_lin[i], 0, 1), SAMPLES_PER_BLOCK) * 100, color=COLORS[lin2], lw=1.5,
            label=f"{lin2} (full)")
    ax.set_title(f"{W['match'][i]} {W['half'][i]}, minute {W['minute'][i]:.1f}, "
                 f"{W['on_ball'][i].lower()} team on the ball", fontsize=9)
    ax.set(xlabel="seconds after the cutoff", ylabel="home share of the pitch (%)")
axes[0, 0].legend(fontsize=7)
fig.suptitle("Task 2: example test windows", fontsize=10)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_task2_examples.png", dpi=150)
plt.close(fig)

# task 1: distribution of the number of switches in a window, observed vs predicted
fig, ax = plt.subplots(figsize=(7, 4.2))
bins = np.arange(0, max(12, true_sw.max() + 2)) - 0.5
ax.hist(true_sw, bins=bins, histtype="stepfilled", color="lightgrey", label="observed")
for name, step in [("mean switches", "-"), (lin1, FULL), ("ridge, tuned rule", FULL), ("hazard", FULL),
                   ("hazard, tuned rule", FULL)]:
    lab = by_window(POOLED1, (name, step))
    ax.hist(switch_counts(np.array([lab[i] for i in range(len(W)) if i in lab])), bins=bins, histtype="step",
            lw=1.8, color=COLORS.get(name, "black"), label=name if step == "-" else f"{name} (full)")
ax.set(xlabel="possession switches in the 40 s after the cutoff", ylabel="windows",
       title="Task 1: number of switches, observed vs predicted (test matches)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_task1_switch_counts.png", dpi=150)
plt.close(fig)

# task 1: the two official metrics together (each point = one model with all features, or a baseline)
fig, ax = plt.subplots(figsize=(7.5, 5))
for name in (["persistence", "mean switches"] + LINEAR_MODELS
             + ["ridge, tuned rule", "hazard", "hazard, tuned rule", "hazard, trees", "hazard, trees, tuned rule"]):
    step = "-" if name in ("persistence", "mean switches") else FULL
    row = S1[(S1["model"] == name) & (S1["features"] == step)].iloc[0]
    ax.scatter(row["pooled switch_mae"], row["pooled macro_f1"], s=60, color=COLORS.get(name, "black"),
               marker="s" if step == "-" else "o", zorder=3)
    if name in LINEAR_MODELS and name != "ridge":
        continue                                    # the four linear variants overlap: one label for all
    label = "OLS / Ridge / Lasso / Elastic Net" if name == "ridge" else name
    ax.annotate(label, (row["pooled switch_mae"], row["pooled macro_f1"]), textcoords="offset points",
                xytext=(6, -12 if name == "ridge" else 4), fontsize=8)
ax.set(xlabel="switch-count MAE (lower = better)", ylabel="macro F1 (higher = better)",
       title="Task 1: the two official metrics (test matches pooled)\nbest corner = top left")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_task1_tradeoff.png", dpi=150)
plt.close(fig)


# task 1: calibration of the hazard model, and ROC curves of "ball lost within 5 s"
def roc_curve(y, score):
    order = np.argsort(-score)
    y = y[order]
    tps, fps = np.cumsum(y), np.cumsum(1 - y)
    return np.r_[0, fps / max(fps[-1], 1)], np.r_[0, tps / max(tps[-1], 1)]


fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
idx = np.concatenate([i for i, _ in HAZ1[FULL]])
p = np.vstack([q for _, q in HAZ1[FULL]]).ravel()
yb = SWITCH_BLOCK[idx].ravel()
edges = np.unique(np.quantile(p, np.linspace(0, 1, 11)))
b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
mp = [p[b == k].mean() for k in range(len(edges) - 1)]
ob = [yb[b == k].mean() for k in range(len(edges) - 1)]
lim = max(max(mp), max(ob)) * 1.1
axes[0].plot([0, lim], [0, lim], color="grey", ls="--", lw=1)
axes[0].plot(mp, ob, marker="o", color=COLORS["hazard"])
axes[0].set(xlabel="predicted probability of a switch in a second", ylabel="observed share of seconds with a switch",
            title="Hazard model (full): calibration, deciles", xlim=(0, lim), ylim=(0, lim))
for step, short in zip(STEPS, SHORT):
    parts = POOLED1[("hazard", step)]
    ii = np.concatenate([q[0] for q in parts])
    sc = np.concatenate([q[3] for q in parts])
    fpr, tpr = roc_curve(LOSS_5S[ii], sc)
    axes[1].plot(fpr, tpr, label=f"hazard {short} (AUC {auc(LOSS_5S[ii], sc):.2f})")
axes[1].plot([0, 1], [0, 1], color="grey", ls="--", lw=1)
axes[1].set(xlabel="false positive rate", ylabel="true positive rate", title="Ball lost within 5 s: ROC (test matches)")
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_task1_calibration_roc.png", dpi=150)
plt.close(fig)

# %% final models on all windows (Ridge, full features), coefficients for a NumPy-only predictor (Codabench)
export = {}
for task, X, target, rows_ok, S in [("task1", W[F1_FEATS], F1_TARGET, ALL, S1), ("task2", X2[F2_FEATS], T2_TARGET, OK2, S2)]:
    chosen = S[(S["model"] == "ridge") & (S["features"] == FULL)]["penalty chosen"].iloc[0].split(", ")
    alpha = float(pd.Series([float(v) for v in chosen]).mode().iloc[0])
    model = make_linear("ridge", alpha).fit(X.to_numpy(dtype=float)[rows_ok], target[rows_ok])
    imp, sc, est = model
    export.update({f"{task}_features": np.array(list(X.columns)), f"{task}_median": imp.statistics_,
                   f"{task}_mean": sc.mean_, f"{task}_scale": sc.scale_, f"{task}_coef": est.coef_,
                   f"{task}_intercept": est.intercept_, f"{task}_alpha": alpha})
# [CODABENCH] task 2 features are s * (x - mean of x over all windows) (see X2 above): save those means too
export.update({"task2_centre_names": np.array(SIGNED), "task2_centre_values": W[SIGNED].mean().to_numpy()})
np.savez(OUT_DIR / "final_models.npz", **export)
SUBMISSION_DIR.mkdir(exist_ok=True)
np.savez(SUBMISSION_DIR / "tt2_weights.npz", **export)          # [CODABENCH] weights read by submission/*.py
log(f"Codabench weights written to {SUBMISSION_DIR / 'tt2_weights.npz'}")
# Prediction with NumPy only: x -> NaN to median -> (x - mean) / scale -> x @ coef.T + intercept (40 values).
# Task 1: share kept by the team on the ball per block (>= 0.5 keeps it). Task 2: change of the home share per block.

log(f"done. Tables and figures in {OUT_DIR}")
