"""
Runs the final models (folder submission/) on the official public match with the course's Codabench starting kit,
exactly as the Codabench server does, and prints the scores. It takes about two minutes, trains nothing and changes
no file of the repository: results are written to outputs/run_public_match/.

Requirements (see docs/reproducibility.md):
  - Python 3.11 with numpy 2.2.6 and PyYAML 6.0.3 (the starting kit's requirements.txt);
  - the starting-kit folder (starting_kit_v2) and the public-data folder (public_data).

Usage, from the repository root:
  python run_public_match.py                                    (both folders next to the repository, see paths.py)
  python run_public_match.py --kit PATH/TO/starting_kit_v2 --data PATH/TO/public_data
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEEDED = ["forecast_model.py", "control_model.py", "event_model.py", "two_step.py", "tt2_features.py",
          "t1_extra_features.py", "t1_football_features.py", "t2_extra.py", "newfeat.py", "phase8_features.py",
          "final_weights.npz", "motion2_coef.npz", "task1_two_step.npz", "task1_extra4.npz", "task1_twopart.npz"]


def step(n, text):
    print(f"\nStep {n}/4: {text}", flush=True)


def stop(text):
    print(f"\n  PROBLEM: {text}\n  Nothing was run. See docs/reproducibility.md.")
    sys.exit(1)


p = argparse.ArgumentParser(description="Run the final models on the public match (about two minutes).")
sys.path.insert(0, str(HERE))
from paths import KIT_DIR, PUBLIC_DIR  # noqa: E402  (folders outside the repository: see paths.py)
p.add_argument("--kit", default=str(KIT_DIR), help="folder of the course's starting kit")
p.add_argument("--data", default=str(PUBLIC_DIR), help="folder of the public match data")
a = p.parse_args()
kit, data = Path(a.kit).resolve(), Path(a.data).resolve()
sub, out = HERE / "submission", HERE / "outputs" / "run_public_match"

step(1, "checking Python and the libraries")
try:
    import numpy
    import yaml
except ImportError as e:
    stop(f"a library is missing ({e.name}). Install requirements.txt.")
print(f"  Python {sys.version.split()[0]}, numpy {numpy.__version__}, PyYAML {yaml.__version__}")
if sys.version_info[:2] != (3, 11) or numpy.__version__ != "2.2.6":
    print("  Note: Codabench uses Python 3.11 and numpy 2.2.6. Other versions usually work, but scores may differ slightly.")

step(2, "checking the folders")
if not (kit / "student.py").exists():
    stop(f"the starting kit was not found at {kit}. Use --kit to give its location.")
if not (data / "manifest.json").exists():
    stop(f"the public data was not found at {data}. Use --data to give its location.")
missing = [f for f in NEEDED if not (sub / f).exists()]
if missing:
    stop(f"these files are missing from submission/: {', '.join(missing)}")
print(f"  starting kit: {kit}\n  public data:  {data}\n  models:       {sub} ({len(NEEDED)} files, all present)")

step(3, "running the final models on the public match, as Codabench does (about two minutes)")
run = subprocess.run([sys.executable, str(kit / "student.py"), "evaluate", "--data", str(data),
                      "--submission", str(sub), "--out", str(out)], capture_output=True, text=True)
if run.returncode != 0:
    print(run.stdout[-2000:], run.stderr[-2000:])
    stop("the starting kit reported an error (shown above).")
s = json.loads((out / "scores" / "scores.json").read_text())

step(4, "scores on the public match")
print(f"""
  Task 1, possession
    Macro F1 ................................ {s['macro_f1']:.3f}   (higher is better)
    Switch-count MAE ........................ {s['switch_count_mae']:.2f}    (lower is better)
  Task 2, pitch control: mean absolute error in percentage points (lower is better)
    0-10 s {s['control_mae_0_10']:.2f} | 10-20 s {s['control_mae_10_20']:.2f} | 20-30 s {s['control_mae_20_30']:.2f} | 30-40 s {s['control_mae_30_40']:.2f}
  (shot_points and foul_points in the file below belong to the optional Task 3, answered with the official baseline.)

  Full scores: {out / 'scores' / 'scores.json'}

  Caution: the public match (J03WMX) is one of the six matches used for training, so these scores are in-sample and
  only show that the package runs. Out-of-sample results (leave-one-match-out and the hidden test match) are reported
  in README.md and docs/.
""")
