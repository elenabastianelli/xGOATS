"""
[TWO-STEP, 12 Dec] Build one Codabench zip per Task 1 variant, and check each one with the kit's own programs.

Every package has the same code (submission/*.py); task1_two_step.npz says which variant it is (weights from
pipeline/train_two_step.py). Task 2 weights (final_weights.npz): submission/final_weights.npz for the 6-match packages,
outputs/final_weights_without_J03WPY.npz (pipeline/train_v4_models.py --exclude J03WPY) for the packages without J03WPY, so
that both tasks are scored fairly on the Model Testing match.
  outputs/packages/<variant>.zip                   trained on all 6 matches   -> Final Evaluation (16-18 Dec)
  outputs/packages/<variant>_without_J03WPY.zip    trained without J03WPY     -> Model Testing (scores J03WPY)
Checks: the kit's ingestion + scoring on the public match J03WMX (in-sample for the 6-match packages: it only shows the
package runs) and, for the packages trained without J03WPY, on J03WPY: the score the Model Testing leaderboard should
show (10 Dec: two leaderboard rows reproduced exactly this way).
13 Dec: also the 4 "_plus" variants (4 football variables more in part A; t1_football_features.py is in every package).
14 Dec: also pca_role_load_plus_momentum (v4: + the momentum of the match; with the v4 final_weights.npz, Task 2 has
tempo_5min). The v4 zips with comment-free code are outputs/packages/submission_final_v4.zip / submission_test_v4.zip.
Run from the repository root (Python 3.11 + the kit's requirements):  python experiments/task1_make_variant_packages.py [variant ...]
(no variant = all 9; e.g. "python experiments/task1_make_variant_packages.py pca_role_load_plus" builds only that one, both zips)
"""
import importlib.util
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paths import CODABENCH_DIR, KIT_DIR, PUBLIC_DIR  # noqa: E402

SUB = ROOT / "submission"
FILES = ["forecast_model.py", "control_model.py", "event_model.py", "tt2_features.py", "t1_extra_features.py",
         "t1_football_features.py", "two_step.py", "final_weights.npz"]
VARIANTS = ["pca_role_load", "pca_role_noload", "full_role_load", "full_role_noload"]
VARIANTS += [f"{v}_plus" for v in VARIANTS]
VARIANTS += ["pca_role_load_plus_momentum"]                                 # v4, 14 Dec
OUT = ROOT / "outputs" / "packages"
_s = importlib.util.spec_from_file_location("kit_scoring", KIT_DIR / "scoring_program" / "scoring.py")
kit_scoring = importlib.util.module_from_spec(_s); _s.loader.exec_module(kit_scoring)


def run_kit(sub, data, out):
    """The kit's ingestion program, as Codabench runs it, then the kit's metrics. The public match is scored by the
    kit's scoring program; our converted matches have no Task 3 windows, so there Tasks 1-2 go through the kit's own
    metrics() with Task 3 left empty (as in evaluation_harness.py)."""
    subprocess.run([sys.executable, str(KIT_DIR / "ingestion_program" / "ingestion.py"), "--input-dir", str(data),
                    "--submission-dir", str(sub), "--output-dir", str(out / "predictions")], check=True,
                   capture_output=True)
    if (data / "reference" / "task3_firstHalf.npz").exists():
        subprocess.run([sys.executable, str(KIT_DIR / "scoring_program" / "scoring.py"), "--reference-dir",
                        str(data / "reference"), "--prediction-dir", str(out / "predictions"), "--output-dir",
                        str(out / "scores")], check=True, capture_output=True)
        return json.loads((out / "scores" / "scores.json").read_text())
    halves = json.loads((data / "manifest.json").read_text())["halves"]
    y, p = {}, {}
    for task in ("task1", "task2"):
        ref = [np.load(data / "reference" / f"{task}_{h}.npz") for h in halves]
        pred = [np.load(out / "predictions" / f"{task}_{h}.npz") for h in halves]
        assert all((r["sample_ids"] == q["sample_ids"]).all() for r, q in zip(ref, pred))
        y[task] = np.concatenate([r["target"] for r in ref]); p[task] = np.concatenate([q["prediction"] for q in pred])
    y["task3"] = p["task3"] = np.zeros((len(y["task1"]), 2), dtype=int)
    return {k: v for k, v in kit_scoring.metrics(y, p).items() if not k.endswith("_points")}


def holdout_input(match):
    """A Codabench-like input folder for a converted match (the kit expects a task3 key in the manifest)."""
    inp = OUT / "_data" / match
    if not inp.exists():
        inp.mkdir(parents=True)
        man = json.loads((CODABENCH_DIR / match / "manifest.json").read_text())
        man["windows"].setdefault("task3", [])
        (inp / "manifest.json").write_text(json.dumps(man))
        for f in [*(f"{h}.npz" for h in man["halves"]), "reference"]:
            (inp / f).symlink_to(CODABENCH_DIR / match / f)
    return inp


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    VARIANTS = [v for v in VARIANTS if v in sys.argv[1:]] or VARIANTS
    for v in VARIANTS:                                  # 13 Dec: remove only this script's own folders and zips;
        for suffix in ("", "_without_J03WPY"):          # other files in outputs/packages/ (e.g. hand-made zips) stay
            shutil.rmtree(OUT / (v + suffix), ignore_errors=True)
            (OUT / f"{v + suffix}.zip").unlink(missing_ok=True)
    report = {}
    for v in VARIANTS:
        for suffix in ("", "_without_J03WPY"):
            name = v + suffix
            folder = OUT / name / "submission"
            folder.mkdir(parents=True)
            for f in FILES:
                shutil.copy(SUB / f, folder / f)
            if suffix:                                  # Task 2 also trained without J03WPY
                shutil.copy(ROOT / "outputs" / f"final_weights{suffix}.npz", folder / "final_weights.npz")
            shutil.copy(ROOT / "outputs" / "two_step" / f"{name}.npz", folder / "task1_two_step.npz")
            with zipfile.ZipFile(OUT / f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as z:   # = student.py package
                for f in sorted(folder.iterdir()):
                    z.write(f, f.name)
            s = {"J03WMX (public)": run_kit(folder, PUBLIC_DIR, OUT / name / "public")}
            if suffix:
                s["J03WPY (Model Testing)"] = run_kit(folder, holdout_input("J03WPY"), OUT / name / "J03WPY")
            report[name] = s
            line = "  ".join(f"{k}: F1 {x['macro_f1']:.4f} MAE {x['switch_count_mae']:.3f}" for k, x in s.items())
            print(f"{name:32s} {line}", flush=True)
    old = json.loads((OUT / "packages.json").read_text()) if (OUT / "packages.json").exists() else {}
    (OUT / "packages.json").write_text(json.dumps({**old, **report}, indent=1))
    print(f"\nzips in {OUT.relative_to(ROOT)}/")
