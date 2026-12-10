"""
Where the files that are not in git live. One place for every script, so the code runs on any teammate's computer.

Convention: the course files sit NEXT TO the repository folder, with their course names. For example:

    Sport Analytics/                          (any parent folder)
      xGOATS/                                 this repository
      Bundesliga-6games-full-project-data/    the six DFL matches (XML), from the team Drive
      starting_kit_v2/                        from the Codabench page (starting_kit_v2.zip)
      public_data/                            from the Codabench page (public_data.zip)

If your folders are elsewhere, set environment variables instead of editing code, e.g. in the terminal:

    export XGOATS_DATA_DIR="$HOME/Library/CloudStorage/GoogleDrive-.../Football Team 3/Bundesliga-6games-full-project-data"
    export XGOATS_KIT_DIR="/path/to/starting_kit_v2"
    export XGOATS_PUBLIC_DIR="/path/to/public_data"

The converted matches (data_codabench/) and every output (outputs/) are written inside final_team_tech/ and ignored
by git. XGOATS_CODABENCH_DIR moves data_codabench/ elsewhere (it is about 300 MB).
Run `python final_team_tech/paths.py` to see which folders are used and whether they exist.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent           # final_team_tech/
REPO = ROOT.parent                               # the repository folder
OUTSIDE = REPO.parent                            # the folder that holds the repository


def _folder(variable, default, fallback_variable=None):
    value = os.environ.get(variable) or (os.environ.get(fallback_variable) if fallback_variable else None)
    return Path(value).expanduser() if value else default


DATA_DIR = _folder("XGOATS_DATA_DIR", OUTSIDE / "Bundesliga-6games-full-project-data", "TT2_DATA_DIR")
KIT_DIR = _folder("XGOATS_KIT_DIR", OUTSIDE / "starting_kit_v2")
PUBLIC_DIR = _folder("XGOATS_PUBLIC_DIR", OUTSIDE / "public_data")
CODABENCH_DIR = _folder("XGOATS_CODABENCH_DIR", ROOT / "data_codabench")

if __name__ == "__main__":
    for name, path in [("six DFL matches", DATA_DIR), ("starting kit", KIT_DIR), ("public data", PUBLIC_DIR),
                       ("converted matches", CODABENCH_DIR)]:
        print(f"{name:18s} {'ok     ' if path.exists() else 'MISSING'} {path}")
