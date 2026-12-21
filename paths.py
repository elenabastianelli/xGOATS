"""
Locations of the files that are not part of the repository. Every script imports them from here.

Default layout: the external folders sit next to the repository folder.

    parent folder/
      xGOATS/                                 this repository
      Bundesliga-6games-full-project-data/    the six DFL matches (XML; see docs/01-data-and-tasks.md)
      starting_kit_v2/                        the course's Codabench starting kit
      public_data/                            the official public match in Codabench format

Other locations can be set with environment variables, without editing code:

    export XGOATS_DATA_DIR="/path/to/Bundesliga-6games-full-project-data"
    export XGOATS_KIT_DIR="/path/to/starting_kit_v2"
    export XGOATS_PUBLIC_DIR="/path/to/public_data"
    export XGOATS_CODABENCH_DIR="/path/to/data_codabench"     # converted matches (about 300 MB)

The converted matches (data_codabench/) and every output (outputs/) are written inside the repository folder and are
ignored by git. Run `python paths.py` to see which folders are used and whether they exist.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent           # the repository folder
OUTSIDE = ROOT.parent                            # the folder that holds the repository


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
