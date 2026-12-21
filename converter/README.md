# `converter/`: from raw DFL files to the competition format

| Script | What it does |
|---|---|
| `convert_to_codabench.py` | Reads the six DFL matches (positions XML, events XML, match information) and writes each half in the exact format of the course's public data (`data_codabench/<match>/`), together with the official forecasting windows and their targets. About 80 seconds for six matches |
| `check_against_public.py` | Compares the converted J03WMX with the official public data: every array, every window and every target. Prints `CHECK PASSED` when all are identical (rounding differences below 10⁻⁷ are tolerated) |

Notes on the conversion, all checked against the official file:

- DFL "Delete" events are dropped; calculated frames are used only for shots.
- Pitch control targets use the competition's Voronoi definition.
- Forecasting windows follow the official rule: in-play spells of at least 80 seconds, one cutoff per second, 40
  seconds in play before and after each cutoff.

Locations of the input and output folders are set in [`paths.py`](../paths.py). See
[docs/reproducibility.md](../docs/reproducibility.md).
