#!/usr/bin/env bash
# Build the cleaned dataset for every race used in the analysis.
# Run from the repo root: bash scripts/build_all.sh
set -euo pipefail
PY=.venv/bin/python
$PY scripts/build_dataset.py 2023 Monza R
$PY scripts/build_dataset.py 2023 Bahrain R
$PY scripts/build_dataset.py 2024 Silverstone R
$PY scripts/build_dataset.py 2024 Suzuka R
