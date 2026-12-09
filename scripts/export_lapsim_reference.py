"""Export reference inputs and Python outputs for the MATLAB port check.

Writes matlab/reference/curvature.csv (the input track) and
matlab/reference/expected.json (theta, ds, lap time from Python, and a few
speed samples). matlab/check_against_python.m reads both and compares.

Usage: .venv/bin/python scripts/export_lapsim_reference.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lapdyn.lapsim import lap_time  # noqa: E402

OUT = REPO / "matlab" / "reference"
OUT.mkdir(parents=True, exist_ok=True)

ds = 5.0
s = np.arange(0.0, 1200 * ds, ds)
# Deterministic test track: two slow corners, one fast bend, straights between.
curv = (0.012 * np.exp(-((s - 1500) / 120) ** 2)
        - 0.010 * np.exp(-((s - 3800) / 90) ** 2)
        + 0.004 * np.sin(2 * np.pi * s / 900.0))
theta = (1.8, 750.0, 1.0, 4.5)  # mu, kW, CdA, ClA

t, v = lap_time(curv, ds, theta, return_profile=True)
np.savetxt(OUT / "curvature.csv", curv, fmt="%.12e")
expected = {
    "ds_m": ds,
    "theta": list(theta),
    "lap_time_s": t,
    "speed_ms_every_100": [float(x) for x in v[::20]],
    "tolerance_s": 1e-6,
}
(OUT / "expected.json").write_text(json.dumps(expected, indent=2))
print(f"lap time {t:.6f} s, wrote {OUT.relative_to(REPO)}/")
