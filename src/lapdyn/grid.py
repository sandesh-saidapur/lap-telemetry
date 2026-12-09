"""Resample one lap's telemetry onto a fixed distance grid.

Input frames come from FastF1's `Lap.get_telemetry()`, which merges car data
(speed, throttle, brake, gear) with position data and adds a `Distance`
column (metres, integrated from speed) and a `Time` column (time since
the start of the lap as a timedelta).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CHANNELS = ("Speed", "Throttle", "Brake", "nGear")


def resample_lap(tel: pd.DataFrame, step_m: float = 5.0) -> pd.DataFrame:
    """Return a frame on a grid 0, step, 2*step, ... up to the lap distance.

    Columns: distance_m, time_s, speed_kmh, throttle_pct, brake, gear.
    """
    needed = {"Distance", "Time", *CHANNELS}
    missing = needed - set(tel.columns)
    if missing:
        raise KeyError(f"telemetry is missing columns: {sorted(missing)}")

    # Track position is optional: needed for curvature, but not for speed-only work.
    position = [c for c in ("X", "Y") if c in tel.columns]
    df = tel[["Distance", "Time", *CHANNELS, *position]].dropna(subset=["Distance", "Time"]).copy()
    d = df["Distance"].to_numpy(float)
    t = df["Time"].dt.total_seconds().to_numpy(float)

    # Distance must be non-decreasing for interpolation; enforce it, then
    # drop repeated distances (keep the first sample at each distance).
    d = np.maximum.accumulate(d)
    d, uniq = np.unique(d, return_index=True)
    t = t[uniq]
    sub = df.iloc[uniq]

    grid = np.arange(0.0, d[-1] + 1e-9, step_m)

    def interp(values: np.ndarray) -> np.ndarray:
        return np.interp(grid, d, values)

    out = pd.DataFrame(
        {
            "distance_m": grid,
            "time_s": interp(t - t[0]),
            "speed_kmh": interp(sub["Speed"].to_numpy(float)),
            "throttle_pct": interp(sub["Throttle"].to_numpy(float)),
            # Brake is boolean; interpolating gives a fraction, so a point
            # between a brake-on and brake-off sample reads as partly braking.
            "brake": interp(sub["Brake"].astype(float).to_numpy()),
            "gear": np.round(interp(sub["nGear"].to_numpy(float))).astype(int),
        }
    )
    for c in position:  # X, Y kept in FastF1 units (1/10 m)
        out[c] = interp(sub[c].to_numpy(float))
    return out
