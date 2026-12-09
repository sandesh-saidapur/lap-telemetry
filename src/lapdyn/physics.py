"""Vehicle-dynamics features from resampled lap telemetry.

Inputs are the distance-grid frames from `grid.resample_lap`, extended with
X/Y track position (FastF1 units: 1/10 m). Outputs are:

- curvature (1/m), from the smoothed track path
- lateral acceleration a_lat = v^2 * curvature  (m/s^2)
- longitudinal acceleration a_long = dv/dt       (m/s^2)
- total acceleration |(a_lat, a_long)|, the friction-circle radius

Everything here is in SI units. Positions are converted from 1/10 m.

Caveat: without steering angle, a_lat is inferred from geometry, not
measured. It is only as good as the position smoothing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

G = 9.80665
GLITCH_G = 7.0  # above this lateral load, treat the sample as a position glitch


def _smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average with edge handling; window in samples."""
    window = max(3, int(window) | 1)  # odd
    kernel = np.ones(window) / window
    padded = np.pad(x, window // 2, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def curvature_from_xy(x_m: np.ndarray, y_m: np.ndarray, step_m: float,
                      smooth_m: float = 30.0) -> np.ndarray:
    """Signed curvature (1/m) of a path sampled every `step_m` metres.

    The path is smoothed over `smooth_m` before differentiating. Heading is
    unwrapped, so the sign tells left turns from right turns.
    """
    win = int(round(smooth_m / step_m))
    # Position data has single-sample glitches (jumps of tens of metres).
    # A short median filter removes them before smoothing; without it a
    # jump gives curvature spikes of 100+ g.
    x_clean = median_filter(x_m, size=7, mode="nearest")
    y_clean = median_filter(y_m, size=7, mode="nearest")
    xs = _smooth(x_clean, win)
    ys = _smooth(y_clean, win)
    dx = np.gradient(xs, step_m)
    dy = np.gradient(ys, step_m)
    heading = np.unwrap(np.arctan2(dy, dx))
    return _smooth(np.gradient(heading, step_m), win)


def add_dynamics(lap: pd.DataFrame, step_m: float, smooth_m: float = 30.0,
                 speed_smooth_s: float = 0.5) -> pd.DataFrame:
    """Add curvature, a_lat, a_long and a_total to one resampled lap.

    `lap` needs distance_m, time_s, speed_kmh, X, Y (X/Y in 1/10 m).
    """
    out = lap.copy()
    v = out["speed_kmh"].to_numpy(float) / 3.6
    t = out["time_s"].to_numpy(float)

    # Time-based speed derivative: smooth speed over ~0.5 s before differencing.
    dt = np.median(np.diff(t)) if len(t) > 1 else step_m / max(v.mean(), 1.0)
    win_t = max(3, int(round(speed_smooth_s / max(dt, 1e-6))))
    v_s = _smooth(v, win_t)
    a_long = np.gradient(v_s, t) if len(t) > 1 else np.zeros_like(v)

    x = out["X"].to_numpy(float) / 10.0
    y = out["Y"].to_numpy(float) / 10.0
    kappa = curvature_from_xy(x, y, step_m, smooth_m)
    a_lat = v_s**2 * kappa

    # Road cars and F1 cars do not sustain more than ~6 g laterally. Anything
    # above GLITCH_G comes from position-data glitches, not from grip, so
    # it is set to NaN and flagged rather than used.
    a_lat_g = a_lat / G
    glitch = np.abs(a_lat_g) > GLITCH_G
    a_lat = np.where(glitch, np.nan, a_lat)

    out["speed_ms"] = v_s
    out["curvature_1pm"] = kappa
    out["a_lat_ms2"] = a_lat
    out["a_long_ms2"] = a_long
    out["a_total_ms2"] = np.hypot(a_lat, a_long)
    out["a_lat_g"] = a_lat / G
    out["a_long_g"] = a_long / G
    out["pos_glitch"] = glitch
    return out


def friction_envelope(a_lat_g: np.ndarray, a_long_g: np.ndarray,
                      bin_width_g: float = 0.1, lat_max_g: float = 6.0) -> pd.DataFrame:
    """Upper envelope of the g-g diagram, per lateral-acceleration bin.

    For each bin of |a_lat| we report the most positive a_long (traction
    limit), the most negative a_long (braking limit), and the largest total
    acceleration. Empty bins are NaN.
    """
    a_lat_g = np.asarray(a_lat_g, float)
    a_long_g = np.asarray(a_long_g, float)
    ok = np.isfinite(a_lat_g) & np.isfinite(a_long_g)
    a_lat_g, a_long_g = a_lat_g[ok], a_long_g[ok]
    bins = np.arange(0.0, lat_max_g + bin_width_g, bin_width_g)
    idx = np.digitize(np.abs(a_lat_g), bins) - 1
    rows = []
    for i in range(len(bins) - 1):
        m = idx == i
        if not m.any():
            rows.append((bins[i] + bin_width_g / 2, np.nan, np.nan, np.nan, 0))
            continue
        al = a_long_g[m]
        tot = np.hypot(a_lat_g[m], al)
        rows.append((bins[i] + bin_width_g / 2, al.max(), al.min(), tot.max(), int(m.sum())))
    return pd.DataFrame(
        rows, columns=["a_lat_g", "max_long_g", "min_long_g", "max_total_g", "n"]
    )
