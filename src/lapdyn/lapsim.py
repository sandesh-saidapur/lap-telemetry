"""Point-mass lap-time simulator.

Standard two-pass method on a distance grid:

1. Corner speed limit from the friction circle, including downforce:
       v_corner(s)^2 = mu * g / (|k| * (1 - mu * rho * ClA / (2 m |k|)))
   (k = curvature). Straights get a top-speed cap from drag and power.
2. Forward pass: accelerate as far as power and the friction circle allow.
   Backward pass: brake as hard as the friction circle allows.
   The lap speed is the minimum of the two, capped at v_corner.

Parameters (theta): mu (peak tyre friction), P (engine power, kW),
CdA (drag area, m^2), ClA (downforce area, m^2). Mass, air density and
rolling resistance are fixed. This is a model of the car's grip and
power, not a full vehicle simulation: no tyre wear, fuel burn, suspension
or traffic.
"""
from __future__ import annotations

import numpy as np

G = 9.80665
RHO = 1.2          # air density, kg/m^3
CRR = 0.015        # rolling resistance coefficient
ETA = 0.9          # drivetrain efficiency
MASS = 798.0       # kg, approximate 2023-24 minimum weight with driver
V_CAP = 110.0      # m/s, safety cap (~396 km/h)


def _top_speed_cap(P_w: float, CdA: float) -> float:
    """Speed where power equals drag plus rolling resistance (bisection)."""
    lo, hi = 1.0, V_CAP
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        surplus = ETA * P_w - (0.5 * RHO * CdA * mid**3 + CRR * MASS * G * mid)
        if surplus > 0:
            lo = mid
        else:
            hi = mid
    return lo


def lap_time(curv_1pm: np.ndarray, ds_m: float, theta, return_profile: bool = False):
    """Lap time (s) for curvature samples `curv_1pm` on a grid of step `ds_m`.

    `theta` = (mu, P_kw, CdA, ClA). Curvature is the absolute value of the
    track curvature; the sign does not matter for grip.
    """
    mu, P_kw, CdA, ClA = theta
    P_w = P_kw * 1000.0
    n_lap = len(curv_1pm)
    # A lap is a loop: simulate two laps so the start-finish speed is the
    # steady state from the previous lap, then time only the second lap.
    k = np.maximum(np.abs(np.concatenate([curv_1pm, curv_1pm])), 1e-6)

    # Corner limit with downforce (closed form of the fixed point).
    denom = 1.0 - mu * RHO * ClA / (2.0 * MASS * k)
    v_corner = np.where(denom > 0, np.sqrt(mu * G / (k * np.maximum(denom, 1e-9))), V_CAP)
    v_corner = np.minimum(v_corner, V_CAP)
    v_corner = np.minimum(v_corner, _top_speed_cap(P_w, CdA))

    n = len(k)
    v_f = np.empty(n)
    v_b = np.empty(n)
    v_f[0] = v_corner[0]
    v_b[-1] = v_corner[-1]

    # Forward pass (acceleration).
    for i in range(n - 1):
        v = max(v_f[i], 1.0)
        down = 0.5 * RHO * ClA * v * v / MASS
        a_grip = mu * (G + down)
        a_lat = v * v * k[i]
        a_long_avail = np.sqrt(max(a_grip * a_grip - a_lat * a_lat, 0.0))
        a_engine = ETA * P_w / (MASS * v)
        drag = 0.5 * RHO * CdA * v * v / MASS + CRR * G
        a = min(a_long_avail, a_engine) - drag
        v_next_sq = v_f[i] ** 2 + 2.0 * a * ds_m
        v_f[i + 1] = min(np.sqrt(max(v_next_sq, 0.0)), v_corner[i + 1])

    # Backward pass (braking).
    for i in range(n - 1, 0, -1):
        v = max(v_b[i], 1.0)
        down = 0.5 * RHO * ClA * v * v / MASS
        a_grip = mu * (G + down)
        a_lat = v * v * k[i]
        a_long_avail = np.sqrt(max(a_grip * a_grip - a_lat * a_lat, 0.0))
        drag = 0.5 * RHO * CdA * v * v / MASS + CRR * G
        a_dec = a_long_avail + drag
        v_prev_sq = v_b[i] ** 2 + 2.0 * a_dec * ds_m
        v_b[i - 1] = min(np.sqrt(max(v_prev_sq, 0.0)), v_corner[i - 1])

    v = np.minimum(np.minimum(v_f, v_b), v_corner)
    v = np.maximum(v, 1.0)
    dt = 2.0 * ds_m / (v[:-1] + v[1:])
    # Time for the second lap only: samples n_lap..2*n_lap-1.
    t = float(dt[n_lap:].sum())
    if return_profile:
        return t, v[n_lap:n_lap + n_lap]
    return t
