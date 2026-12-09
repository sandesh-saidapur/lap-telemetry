import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lapdyn.physics import G, add_dynamics, curvature_from_xy, friction_envelope  # noqa: E402


def _circle_lap(radius_m=100.0, v_ms=20.0, step_m=1.0, n_turns=1.0):
    """Synthetic constant-speed circle, sampled every step_m metres."""
    circ = 2 * np.pi * radius_m * n_turns
    s = np.arange(0, circ, step_m)
    theta = s / radius_m
    x = radius_m * np.cos(theta) * 10.0  # FastF1 units (1/10 m)
    y = radius_m * np.sin(theta) * 10.0
    t = s / v_ms
    return pd.DataFrame(
        {
            "distance_m": s,
            "time_s": t,
            "speed_kmh": np.full(len(s), v_ms * 3.6),
            "X": x,
            "Y": y,
        }
    ), step_m


def test_circle_curvature_and_lateral_accel():
    lap, step = _circle_lap()
    out = add_dynamics(lap, step_m=step, smooth_m=10.0)
    mid = out.iloc[len(out) // 4: 3 * len(out) // 4]  # avoid smoothing edges
    assert np.median(np.abs(mid["curvature_1pm"])) == pytest.approx(0.01, rel=0.02)
    assert np.median(mid["a_lat_ms2"].abs()) == pytest.approx(4.0, rel=0.02)
    assert np.median(np.abs(mid["a_long_ms2"])) < 0.05  # constant speed


def test_straight_has_zero_curvature():
    s = np.arange(0, 200.0, 1.0)
    lap = pd.DataFrame(
        {"distance_m": s, "time_s": s / 50.0, "speed_kmh": np.full(len(s), 180.0),
         "X": s * 10.0, "Y": np.zeros(len(s))}
    )
    out = add_dynamics(lap, step_m=1.0)
    assert np.abs(out["curvature_1pm"].iloc[10:-10]).max() < 1e-6


def test_braking_gives_negative_long_accel():
    # Speed falls linearly from 40 to 20 m/s over 10 s on a straight.
    t = np.arange(0, 10.0, 0.1)
    v = 40 - 2 * t
    s = np.cumsum(v) * 0.1
    lap = pd.DataFrame(
        {"distance_m": s, "time_s": t, "speed_kmh": v * 3.6,
         "X": s * 10.0, "Y": np.zeros(len(t))}
    )
    out = add_dynamics(lap, step_m=1.0, speed_smooth_s=0.3)
    assert out["a_long_ms2"].iloc[5:-5].median() == pytest.approx(-2.0, abs=0.1)


def test_friction_envelope_picks_max_and_min():
    a_lat = np.array([0.05, 0.05, 0.55])
    a_long = np.array([0.3, -1.0, -0.5])
    env = friction_envelope(a_lat, a_long, bin_width_g=0.1, lat_max_g=1.0)
    row = env[env["n"] > 0].iloc[0]
    assert row["max_long_g"] == pytest.approx(0.3)
    assert row["min_long_g"] == pytest.approx(-1.0)
    assert row["max_total_g"] == pytest.approx(np.hypot(0.05, 1.0))
