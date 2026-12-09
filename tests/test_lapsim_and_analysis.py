import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lapdyn import analysis as A  # noqa: E402
from lapdyn.lapsim import G, MASS, RHO, lap_time  # noqa: E402


def test_constant_corner_speed_matches_closed_form():
    # Circle, radius 100 m, no aero, mu=1.5, very high power so the corner
    # limit is what matters. Speed should be sqrt(mu g R).
    k = np.full(2000, 0.01)
    t, v = lap_time(k, 1.0, (1.5, 1000.0, 0.0, 0.0), return_profile=True)
    expected_v = np.sqrt(1.5 * G * 100.0)
    assert v[len(v) // 2] == pytest.approx(expected_v, rel=0.01)
    assert t == pytest.approx(2 * np.pi * 100.0 / expected_v * (len(k) / (2 * np.pi * 100.0)), rel=0.02)


def test_more_grip_is_never_slower():
    rng = np.random.default_rng(1)
    k = np.abs(rng.normal(0, 0.01, 800))
    slow = lap_time(k, 5.0, (1.4, 700.0, 1.0, 4.0))
    fast = lap_time(k, 5.0, (1.8, 700.0, 1.0, 4.0))
    assert fast <= slow


def test_more_power_is_never_slower_on_straight():
    k = np.zeros(1500)
    base = lap_time(k, 5.0, (1.8, 600.0, 1.0, 4.0))
    more = lap_time(k, 5.0, (1.8, 900.0, 1.0, 4.0))
    assert more < base


def test_downforce_raises_corner_speed():
    k = np.full(1000, 0.01)
    _, v_low = lap_time(k, 1.0, (1.8, 800.0, 1.0, 0.0), return_profile=True)
    _, v_high = lap_time(k, 1.0, (1.8, 800.0, 1.0, 5.0), return_profile=True)
    assert v_high[500] > v_low[500]


def test_corner_naming_orders_by_track_position():
    # Two corners in one race, apexes at ~300 m and ~1200 m, recorded in
    # reverse order in the input; Corner 1 must be the earlier one.
    rows = []
    for lap in range(3):
        rows.append({"race": "r", "Driver": "A", "LapNumber": lap, "apex_m": 1200.0 + lap,
                     "v_min_kmh": 100, "v_entry_kmh": 200, "a_lat_max_g": 3, "brake_peak_g": -4, "brake_frac": 0.5})
        rows.append({"race": "r", "Driver": "A", "LapNumber": lap, "apex_m": 300.0 + lap,
                     "v_min_kmh": 120, "v_entry_kmh": 250, "a_lat_max_g": 2.5, "brake_peak_g": -3, "brake_frac": 0.4})
    named = A.name_corners(pd.DataFrame(rows))
    first = named[named["apex_m"] < 500]["corner"].unique()
    assert list(first) == [1]


def test_braking_regression_recovers_sign():
    rng = np.random.default_rng(0)
    rows = []
    for race in ["a", "b"]:
        for drv in range(6):
            for lap in range(15):
                braking = rng.normal(3.0, 0.4)
                t = 90 - 2.0 * braking + rng.normal(0, 0.2)  # better braking -> faster
                rows.append({"race": race, "Driver": f"{race}{drv}", "LapNumber": lap, "LapTime_s": t,
                             "braking_g": braking, "Compound": "SOFT"})
    feat = pd.DataFrame(rows)
    out = A.braking_regression(feat, n_boot=200)
    assert out["coef"]["braking_g"] == pytest.approx(-2.0, abs=0.2)
    assert out["ci95_lo"]["braking_g"] < -2.0 < out["ci95_hi"]["braking_g"]
