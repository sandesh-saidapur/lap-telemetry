import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lapdyn.clean import _all_green, audit_laps  # noqa: E402
from lapdyn.grid import resample_lap  # noqa: E402


def _tel(distance, time_s, speed, throttle=None, brake=None, gear=None):
    n = len(distance)
    return pd.DataFrame(
        {
            "Distance": distance,
            "Time": pd.to_timedelta(time_s, unit="s"),
            "Speed": speed,
            "Throttle": throttle if throttle is not None else np.full(n, 100.0),
            "Brake": brake if brake is not None else np.zeros(n, dtype=bool),
            "nGear": gear if gear is not None else np.full(n, 7),
        }
    )


def test_constant_speed_gives_linear_time_on_grid():
    # 50 m/s for 100 m -> 2 s; distance and time both sampled every 0.1 s.
    t = np.linspace(0, 2, 21)
    d = 50 * t
    out = resample_lap(_tel(d, t, np.full(21, 180.0)), step_m=10.0)
    assert out["distance_m"].iloc[0] == 0
    assert out["distance_m"].iloc[-1] == pytest.approx(100.0)
    np.testing.assert_allclose(out["time_s"], out["distance_m"] / 50.0, atol=1e-9)
    assert (out["speed_kmh"] == 180.0).all()


def test_non_monotonic_distance_is_tolerated():
    t = np.array([0.0, 1.0, 2.0, 3.0])
    d = np.array([0.0, 10.0, 9.9, 20.0])  # small backwards jitter
    out = resample_lap(_tel(d, t, np.array([100.0, 100, 100, 100])), step_m=5.0)
    assert np.isfinite(out.to_numpy(dtype=float)).all()


def test_missing_column_raises():
    with pytest.raises(KeyError):
        resample_lap(pd.DataFrame({"Distance": [0.0, 1.0]}))


@pytest.mark.parametrize(
    "status, expected",
    [("1", True), ("11", True), ("12", False), ("4", False), (np.nan, False), ("", False)],
)
def test_all_green(status, expected):
    assert _all_green(status) is expected


def _laps(rows):
    df = pd.DataFrame(rows)
    df["LapTime"] = pd.to_timedelta(df["LapTime"], unit="s")
    for col in ("PitInTime", "PitOutTime"):
        if col not in df:
            df[col] = pd.NaT
    return df


def test_audit_reasons():
    laps = _laps(
        [
            {"Driver": "A", "LapNumber": 1, "LapTime": 120.0, "TrackStatus": "1", "Deleted": False, "IsAccurate": True},
            {"Driver": "A", "LapNumber": 2, "LapTime": 90.0, "TrackStatus": "1", "Deleted": False, "IsAccurate": True},
            {"Driver": "A", "LapNumber": 3, "LapTime": 91.0, "TrackStatus": "12", "Deleted": False, "IsAccurate": True},
            {"Driver": "A", "LapNumber": 4, "LapTime": 92.0, "TrackStatus": "1", "Deleted": True, "IsAccurate": True},
            {"Driver": "A", "LapNumber": 5, "LapTime": 93.0, "TrackStatus": "1", "Deleted": False, "IsAccurate": False},
            {"Driver": "A", "LapNumber": 6, "LapTime": 110.0, "TrackStatus": "1", "Deleted": False, "IsAccurate": True},
            {"Driver": "A", "LapNumber": 7, "LapTime": 91.5, "TrackStatus": "1", "Deleted": False, "IsAccurate": True,
             "PitInTime": pd.Timedelta(seconds=1)},
        ]
    )
    audit = audit_laps(laps).set_index("LapNumber")
    assert audit.loc[1, "reject_reason"] == "lap_1_standing_start"
    assert audit.loc[2, "reject_reason"] == ""
    assert audit.loc[3, "reject_reason"] == "non_green_track_status"
    assert audit.loc[4, "reject_reason"] == "deleted_by_stewards"
    assert audit.loc[5, "reject_reason"] == "inaccurate_timing_sync"
    assert audit.loc[6, "reject_reason"] == "over_107pct"  # 110 > 90 * 1.07
    assert audit.loc[7, "reject_reason"] == "pit_lap"
