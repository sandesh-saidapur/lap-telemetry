"""Lap-level cleaning: decide which laps are usable for physics analysis.

Every rejected lap gets a reason, so the audit table shows exactly why
data was dropped.
"""
from __future__ import annotations

import pandas as pd

# Standard F1 rule: a representative lap must be within 107% of the
# session's fastest representative lap.
LAP_TIME_LIMIT_FACTOR = 1.07


def _all_green(track_status) -> bool:
    """FastF1 TrackStatus is a string of status codes seen during the lap.
    '1' = track clear. Any other code (yellow, SC, VSC, red) means the lap
    is not a free-racing lap."""
    if pd.isna(track_status):
        return False
    s = str(track_status)
    return len(s) > 0 and set(s) == {"1"}


def audit_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Return one row per lap with boolean checks and a `reject_reason`.

    Input is `session.laps` (a FastF1 Laps frame). Output keeps the original
    columns needed downstream plus the audit columns.
    """
    df = pd.DataFrame(laps).copy()

    pit = df["PitInTime"].notna() | df["PitOutTime"].notna()
    green = df["TrackStatus"].map(_all_green)
    deleted = df["Deleted"].fillna(False).astype(bool)
    accurate = df["IsAccurate"].fillna(False).astype(bool)
    has_time = df["LapTime"].notna()
    first_lap = df["LapNumber"] == 1

    # Fastest representative lap sets the 107% reference.
    clean_candidate = has_time & ~pit & green & ~deleted & accurate & ~first_lap
    fastest = df.loc[clean_candidate, "LapTime"].min()
    within_107 = df["LapTime"] <= fastest * LAP_TIME_LIMIT_FACTOR

    reasons = []
    for i in df.index:
        if not has_time[i]:
            r = "no_lap_time"
        elif first_lap[i]:
            r = "lap_1_standing_start"
        elif pit[i]:
            r = "pit_lap"
        elif not green[i]:
            r = "non_green_track_status"
        elif deleted[i]:
            r = "deleted_by_stewards"
        elif not accurate[i]:
            r = "inaccurate_timing_sync"
        elif not within_107[i]:
            r = "over_107pct"
        else:
            r = ""
        reasons.append(r)

    df["reject_reason"] = reasons
    df["valid"] = df["reject_reason"] == ""
    return df


def summarise(audit: pd.DataFrame) -> pd.Series:
    """Count laps by rejection reason (valid laps shown as 'kept')."""
    labels = audit["reject_reason"].replace("", "kept")
    return labels.value_counts().rename("laps")
