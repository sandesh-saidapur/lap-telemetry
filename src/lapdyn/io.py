"""Loading F1 sessions through FastF1, with a local on-disk cache."""
from __future__ import annotations

from pathlib import Path

import fastf1

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = REPO_ROOT / "data" / "cache"


def enable_cache(path: Path | str = DEFAULT_CACHE) -> Path:
    """Point FastF1 at a local cache so each session is downloaded once."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(path))
    return path


def load_session(year: int, gp: str, session: str = "R"):
    """Load laps, car telemetry and position data for one session.

    `gp` is an event name or round number as FastF1 accepts it, e.g. "Monza".
    `session` is "R" (race), "Q" (qualifying), "FP1", ...
    """
    s = fastf1.get_session(year, gp, session)
    s.load(laps=True, telemetry=True, weather=False, messages=False)
    return s
