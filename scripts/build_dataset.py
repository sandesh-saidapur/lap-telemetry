"""Build the cleaned, distance-aligned lap dataset for one session.

Usage (from the repo root):
    .venv/bin/python scripts/build_dataset.py 2023 Monza R

Writes:
    data/processed/<year>_<gp>_<session>_laps.csv     one row per kept lap
    data/processed/<year>_<gp>_<session>_resampled.parquet   distance-grid samples
    data/processed/<year>_<gp>_<session>_audit.csv    every lap and why it was kept/dropped

Raw FastF1 data is cached under data/cache and is not meant to be committed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lapdyn.clean import audit_laps, summarise  # noqa: E402
from lapdyn.grid import resample_lap  # noqa: E402
from lapdyn.io import DEFAULT_CACHE, REPO_ROOT, enable_cache, load_session  # noqa: E402

OUT_DIR = REPO_ROOT / "data" / "processed"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("year", type=int)
    p.add_argument("gp")
    p.add_argument("session", nargs="?", default="R")
    p.add_argument("--step", type=float, default=5.0, help="grid step in metres")
    args = p.parse_args()

    enable_cache(DEFAULT_CACHE)
    s = load_session(args.year, args.gp, args.session)
    tag = f"{args.year}_{args.gp.replace(' ', '_')}_{args.session}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    audit = audit_laps(s.laps)
    audit.insert(0, "Event", s.event["EventName"])
    audit.insert(1, "Session", args.session)
    audit.to_csv(OUT_DIR / f"{tag}_audit.csv", index=False)
    print("Lap audit:")
    print(summarise(audit).to_string())

    kept = audit[audit["valid"]]
    frames, meta = [], []
    for _, row in kept.iterrows():
        lap = s.laps.loc[row.name]
        try:
            tel = lap.get_telemetry()
        except Exception as exc:  # FastF1 can fail on laps with missing pos data
            audit.loc[row.name, "reject_reason"] = f"telemetry_error: {type(exc).__name__}"
            audit.loc[row.name, "valid"] = False
            continue
        r = resample_lap(tel, step_m=args.step)
        r.insert(0, "Driver", row["Driver"])
        r.insert(1, "LapNumber", int(row["LapNumber"]))
        frames.append(r)
        meta.append(
            {
                "Driver": row["Driver"],
                "Team": row["Team"],
                "LapNumber": int(row["LapNumber"]),
                "Compound": row["Compound"],
                "Stint": row["Stint"],
                "LapTime_s": row["LapTime"].total_seconds(),
                "lap_distance_m": float(r["distance_m"].iloc[-1]),
            }
        )

    if not frames:
        raise SystemExit("No laps survived cleaning; nothing written.")

    resampled = pd.concat(frames, ignore_index=True)
    laps_out = pd.DataFrame(meta)
    laps_out.to_csv(OUT_DIR / f"{tag}_laps.csv", index=False)
    resampled.to_parquet(OUT_DIR / f"{tag}_resampled.parquet", index=False)
    audit.to_csv(OUT_DIR / f"{tag}_audit.csv", index=False)  # re-write with telemetry errors

    print(f"\nKept {len(laps_out)} laps from {laps_out['Driver'].nunique()} drivers.")
    print(f"Wrote files to {OUT_DIR.relative_to(REPO_ROOT)}/ with prefix {tag}")


if __name__ == "__main__":
    main()
