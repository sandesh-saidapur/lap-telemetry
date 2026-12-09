"""Run the full analysis on the cleaned races and write results/.

Usage (from the repo root, after scripts/build_all.sh):
    .venv/bin/python scripts/analyse.py

Writes:
    results/lap_features.csv        per-lap features
    results/corners.csv             per-corner-per-lap table with corner numbers
    results/corner_clusters.csv     corner types from k-means
    results/braking_regression.json lap-time regression with bootstrap CIs
    results/anomalous_laps.csv      top-scoring anomalous laps
    results/envelopes.csv           g-g friction envelope per race and driver
    results/figures/gg_<race>.png   g-g envelope plots
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lapdyn import analysis as A  # noqa: E402

TAGS = ["2023_Monza_R", "2023_Bahrain_R", "2024_Silverstone_R", "2024_Suzuka_R"]
RESULTS = REPO / "results"
FIG = RESULTS / "figures"


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    laps, res = A.load_races(TAGS)
    print(f"Laps (cleaned): {len(laps)} across {laps['race'].nunique()} races")

    dyn = A.add_dynamics_all(res)
    print(f"Laps with dynamics: {dyn[['race','Driver','LapNumber']].drop_duplicates().shape[0]}")

    corners = A.name_corners(A.corner_table(dyn))
    corners.to_csv(RESULTS / "corners.csv", index=False)
    print(f"Corner segments: {len(corners)}")

    feat = A.lap_features(dyn, corners, laps)
    feat.to_csv(RESULTS / "lap_features.csv", index=False)
    print(f"Laps with full features: {len(feat)}")

    clusters = A.corner_clusters(corners)
    clusters.to_csv(RESULTS / "corner_clusters.csv", index=False)
    print("\nCorner types (mean across races):")
    print(clusters.groupby("corner_type")[["v_min_kmh", "a_lat_max_g", "braking_g"]].mean().round(2).to_string())

    specs = {
        "driver_race_fe": A.braking_regression(feat, fe=("race", "Driver")),          # primary
        "driver_race_fe_vmin_control": A.braking_regression(feat, fe=("race", "Driver"), controls=("v_min_kmh",)),
        "race_fe_only_confounded": A.braking_regression(feat, fe=("race",)),          # comparison only
    }
    (RESULTS / "braking_regression.json").write_text(json.dumps(specs, indent=2, default=float))
    for name, reg in specs.items():
        print(f"\nLap time ~ braking [{name}], bootstrap over fixed-effect blocks:")
        for k in ["braking_g"]:
            print(f"  {k}: {reg['coef'][k]:+.4f}  95% CI [{reg['ci95_lo'][k]:+.4f}, {reg['ci95_hi'][k]:+.4f}]")
        print(f"  n laps {reg['n_laps']}, blocks {reg['n_blocks']}, within-FE R^2 {reg['r2_within_race']:.3f}")

    anom = A.flag_anomalous_laps(feat)
    anom.head(100).to_csv(RESULTS / "anomalous_laps.csv", index=False)
    print(f"\nFlagged anomalous laps: {int(anom['anomaly'].sum())} of {len(anom)}")

    env = A.envelope_per_driver(dyn, feat[["race", "Driver", "LapNumber"]])
    env.to_csv(RESULTS / "envelopes.csv", index=False)

    for race in TAGS:
        e = env[env["race"] == race]
        if e.empty:
            continue
        fig, ax = plt.subplots(figsize=(7, 5))
        for drv, g in e.groupby("Driver"):
            ax.plot(g["a_lat_g"], g["max_total_g"], lw=1, label=drv)
        ax.set_xlabel("lateral acceleration |a_lat| (g)")
        ax.set_ylabel("max total acceleration (g)")
        ax.set_title(f"{race}: grip envelope by driver")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6, ncol=3)
        fig.tight_layout()
        fig.savefig(FIG / f"gg_{race}.png", dpi=130)
        plt.close(fig)
    print(f"\nWrote results to {RESULTS.relative_to(REPO)}/")


if __name__ == "__main__":
    main()
