"""Fit the point-mass lap simulator to real laps and test it out of sample.

Design (kept honest about what four races can support):

1. Track geometry per race: median curvature over clean laps, on a common
   distance grid. Each lap's distance is rescaled to the race's median lap
   length, so integration drift does not change the track length.
2. Only two car parameters are fitted: peak friction mu and engine power P.
   Drag area (CdA), downforce area (ClA) and mass are fixed at assumed values,
   because four races cannot identify four parameters. Those fixed values are
   assumptions, not measurements.
3. Leave-one-race-out validation: for each race, fit mu and P on the other
   three races (target = field median lap time), then predict the held-out
   race.
4. Each team gets one pace offset, estimated on the training races:
       offset_team = mean_train(actual_team - sim_track)
   predicted_team = sim_track(held-out race) + offset_team
5. Baseline with no track information: the mean of the team's lap times in
   the training races.
6. Error bars: bootstrap over laps for each team's actual median lap time.

Usage (from the repo root): .venv/bin/python scripts/fit_lapsim.py
Writes results/lapsim_fit.json and results/lapsim_predictions.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from lapdyn import analysis as A  # noqa: E402
from lapdyn.lapsim import lap_time  # noqa: E402

RACES = ["2023_Monza_R", "2023_Bahrain_R", "2024_Silverstone_R", "2024_Suzuka_R"]
FIXED = {"CdA": 1.0, "ClA": 4.0}   # assumed, not measured
MU_BOUNDS = (1.2, 2.6)
P_BOUNDS = (300.0, 1000.0)         # kW
N_BOOT = 1000
STEP = A.STEP_M

# 2023 team names that changed for 2024.
TEAM_MAP = {"Alfa Romeo": "Kick Sauber", "AlphaTauri": "RB"}


def track_profile(tag: str, laps: pd.DataFrame, res: pd.DataFrame):
    """Median curvature on a common grid of the race's median lap length."""
    l = laps[laps["race"] == tag]
    r = res[res["race"] == tag]
    dyn = A.add_dynamics_all(r)
    dyn = dyn.merge(l[["Driver", "LapNumber", "lap_distance_m"]], on=["Driver", "LapNumber"])
    L_ref = float(l["lap_distance_m"].median())
    s_grid = np.arange(0.0, L_ref, STEP)
    curves = []
    for _, g in dyn.groupby(["Driver", "LapNumber"]):
        L = float(g["lap_distance_m"].iloc[0])
        d_norm = g["distance_m"].to_numpy() * (L_ref / L)
        c = g["curvature_1pm"].to_numpy()
        ok = np.isfinite(c)
        curves.append(np.interp(s_grid, d_norm[ok], c[ok]))
    return np.median(np.vstack(curves), axis=0)


def sim(curv, mu, P_kw):
    return lap_time(curv, STEP, (mu, P_kw, FIXED["CdA"], FIXED["ClA"]))


def team_stats(laps: pd.DataFrame, tag: str, rng: np.random.Generator):
    """Median lap time per team with a bootstrap 95% interval (resampling laps)."""
    l = laps[laps["race"] == tag]
    out = {}
    for team, g in l.groupby("Team"):
        x = g["LapTime_s"].to_numpy()
        boots = np.array([np.median(rng.choice(x, len(x))) for _ in range(N_BOOT)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[team] = {"median": float(np.median(x)), "lo": float(lo), "hi": float(hi), "n_laps": int(len(x))}
    return out


def fit_car(train, tracks, field):
    """Fit (mu, P) so the sim matches the field median on the training races."""
    def loss(p):
        mu, P = p
        return sum((sim(tracks[t], mu, P) - field[t]) ** 2 for t in train)

    res = differential_evolution(loss, [MU_BOUNDS, P_BOUNDS], seed=0, maxiter=40, popsize=10, tol=1e-6)
    return float(res.x[0]), float(res.x[1]), float(np.sqrt(res.fun / len(train)))


def main() -> None:
    RESULTS = REPO / "results"
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)

    laps, res = A.load_races(RACES)
    laps["Team"] = laps["Team"].replace(TEAM_MAP)

    tracks, field, teams = {}, {}, {}
    for tag in RACES:
        tracks[tag] = track_profile(tag, laps, res)
        field[tag] = float(laps.loc[laps["race"] == tag, "LapTime_s"].median())
        teams[tag] = team_stats(laps, tag, rng)
        print(f"{tag}: {len(tracks[tag])} track samples, field median {field[tag]:.2f} s")

    rows, folds = [], {}
    for held in RACES:
        train = [t for t in RACES if t != held]
        mu, P, train_rmse = fit_car(train, tracks, field)
        sim_held = sim(tracks[held], mu, P)
        sim_train = {t: sim(tracks[t], mu, P) for t in train}

        offsets = {}
        for team in set().union(*[set(teams[t]) for t in train]):
            vals = [teams[t][team]["median"] - sim_train[t] for t in train if team in teams[t]]
            offsets[team] = float(np.mean(vals))
        base_means = {team: float(np.mean([teams[t][team]["median"] for t in train if team in teams[t]]))
                      for team in offsets}

        folds[held] = {
            "train_races": train, "mu": mu, "P_kw": P, "train_rmse_field_s": train_rmse,
            "sim_pace_held_out_s": sim_held, "field_median_held_out_s": field[held],
            "field_err_s": sim_held - field[held],
        }
        for team in sorted(teams[held]):
            if team not in offsets:
                continue
            actual = teams[held][team]["median"]
            pred = sim_held + offsets[team]
            base = base_means[team]
            rows.append({
                "held_out_race": held, "Team": team, "actual_s": actual,
                "actual_lo": teams[held][team]["lo"], "actual_hi": teams[held][team]["hi"],
                "sim_pred_s": pred, "err_sim_s": pred - actual,
                "baseline_pred_s": base, "err_baseline_s": base - actual,
            })

    pred = pd.DataFrame(rows)
    pred.to_csv(RESULTS / "lapsim_predictions.csv", index=False)

    def rmse(x):
        return float(np.sqrt(np.mean(np.square(x))))

    summary = {
        "fixed_params": FIXED,
        "folds": folds,
        "n_predictions": int(len(pred)),
        "rmse_sim_s": rmse(pred["err_sim_s"]),
        "rmse_baseline_s": rmse(pred["err_baseline_s"]),
        "mean_err_sim_s": float(pred["err_sim_s"].mean()),
        "rmse_field_s": rmse([f["field_err_s"] for f in folds.values()]),
    }
    (RESULTS / "lapsim_fit.json").write_text(json.dumps(summary, indent=2, default=float))

    print("\nLeave-one-race-out fits:")
    for held, f in folds.items():
        print(f"  hold out {held}: mu {f['mu']:.3f}, P {f['P_kw']:.0f} kW, "
              f"train RMSE {f['train_rmse_field_s']:.2f} s, "
              f"field pace sim {f['sim_pace_held_out_s']:.2f} vs actual {f['field_median_held_out_s']:.2f} "
              f"(err {f['field_err_s']:+.2f} s)")
    print("\nPer-team predictions on the held-out race:")
    print(pred.round(2).to_string(index=False))
    print(f"\nRMSE, simulator with team offset: {summary['rmse_sim_s']:.2f} s")
    print(f"RMSE, naive baseline (team mean):  {summary['rmse_baseline_s']:.2f} s")


if __name__ == "__main__":
    main()
