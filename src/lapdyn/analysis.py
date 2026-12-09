"""Lap, corner and regression analysis on the cleaned dataset.

Pipeline: resampled laps -> dynamics (physics.add_dynamics) -> corner
segments -> per-corner and per-lap features -> clustering, regression,
bootstrap, anomaly detection.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest

from lapdyn.physics import add_dynamics

REPO_ROOT = Path(__file__).resolve().parents[2]
PROC = REPO_ROOT / "data" / "processed"

STEP_M = 5.0
CURV_THRESH = 1.0 / 120.0  # corner = radius below 120 m
MIN_CORNER_SAMPLES = 4
BRAKE_WINDOW_M = 150.0     # braking zone = this distance before the apex
CORNER_LINK_M = 40.0       # apexes closer than this are the same corner


def load_races(tags: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    laps, res = [], []
    for tag in tags:
        l = pd.read_csv(PROC / f"{tag}_laps.csv")
        l["race"] = tag
        r = pd.read_parquet(PROC / f"{tag}_resampled.parquet")
        r["race"] = tag
        laps.append(l)
        res.append(r)
    return pd.concat(laps, ignore_index=True), pd.concat(res, ignore_index=True)


def add_dynamics_all(res: pd.DataFrame) -> pd.DataFrame:
    """Dynamics for every lap. Laps with missing position data are dropped."""
    parts = []
    for _, g in res.groupby(["race", "Driver", "LapNumber"], sort=False):
        g = g.sort_values("distance_m")
        if g[["X", "Y", "speed_kmh"]].isna().any().any():
            continue
        parts.append(add_dynamics(g, step_m=STEP_M))
    return pd.concat(parts, ignore_index=True)


def _segments(curv: np.ndarray):
    on = np.abs(curv) > CURV_THRESH
    edges = np.diff(np.concatenate([[0], on.astype(int), [0]]))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    for s, e in zip(starts, ends):
        if e - s >= MIN_CORNER_SAMPLES:
            yield s, e


def corner_table(dyn: pd.DataFrame) -> pd.DataFrame:
    """One row per corner per lap, before corners are named."""
    rows = []
    win = int(round(BRAKE_WINDOW_M / STEP_M))
    for (race, drv, lap), g in dyn.groupby(["race", "Driver", "LapNumber"], sort=False):
        g = g.sort_values("distance_m")
        curv = g["curvature_1pm"].to_numpy()
        dist = g["distance_m"].to_numpy()
        spd = g["speed_kmh"].to_numpy()
        a_lat = g["a_lat_g"].to_numpy()
        a_long = g["a_long_g"].to_numpy()
        brake = g["brake"].to_numpy()
        glitch = g["pos_glitch"].to_numpy(bool)
        for s, e in _segments(curv):
            if glitch[s:e].any():  # corner touched by a position glitch: unusable
                continue
            apex = s + int(np.argmax(np.abs(curv[s:e])))
            b0 = max(0, apex - win)
            rows.append(
                {
                    "race": race,
                    "Driver": drv,
                    "LapNumber": int(lap),
                    "apex_m": dist[apex],
                    "v_min_kmh": spd[s:e].min(),
                    "v_entry_kmh": spd[b0],
                    "a_lat_max_g": np.nanmax(np.abs(a_lat[s:e])),
                    "brake_peak_g": a_long[b0:apex + 1].min(),
                    "brake_frac": brake[b0:apex + 1].mean(),
                }
            )
    return pd.DataFrame(rows)


def name_corners(corners: pd.DataFrame) -> pd.DataFrame:
    """Assign corner numbers per race by clustering apex positions.

    Apexes within CORNER_LINK_M along the lap are one corner. Clusters are
    numbered by their median apex distance, so Corner 1 is the first on track.
    """
    out = []
    for race, g in corners.groupby("race"):
        g = g.copy()
        z = linkage(g[["apex_m"]].to_numpy(), method="single")
        g["cluster"] = fcluster(z, t=CORNER_LINK_M, criterion="distance")
        med = g.groupby("cluster")["apex_m"].median().sort_values()
        order = {c: i + 1 for i, c in enumerate(med.index)}
        g["corner"] = g["cluster"].map(order)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def lap_features(dyn: pd.DataFrame, corners: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame:
    """One row per lap: lap time plus features from the dynamics."""
    dyn_feat = (
        dyn.assign(
            full_throttle=lambda d: (d["throttle_pct"] >= 98).astype(float),
            lat_abs=lambda d: d["a_lat_g"].abs(),
        )
        .groupby(["race", "Driver", "LapNumber"])
        .agg(
            lat_g_p95=("lat_abs", lambda x: x.quantile(0.95)),
            full_throttle_frac=("full_throttle", "mean"),
            top_speed_kmh=("speed_kmh", lambda x: x.quantile(0.98)),
        )
        .reset_index()
    )
    cfeat = (
        corners.groupby(["race", "Driver", "LapNumber"])
        .agg(
            brake_peak_g=("brake_peak_g", "mean"),
            v_min_kmh=("v_min_kmh", "mean"),
            n_corners=("corner", "count"),
        )
        .reset_index()
    )
    feat = laps.merge(dyn_feat, on=["race", "Driver", "LapNumber"], how="inner")
    feat = feat.merge(cfeat, on=["race", "Driver", "LapNumber"], how="inner")
    feat["braking_g"] = -feat["brake_peak_g"]  # positive = harder braking
    return feat


def corner_clusters(corners: pd.DataFrame, k: int = 3, seed: int = 0) -> pd.DataFrame:
    """Group corners by speed and grip usage using per-corner medians."""
    per = (
        corners.groupby(["race", "corner"])
        .agg(
            apex_m=("apex_m", "median"),
            v_min_kmh=("v_min_kmh", "median"),
            a_lat_max_g=("a_lat_max_g", "median"),
            braking_g=("brake_peak_g", lambda x: -x.median()),
            brake_frac=("brake_frac", "median"),
            n_laps=("LapNumber", "nunique"),
        )
        .reset_index()
    )
    feats = ["v_min_kmh", "a_lat_max_g", "braking_g"]
    X = per[feats].to_numpy()
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    per["raw_cluster"] = km.labels_
    # Name clusters by mean v_min: slowest first.
    rank = per.groupby("raw_cluster")["v_min_kmh"].mean().sort_values().index
    names = {c: n for c, n in zip(rank, ["slow", "medium", "fast"])}
    per["corner_type"] = per["raw_cluster"].map(names)
    return per.drop(columns="raw_cluster")


def _ols(y: np.ndarray, X: np.ndarray):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def braking_regression(feat: pd.DataFrame, fe=("race", "Driver"),
                       controls=(), n_boot: int = 2000, seed: int = 0) -> dict:
    """Does lap time depend on braking performance?

    Model with fixed effects `fe` (absorbed by demeaning within group):
        lap_time = b1 * braking_g + b2 * lap_number + compound dummies + controls

    Default fe = (race, Driver): compares a driver's laps with each other,
    so car and team pace differences are not counted as braking effects.
    fe = ("race",) compares drivers too, and is confounded by car.

    Uncertainty: cluster bootstrap resampling the fixed-effect blocks,
    because laps by the same driver in the same race are correlated.
    """
    fe = list(fe)
    d = feat.copy()
    d = d.dropna(subset=["LapTime_s", "braking_g", "LapNumber", "Compound", *controls])
    comp = pd.get_dummies(d["Compound"], drop_first=True, dtype=float)
    d = pd.concat([d.reset_index(drop=True), comp.reset_index(drop=True)], axis=1)
    cols = ["braking_g", "LapNumber", *controls, *comp.columns]

    def design(frame):
        Z = frame[cols + ["LapTime_s"]].copy()
        group_mean = frame.groupby(fe)[cols + ["LapTime_s"]].transform("mean")
        Z = Z - group_mean.to_numpy()  # demean within group = fixed effects
        return Z[cols].to_numpy(float), Z["LapTime_s"].to_numpy(float)

    X, y = design(d)
    beta = _ols(y, X)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    sigma2 = resid @ resid / dof
    se_naive = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))

    rng = np.random.default_rng(seed)
    blocks = [g for _, g in d.groupby(fe)]
    boot = np.empty((n_boot, len(cols)))
    for b in range(n_boot):
        pick = rng.integers(0, len(blocks), len(blocks))
        sample = pd.concat([blocks[i] for i in pick], ignore_index=True)
        Xb, yb = design(sample)
        boot[b] = _ols(yb, Xb)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)

    return {
        "n_laps": int(len(d)),
        "n_blocks": len(blocks),
        "coef": dict(zip(cols, beta)),
        "se_naive": dict(zip(cols, se_naive)),
        "ci95_lo": dict(zip(cols, lo)),
        "ci95_hi": dict(zip(cols, hi)),
        "r2_within_race": float(1 - (resid @ resid) / (y @ y)),
    }


def flag_anomalous_laps(feat: pd.DataFrame, contamination: float = 0.03, seed: int = 0) -> pd.DataFrame:
    """Isolation forest over lap features. Lap times are compared to the
    driver's own median in the same race, so pace is judged relative to them."""
    d = feat.copy()
    d["lap_time_vs_driver_med_s"] = d["LapTime_s"] - d.groupby(["race", "Driver"])["LapTime_s"].transform("median")
    cols = ["lap_time_vs_driver_med_s", "braking_g", "lat_g_p95", "v_min_kmh", "full_throttle_frac"]
    d = d.dropna(subset=cols)
    iso = IsolationForest(contamination=contamination, random_state=seed)
    d["anomaly"] = iso.fit_predict(d[cols]) == -1
    d["anomaly_score"] = -iso.score_samples(d[cols])
    return d.sort_values("anomaly_score", ascending=False)


def envelope_per_driver(dyn: pd.DataFrame, valid_keys: pd.DataFrame, bin_width_g: float = 0.1) -> pd.DataFrame:
    """Friction-limit envelopes per race and driver, from valid laps only."""
    from lapdyn.physics import friction_envelope

    keep = dyn.merge(valid_keys, on=["race", "Driver", "LapNumber"])
    rows = []
    for (race, drv), g in keep.groupby(["race", "Driver"]):
        env = friction_envelope(g["a_lat_g"].to_numpy(), g["a_long_g"].to_numpy(), bin_width_g=bin_width_g)
        env.insert(0, "Driver", drv)
        env.insert(0, "race", race)
        rows.append(env)
    return pd.concat(rows, ignore_index=True)
