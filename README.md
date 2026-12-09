# Lap-telemetry vehicle-dynamics analyser

Analyses public Formula 1 lap telemetry (via [FastF1](https://docs.fastf1.dev/))
to recover how cars use grip, braking and acceleration, then fits a
point-mass lap-time simulator to real laps and tests its predictions.

## Data

Four races, two seasons, all clean green-flag race laps (2,953 laps, 18–20
drivers per race):

| Race | Season | Laps kept |
|---|---|---|
| Monza | 2023 | 877 |
| Bahrain | 2023 | 798 |
| Silverstone | 2024 | 553 |
| Suzuka | 2024 | 725 |

## Pipeline

1. **Load and audit** (`src/lapdyn/io.py`, `clean.py`): drops pit laps,
   non-green track status, deleted laps, inaccurate timing, lap 1, and laps
   over 107% of the fastest. Every dropped lap has a recorded reason.
2. **Resample** (`grid.py`): each lap onto a 5 m distance grid, with X/Y track position.
3. **Dynamics** (`physics.py`): curvature from smoothed track position,
   lateral acceleration `a_lat = v² κ`, longitudinal acceleration `dv/dt`,
   and friction-circle utilisation. Position glitches (samples above 7 g
   lateral, which F1 cars do not sustain) are flagged and excluded.
4. **Corners** (`analysis.py`): corner segments where radius < 120 m, named
   by clustering apex positions along the lap.
5. **Analysis**: corner clustering (k-means), within-driver regression with
   cluster bootstrap, isolation-forest anomaly detection, g-g envelopes.
6. **Lap simulator** (`lapsim.py`, `scripts/fit_lapsim.py`): point-mass
   model, fitted to the field median and tested out of sample.
7. **MATLAB port** (`matlab/`): the lap-sim core, with a reference check
   against the Python outputs.

## Results

Regenerate with:

```bash
bash scripts/build_all.sh          # needs F1TV sign-in, see below
.venv/bin/python scripts/analyse.py
.venv/bin/python scripts/fit_lapsim.py
```

### Corner types

k-means on per-corner speed, peak lateral load and braking (k = 3):

| Type | Mean min speed | Mean peak lateral load | Corners |
|---|---|---|---|
| Slow | 98 km/h | 2.4 g | 15 |
| Medium | 168 km/h | 3.3 g | 21 |
| Fast | 254 km/h | 5.3 g | 12 |

These are per-race corner groups. They are not named corners.

### Does lap time depend on braking? (within-driver regression)

Lap time regressed on braking strength, with fixed effects for each driver
within each race, so only a driver's own laps are compared. Bootstrap over
the 75 driver-race blocks:

| Specification | Braking effect (s per g) | 95% CI |
|---|---|---|
| Driver-race fixed effects (primary) | +0.01 | [−0.33, +0.30] |
| Same, controlling for minimum corner speed | −1.25 | [−1.62, −0.90] |
| Race fixed effects only (confounded by car) | +0.61 | 4 blocks, bootstrap unreliable |

Read this as: on a driver's own laps, braking strength alone does not
predict lap time. At a given minimum corner speed, harder braking goes with
faster laps. Part of that second result is mechanical, because braking and
corner speed are measured from the same braking zone. The race-only model
shows a positive effect because drivers and cars that brake harder are
slower overall, which is a car confound, not a braking effect.

### Lap-time simulator

Point-mass model, with mu (tyre friction) and P (power) fitted. Drag area
(1.0 m²) and downforce area (4.0 m²) are fixed assumptions, not measurements.
Validated with leave-one-race-out: for each race, the model is fitted on the
other three and then predicts the held-out race. Each team gets a pace
offset learned from the training races.

| Held-out race | Fitted μ | Fitted P (kW) | Field pace error (s) |
|---|---|---|---|
| Monza 2023 | 2.11 | 300 | +1.8 |
| Bahrain 2023 | 2.00 | 346 | −4.2 |
| Silverstone 2024 | 2.11 | 300 | +1.5 |
| Suzuka 2024 | 1.72 | 393 | +3.7 |

Out-of-sample per-team RMSE over 38 team-race predictions:

- Simulator with team offset: **3.1 s**
- Naive baseline (team's average lap time in the training races, no track information): **6.1 s**

The simulator beats the baseline, but the fit is weak. Power sits at its
lower bound (300 kW) in two folds, so it is not identified, and grip and
power trade off against each other. Residual error of 1–4 s per race
dominates the per-team differences. Treat the simulator as a demonstration
that track geometry carries predictive information, not as a calibrated
model of the cars.

### Figures

`results/figures/gg_<race>.png` shows the grip envelope per driver. These
curves are noisy, so driver rankings from them are not robust.

## MATLAB port

`matlab/lapsim_lap_time.m` ports the lap-sim core. `matlab/check_against_python.m`
checks it against Python reference outputs with tolerance 1e-6 s on lap time
and 1e-6 m/s on the speed profile.

**Result:** PASS under GNU Octave 11.3. Lap time differs from Python by
1.5e-9 s, and the speed profile by 4e-8 m/s. **Not yet run in MATLAB** (MATLAB
is not installed on the machine this was built on). To check it in MATLAB, run:

```bash
.venv/bin/python scripts/export_lapsim_reference.py
```

then in MATLAB, from the `matlab/` folder: `check_against_python`.

## Authentication

FastF1 requires an F1TV account (F1TV Access or higher) to load session timing
data. Sign in once in your own terminal:

```bash
.venv/bin/python -m fastf1 auth f1tv --authenticate
```

Check it with `.venv/bin/python -m fastf1 auth f1tv --status`. Enter your
credentials only at that prompt. See the
[FastF1 F1TV authentication docs](https://docs.fastf1.dev/api_reference/accounts_auth.html).

## Known limits

- **No steering angle** in the public data, so understeer and oversteer cannot
  be measured directly. Lateral acceleration is inferred from position-track
  curvature, and the curvature is only as good as the smoothing (30 m window
  and a median filter).
- **Position glitches** occur in the public data. Samples above 7 g lateral are
  excluded, and corner segments touching a glitch are dropped. Other,
  smaller glitches are not detected and may affect individual results.
- **Distance** is integrated from speed, so it drifts from the true track
  length by about 1%. Per-race lap distances are rescaled to the median lap
  length before the lap-sim geometry is built.
- **Lap-sim physics** ignores fuel burn, tyre wear, suspension, traffic and
  the driver. Fixed drag and downforce values are assumptions.
- **Few races:** four races support a small model only. Results are
  illustrative, not general.
- **Notebook:** the plan asked for a reproducible notebook. It is not built
  yet; the scripts above reproduce every result.

## Data use

The data comes from FastF1, which serves F1 timing and telemetry obtained
from Formula 1's live-timing feed. F1 data is subject to F1's own terms and is
not licensed for redistribution. Before publishing:

- Do **not** commit raw or processed data. `data/` and per-lap tables in `results/` (`corners.csv`, `lap_features.csv`, `anomalous_laps.csv`) are git-ignored.
- Publish code and derived summaries or plots, not telemetry.
- Check the current FastF1 documentation and F1's terms of use before each
  release, because they can change.

## Tests

```bash
.venv/bin/pytest -q
```

20 unit tests cover resampling, lap auditing, dynamics on synthetic circles
and straights, the friction envelope, the lap simulator's physical limits,
corner naming and regression recovery.

## Repository layout

```
src/lapdyn/     io, clean, grid, physics, analysis, lapsim
scripts/        build_all.sh, build_dataset.py, analyse.py, fit_lapsim.py,
                export_lapsim_reference.py
matlab/         lapsim_lap_time.m, check_against_python.m, reference/
tests/          pytest suite
results/        aggregate tables, figures, fit summaries (committed); per-lap tables are git-ignored
data/           cache and processed data (git-ignored)
```
