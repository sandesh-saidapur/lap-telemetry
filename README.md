# Lap-telemetry vehicle-dynamics analyser

Analyses public Formula 1 lap telemetry (via [FastF1](https://docs.fastf1.dev/))
to recover how the car uses grip, braking and acceleration, then fits a
point-mass lap-time simulator to real laps and checks its predictions.

## Status

- [~] Step 1 — data pipeline: load a session, audit laps, resample to a distance grid.
  Code written and unit-tested (10 tests). **Not yet run on real data:** FastF1 now
  needs an F1TV login for session timing data, and this machine is not signed in.
  See "Authentication" below.
- [ ] Step 2 — physics features: lateral/longitudinal acceleration, g-g diagrams
- [ ] Step 3 — corner clustering, regression, bootstrap intervals
- [ ] Step 4 — point-mass lap simulator, fitted and validated
- [ ] Step 5 — MATLAB port of the g-g and lap-sim core
- [ ] Step 6 — report and dashboard

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Build the dataset for one race

```bash
.venv/bin/python scripts/build_dataset.py 2023 Monza R
```

Outputs go to `data/processed/` (git-ignored). Each run also writes an audit
table listing every lap and the reason it was kept or dropped.

## Authentication

FastF1 now requires an F1TV account (an F1TV Access or higher plan) to load
session timing data. Without a login the 2023 Monza race fails with
`401 Unauthorized` on the live-timing endpoint. Sign in once, in your own
terminal, with:

```bash
.venv/bin/python -m fastf1 auth f1tv
```

Check the result with `.venv/bin/python -m fastf1 auth f1tv --status`. Enter
your credentials only in that prompt; don't put them in the repo or in a
shell history. See the [FastF1 F1TV authentication docs](https://docs.fastf1.dev/api_reference/accounts_auth.html).

## Tests

```bash
.venv/bin/pytest -q
```

## Known limits

- The public data has **no steering angle**, so understeer and oversteer
  cannot be measured directly. Grip limits are inferred from speed and track
  curvature.
- Distance is integrated from measured speed, so it drifts slightly from the
  true track length. Lap-to-lap comparisons are reliable; absolute distances
  are approximate.
- Laps with non-green track status, pit laps, deleted laps, and laps whose
  timing sync is flagged inaccurate are excluded.

## Data use

The data comes from FastF1, which serves F1 timing and telemetry data
obtained from Formula 1's public live-timing feed. F1 data is subject to
F1's own terms and is not licensed for redistribution. Before publishing:

- Do **not** commit raw or processed data. `data/` is git-ignored.
- Publish the code and derived summary statistics or plots, not the
  underlying telemetry.
- Check the current FastF1 documentation and F1's terms of use again
  before each release; they can change.

## Repository layout

```
src/lapdyn/   library code (io, clean, grid)
scripts/      command-line entry points
tests/        pytest suite
data/         cache and processed outputs (git-ignored)
```
