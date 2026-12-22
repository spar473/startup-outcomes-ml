# startup-outcomes-ml

How much of "startup success prediction" on public venture data is real once the model can only
see what was known at the time?

Public notebooks on the Crunchbase 2013 data often report ROC AUC above 0.9. Most of that comes
from three habits: features measured at the end of the data (so they include rounds raised after
the outcome), labels read from final status, and random train/test splits. This repository
reproduces that number and then rebuilds the model so that it is honest about time:

- **Point-in-time features.** `features_as_of(tables, t)` reads only events dated strictly before
  the cutoff t. A test adds events at and after t, changes final status and inflates snapshot
  aggregates, and checks that no feature moves.
- **Fixed-horizon labels.** A company at risk at t is positive if it raises again, is acquired or
  goes public within 24 months. Cutoffs whose window runs past the data end are refused.
- **Walk-forward splits.** Training cutoffs are used only once their label window has closed.
- **A model ladder.** Base rate, logistic regression, gradient boosting; each rung has to beat the
  one below.

The plan is fixed in [docs/EVALUATION_PLAN.md](docs/EVALUATION_PLAN.md) before any real result is
read. Data sources and licences are in [docs/DATA.md](docs/DATA.md).

## Quick start

```bash
python -m pip install -e ".[dev]"
python -m pytest

# Synthetic demo (made-up data in the Crunchbase layout; says nothing about real startups)
startup-outcomes synth ./outputs/synth
startup-outcomes run ./outputs/synth ./outputs/synth-run

# Real data: download the Crunchbase 2013 Snapshot tables to a folder outside the repo
startup-outcomes run "$STARTUP_DATA/crunchbase2013" ./outputs/cb2013
```

`run` writes `summary.json` (naive replication beside the walk-forward means),
`walk_forward_metrics.csv` (per fold and model) and `test_predictions.csv`.

## Layout

| Path | What it does |
| --- | --- |
| `src/startup_outcomes/ingest.py` | Loads and checks the five source tables |
| `src/startup_outcomes/features.py` | `view_before` gate and point-in-time features |
| `src/startup_outcomes/labels.py` | 24-month outcome labels; refuses censored cutoffs |
| `src/startup_outcomes/splits.py` | Walk-forward folds |
| `src/startup_outcomes/models.py` | Model ladder |
| `src/startup_outcomes/evaluate.py` | Metrics, reliability table, evaluation loop |
| `src/startup_outcomes/naive.py` | The leaky replication, kept to be explained |
| `src/startup_outcomes/synthetic.py` | Synthetic data for tests |

## Status

Baseline (December 2026): pipeline, tests and CI on synthetic data. Not yet run on the real
download. Next: data card from the real tables, calibration, a discrete-time hazard model, and a
one-page result.

Data credit: Crunchbase 2013 Snapshot © 2013 (CC-BY), when used.
