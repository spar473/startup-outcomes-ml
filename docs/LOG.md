# Work log

Times are local (from the machine clock). Honest and naive numbers are always kept apart.

## 2026-12-23

### 04:13 start; 1. Dataset registry
- **Datasets:** all four present (`crunchbase2013`, `crunchbase_flat`, `success923`,
  `ai_rounds_2021_2026`). No unknown files, no VCBench.
- **Changed:** `registry.py`, `data_registry.yaml`, `docs/DATASETS.md`, hash-checked
  `load_dataset(id)`, tests on synthetic files. `startup-data/` is git-ignored.
- **Sealed test:** written into the evaluation plan and enforced in `cli.run` before any model was
  fitted to real data. The last event is 2013-12-12, so the sealed cutoff is 2010-12-31.
- **Loader fixes from a first data profile:** zero amounts read as missing, exact duplicate rounds
  counted once, rounds of companies missing from `objects.csv` dropped.
- **Not verified:** which Kaggle copies were downloaded.

### 2. Data card and notebook 01
- **Datasets:** `crunchbase2013`, `crunchbase_flat`.
- **Key finding:** 87% of the population at the 2007 cutoff was added to Crunchbase after that date
  (66% at 2008, 34% at 2009, 14% at 2010). A backfill check was pre-registered in the evaluation plan
  before any model was fitted.
- **Changed:** `audit.py`, `bootstrap.py` (company-level intervals, checked against scikit-learn),
  `viz.py`, `figures.py`, `provenance.py`, `notebooks/01`, `docs/DATA_CARD.md`.
