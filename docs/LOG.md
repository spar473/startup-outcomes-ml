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

### 3. First development run, then two independent attacks on it
- **Dataset:** `crunchbase2013`. **Command:** `startup-outcomes run crunchbase2013 outputs/cb2013`.
- **Data auditor:** 5 wording or count errors in the data card (fixed) and 12 missed traps, of which
  four changed the code and the rest are disclosed or became sensitivity checks.
- **Leakage red team:** 6 attacks got through, 2 were blocked. All six are fixed and stay as tests in
  `tests/test_redteam_leaks.py`. The worst: `--horizon 12` would have scored the sealed year. No real
  run ever used it.
- **Honest development scores after the fixes** (mean of test cutoffs 2007 to 2009, base rate 0.340):
  logistic AP 0.537, ROC AUC 0.707; boosting AP 0.517, ROC AUC 0.693. Before the fixes: 0.537 and
  0.522. Intervals follow in item 6.
- **Naive replication** (not a result): ROC AUC 0.807. The README's "often above 0.9" is not what this
  replication gives.

### 4, 5 and 10. Naive replication, leakage decomposition, survivorship demo
- **Datasets:** `crunchbase2013`; `success923` for the survivorship demo only. **Commit run:** 9c3cf3b.
  **Notebooks:** 02 and 03, also `startup-outcomes decompose crunchbase2013`.
- **Naive (leaky, not a result):** ROC AUC 0.807 (0.789 to 0.822) against everyone, 0.816 (0.790 to
  0.841) against closed companies only.
- **Decomposition, ROC AUC:** 0.807 naive; 0.794 same leaks on the study rows; 0.757 features as of the
  cutoff; 0.765 24-month label; 0.750 no shared companies; 0.693 (0.683 to 0.701) walk-forward.
  37% (32% to 41%) of the naive skill above chance is gone.
- **Control:** training on other companies from any year, but with as few rows as walk-forward, gives
  0.733. So of the last drop (0.057), about 0.018 is less data and 0.040 is time.
- **Survivorship:** precision 79% on `success923`, 14% on all other funded companies.
- **README claim dropped:** no source was found for "public notebooks often report ROC AUC above 0.9".
