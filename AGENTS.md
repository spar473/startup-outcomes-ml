# startup-outcomes-ml: agent rules

A study of how much "startup success prediction" on public venture data survives once
look-ahead leakage, survivorship and censoring are removed. Python only (pandas, scikit-learn).

Never broken:
1. Point in time. Features for cutoff t read only `view_before(tables, t)`: events dated
   strictly before t. Never read snapshot aggregates (`funding_total_usd`, `relationships`,
   `milestones`, ...) or final `status` outside `naive.py`.
2. `naive.py` exists to be explained, not used. Its numbers are never reported as a model result.
3. Walk-forward only for honest results. A training cutoff's label window must close on or
   before the test cutoff.
4. The evaluation plan (`docs/EVALUATION_PLAN.md`) is fixed before test-fold results are read.
   Changing the target, horizon, splits or headline metric needs the owner's OK and a dated
   note in the plan.
5. Never weaken a test, the leakage guard, a tolerance or a seed to get a pass.
6. Real data stays outside the repository (`$STARTUP_DATA`). Commit code, docs and small
   aggregates the source licence allows. Credit the Crunchbase 2013 Snapshot as its licence asks.
7. Synthetic data is for tests and demos. Never present synthetic or US 2013 numbers as
   evidence about New Zealand ventures or about any live company.
8. Stay free: no accounts, keys or paid services without the owner's say-so.
9. Work on a short-lived branch and merge into `main` by pull request. Never push to `main`,
   tag or release unless the owner says so.
10. Report only what was run, and say what was not verified.

Agent roles (see the plan): lead writes code; a data auditor profiles data read-only; a leakage
red team may only add failing tests under `tests/`; an independent reviewer reads PRs against
the evaluation plan and answers PASS, PASS WITH NOTES or FAIL.

Supported: Python 3.12 on Linux and Windows (both in CI).
