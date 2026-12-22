# Evaluation plan

Fixed on 2026-12-22, before any result on real data was read. Changes need the owner's OK and a
dated entry under "Changes" at the end.

## Question

On public startup data, how much of the reported predictive skill is real once every feature is
built as of the prediction date, labels use a fixed horizon, and splits move forward in time?

## Population and unit

- Unit: one company at one cutoff date t (31 December of each year).
- At risk at t: raised at least one recorded round before t, and not acquired, public or
  recorded closed before t.

## Target

- `y = 1` if the company raised a new round, was acquired or went public in [t, t + 24 months).
- `y = 0` otherwise, including recorded closure and silence.
- A cutoff is used only if t + 24 months is on or before the data end (no censored labels).

## Features (as of t, from events dated before t)

Round count, log total raised, log last round size, months since first and last round, company
age, distinct investors, highest stage reached, share of rounds with unknown amount, category,
country. Unknown values stay missing; missing is not zero.

## Splits

Walk-forward. For test cutoff T, train on every cutoff c with c + 24 months <= T. With data ending
in December 2013 the cutoffs run 2005 to 2011; the first test fold is 2007.

## Model ladder

1. Base rate (training positive rate).
2. Logistic regression (median impute with missing flags, scaling, one-hot for categories).
3. Gradient boosting (scikit-learn `HistGradientBoostingClassifier`, fixed seed).

A rung is kept only if it beats the rung below on mean walk-forward average precision. Week 2
adds calibration (isotonic, fitted on the last training fold) and a discrete-time hazard model;
those are additions to this plan, not changes.

## Metrics

- Headline: average precision (PR-AUC) per test fold, and its mean across folds.
- Also: ROC AUC, Brier score, precision at k (k = number of positives), top-decile lift,
  reliability table by decile.
- The naive replication (snapshot aggregates, final-status label, random 80/20 split) is reported
  beside the honest results as the number to explain, never as a result.

## What would change the conclusion

- If the honest ladder's best mean ROC AUC is within 0.03 of the naive replication, leakage is not
  the main story and the write-up says so.
- If gradient boosting does not beat logistic regression, the simpler model is the result.

## Changes

None yet.
