# Model card

Structure after Mitchell et al. (2019). Numbers are in [RESULTS.md](RESULTS.md), which is generated from
the saved runs; this page repeats only what is needed to use the model safely.

## The model

- **What it is:** a logistic regression (scikit-learn) with median imputation, missing-value flags, scaling and
  one-hot encoding. Isotonic calibration, fitted on the last training cutoff, is applied when a probability
  is needed rather than a ranking.
- **Input:** thirteen features of a company, all built from events dated before a cutoff
  ([list and reasons](MODEL_INFO_SHEET.md#5-is-every-feature-legitimate)).
- **Output:** a score for "raises a new round, is acquired or goes public within 24 months".
- **Version:** the code is in `src/startup_outcomes/final.py`. No fitted model is published.
- **Why this one:** neither gradient boosting nor a discrete-time hazard model beat it on the development
  folds by the rule fixed in the [evaluation plan](EVALUATION_PLAN.md).

## Intended use

- **For:** showing how evaluation choices change a result, and as a baseline for other studies.
- **Not for:** investment decisions, scoring a live company, judging founders or staff, or any statement about
  New Zealand ventures. The data is US-heavy and ends in 2013.

## Data

- **Training and test:** `crunchbase2013`, companies at risk on 31 December of 2005 to 2010.
- **Success here means** another funding event or an exit. It does not mean a good investment: a down round, a
  small debt round or a fire-sale acquisition all count as 1.
- See the [data card](DATA_CARD.md) and the [datasheet](DATASETS.md).

## Performance

<!-- sealed -->

## Where it is weaker

- **Records that existed at the time.** On companies already in Crunchbase at the cutoff, development ROC AUC
  is lower than for everyone by 0.027 (0.012 to 0.043).
- **By sector.** Development ROC AUC runs from 0.66 (hardware and energy; health) to 0.79 (business services,
  including advertising).
- **Missing information.** Companies with no recorded sector or country rarely have a recorded event. The
  model uses this, and it may reflect record-keeping rather than business.
- **Probabilities.** Uncalibrated scores were too high in every development year, because events became rarer
  over time.

## Ethical notes

- The features describe funding history, sector and place. No data about people is read.
- Money already raised is the strongest signal, so the model favours companies that were already funded
  well. Used for selection, it would repeat past funding patterns.
- Country is a feature. Lower scores outside the United States partly reflect thinner records there.
