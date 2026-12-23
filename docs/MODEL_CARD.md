# Model card

Structure after Mitchell et al. (2019). Numbers are in [RESULTS.md](RESULTS.md), which is generated from
the saved runs; this page repeats only what is needed to use the model safely.

## The model

- **What it is:** a logistic regression (scikit-learn) with median imputation, missing-value flags, scaling and
  one-hot encoding. Isotonic calibration, fitted on the last training cutoff, is optional. It helped in
  2009. On the sealed year it did not clearly improve the Brier score and cost 0.014 average precision.
- **Input:** thirteen features of a company. Eleven are built from events dated before a cutoff; sector and
  country are read from the 2013 snapshot
  ([list and reasons](MODEL_INFO_SHEET.md#5-is-every-feature-legitimate)).
- **Output:** a score for "raises a new round, is acquired or goes public within 24 months".
- **Version:** the code is in `src/startup_outcomes/final.py`. No fitted model is published.
- **Why this one:** neither gradient boosting nor a discrete-time hazard model beat it on the development
  folds, by the rule fixed in the [evaluation plan](EVALUATION_PLAN.md). CatBoost and TabICLv2, tried on the same
  folds after the sealed test, did not clearly beat it either
  ([notebook 12](../notebooks/12_newer_models.ipynb)).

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

| Logistic regression | Average precision | ROC AUC | Brier score |
| --- | ---: | ---: | ---: |
| Development, mean of 2007 to 2009 | 0.552 (0.538 to 0.568) | 0.715 (0.706 to 0.724) | 0.209 (0.206 to 0.212) |
| Sealed test, 2010 | 0.584 (0.567 to 0.599) | 0.741 (0.732 to 0.749) | 0.185 (0.182 to 0.188) |

**Gradient boosting did better on the sealed year** (average precision 0.606, ROC AUC 0.762). Logistic regression
stays *the* model of this card because it was chosen before that year was opened. Anyone building on this work
should compare the two again on their own data.

## Where it is weaker

- **Records that existed at the time.** On companies already in Crunchbase at the cutoff, development ROC AUC
  is lower than for everyone by 0.027 (0.012 to 0.043). In the sealed year it is higher by 0.020.
- **For exits.** On the development years ROC AUC is 0.723 for a new round but 0.601 for an acquisition or a
  listing. Sorting by total money raised does better for exits (0.627).
- **By stage.** Development ROC AUC inside one stage runs from 0.670 (stage not recorded) to 0.713 (Series A).
  On the sealed year the model is not clearly better than sorting by the date of the last round among angel and
  seed companies (0.729 against 0.710).
- **By sector.** Development ROC AUC runs from 0.63 (sector not recorded) and 0.66 (hardware and energy; health)
  to 0.79 (business services, including advertising).
- **Missing information.** Companies with no recorded sector or country rarely have a recorded event. The
  model uses this, and it may reflect record-keeping rather than business.
- **Probabilities.** Uncalibrated scores were too high in every test year. Part of the reason is that events became
  rarer over time.

## Ethical notes

- The features describe funding history, sector and place. Individual angel investors are counted by an id,
  like firms; no names or profiles of people are read.
- By permutation importance, money already raised is the strongest signal, so the model favours companies that were already funded
  well. Used for selection, it would repeat past funding patterns.
- Country is a feature. Lower scores outside the United States may reflect thinner records there or fewer
  events. The data cannot tell the two apart.
