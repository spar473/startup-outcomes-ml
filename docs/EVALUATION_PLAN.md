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

### 2026-12-23: a sealed test period (approved by the owner, Kevin, on 2026-12-23)

Written before any model had been fitted to real data. At this point only file shapes and date
ranges had been read (they are in `data_registry.yaml`).

- **What the dates allow.** The last dated event in `crunchbase2013` is 2013-12-12, so the
  31 December 2011 cutoff would need labels up to 2013-12-31 and is refused as censored. The usable
  cutoffs are 2005 to 2010, not 2005 to 2011 as written above.
- **Sealed test:** cutoff 2010-12-31, trained on cutoffs 2005 to 2008. It is scored once, at the
  end, in `notebooks/07_sealed_test.ipynb`, and the commit it ran on is logged in `docs/LOG.md`.
- **Development folds:** test cutoffs 2007, 2008 and 2009. Every choice of model, feature,
  hyperparameter and calibration uses these only.
- **After the sealed score is read:** no tuning, and no re-run except for a bug fix, which is logged.

Fixed in advance for the sealed run:

- The whole ladder is scored in that one run, with one model named beforehand as *the* model.
- "Better" means that the 95% interval of the paired difference in mean average precision excludes
  zero (bootstrap over companies, 1,000 resamples). If it does not, the simpler model is the model.
- Hyperparameters are tuned by walk-forward validation inside the training cutoffs. The 24-month gap
  leaves no inner fold when only 2005 and 2006 are available, so test folds 2007 and 2008 use the
  default settings. Fold 2009 has one inner fold and the sealed fold has two.
- Precision is also restated at a 1.9% base rate, for comparison with VCBench.

Clarification, not a change: this source writes some undisclosed amounts as 0. The plan says "missing
is not zero", so a zero amount is read as missing.

### 2026-12-23: a pre-registered check for backfilled records (an addition, not a change)

Also written before any model had been fitted to real data. The data audit shows that much of the
study population was typed into Crunchbase after the cutoff (87% at the 2007 cutoff, 34% at 2009). An
event dated before t is not always an event *known* before t, and a company may have been added
because it did well. The target, population and headline metric stay as they are. In addition:

- Development and sealed predictions are re-scored separately on companies whose record was created
  before the cutoff and on those added later. No model is refitted or chosen on this basis.
- If the score on already-recorded companies is lower, the write-up says that the headline honest
  score is itself flattered, and by how much.

**Extended the same day, after the first development run but before any backfill score was read.** An
independent audit found that a recorded company can still have rounds that were typed in later. At the
2009 cutoff, 6,566 of 9,885 companies were on file, but only 5,074 were on file with every round (counts
before the post-IPO rule below; the population is now 9,882). So
three groups are scored: *added later*, *company on file*, and *company and all its rounds on file*.

### 2026-12-23: how the leakage decomposition is built (an addition, not a change)

Drafted before the first real run, but first committed after it (in bb76b7b), so the history cannot
prove the order. Read it as a design note, not as pre-registration.

- **Same rows, same learner.** Every step after the first is scored on the same rows: the companies at
  risk at the development test cutoffs (2007, 2008, 2009). All steps use the same gradient boosting
  settings. The metric is the mean over the three cutoffs, with intervals from resampling companies.
- **The path:** (0) public-notebook replication, one row per company, on its own random test set;
  (1) the same leaky features and final-status label on the study rows, random split; (2) features as
  of the cutoff; (3) the 24-month label; (4) no company on both sides of the split; (5) walk-forward.
  The sealed score is added at the end, after everything else is fixed.
- **Metric for the figure: ROC AUC.** Step 3 changes the label and so the base rate, and average
  precision moves with the base rate even when ranking skill does not. Average precision, the
  headline metric for the honest models, is in the table beside its base rate.
- **Order matters**, so the share of the drop given to each fix is also averaged over every order of
  applying them (Shapley values over features, label and split).

### 2026-12-23: corrections after the first development run

The first development run (commit 3b72ffd plus uncommitted code) was read before these were made. They
come from the red team and the data audit, not from the scores, and all of them were made before the
sealed test.

- The sealed cutoff is now a fixed date in the code. Before this, a 12-month horizon would have made
  2011 the held-back year and scored 2010. That never happened on real data.
- Three feature definitions did not follow "missing is not zero": unrecorded investors were 0, an
  undisclosed last round was replaced by an older amount, and impossible founding dates were used.
- A company with a post-IPO round before t is public before t, so it is not at risk. This narrows the
  population by 2 to 5 companies per cutoff. It applies the rule "not public before t" to a second kind
  of evidence, but development scores had been read, so the owner was asked. The
  owner confirmed it on 2026-12-23 (`docs/QUESTIONS.md`).
- Early stopping in gradient boosting is off. The library switched it on only for larger folds and
  then validated on random rows.

### 2026-12-23: after the independent review, before the sealed test

- **Two learners in the decomposition.** The review showed that the size of the leak depends on the
  model. So the path is now run for gradient boosting and for logistic regression, both with default
  settings and base features, and step 0 uses the same settings as the rest. This was chosen after the
  boosting path had been read.
- **The last development fold overlaps the sealed window.** Labels for the 2009 test cutoff run to
  31 December 2011, and the sealed window opens on 31 December 2010. So 12 months of the sealed
  outcome period had already been seen, indirectly, when the 2009 fold was used for choices. The sealed
  training cutoffs (2005 to 2008) close on 31 December 2010, so nothing overlaps in training. The
  sealed test is therefore clean for fitting, and close to clean, but not perfectly so, for choices.

**Frozen for the sealed run** (`src/startup_outcomes/final.py`, `src/startup_outcomes/sealed.py`):

- *The* model is logistic regression on the base features plus the investor track record. On the
  development folds neither boosting nor the hazard model beat it by the rule above.
- Also scored in the same run: the base rate, boosting and the hazard model on the same features; the
  model after isotonic calibration; the two default models of the decomposition; the three record groups.
- What would count against the study's story, fixed in advance: a sealed mean ROC AUC above 0.78 (within
  0.03 of the naive 0.81) would mean that leakage is not the main story. A boosting score clearly above
  logistic would mean that the choice made on the development folds did not hold.

### 2026-12-23: after the second independent review, before the sealed test

- **The ranking of the two learners is not stable.** Boosting minus logistic, final features, by test year:

  | 31 December | Average precision | ROC AUC |
  | --- | ---: | ---: |
  | 2007 | -0.036 (-0.054 to -0.017) | -0.028 (-0.038 to -0.018) |
  | 2008 | -0.002 (-0.014 to 0.010) | -0.010 (-0.017 to -0.002) |
  | 2009 | +0.007 (-0.002 to 0.016) | +0.0065 (0.0019 to 0.0110) |

  Only 2007 is clearly in favour of logistic on both metrics, and there the training set is small and
  untuned. The sealed year looks more like 2009. *The* model stays logistic regression, because the rule
  was fixed first and boosting does not clear it. A small boosting lead on the sealed test would agree with
  2009, and would not by itself overturn the study.
- **The 0.78 line, made exact.** It applies to the best of the two default models of the decomposition and
  to *the* model: if any of the three has a sealed ROC AUC above 0.78, leakage is not the main story.
- **What the sealed run saves.** The predictions go to the git-ignored `outputs/sealed/` before any metric
  is computed, and their SHA-256 goes into the result. The run needs a clean and known commit, a run that
  breaks halfway cannot be repeated silently, and a bug-fix re-run never replaces the first result.
- **Added to the sealed summary**, all from the same predictions: paired differences in ROC AUC, calibrated
  minus raw, the gap between companies on file and everyone, and precision at fixed recall.
- **Added to the sensitivity checks** (development only): blank sector and country hidden, and the investor
  track record limited to rounds on file at the cutoff.

### 2026-12-23: additions after the sealed test (third independent review)

The sealed test had been read when these were written. They explain and qualify; they choose nothing. The
target, horizon, splits, headline metric, model and sealed result are unchanged.

- **The size of the leak, with the question held fixed.** The planned path changes the label on the way, and
  the 24-month label is easier to rank, so the drop from first to last bar understates the leak. A second
  path keeps the 24-month label and the same development rows from the first bar on. The planned path stays
  the first figure.
- **Model against one-column rules, each half of the label, and a learning curve,** on the development folds.
- **The saved sealed predictions, described further:** next to one-column rules, and split by whether sector
  and country are filled in. No model is fitted or scored again.
- **Blank fields in the flat file:** the honest score with blanks filled in, and with nothing but the blanks.
- **A mid-year check:** the fixed-question comparison repeated for 30 June 2007 to 2009, to see whether the
  answer hangs on year ends. Written here before it was run.
- **Within-group skill:** the same predictions, scored inside each stage and inside groups by time since the
  last round, on the development folds and on the saved sealed predictions. A buyer compares companies of one
  stage, and a company with no round for years is easy to rank last. Written here before it was run.
- **Refit spread:** the published intervals resample test companies only. On the development folds, both learners
  are refitted on resampled training companies, and the leaky first step on other random splits. Written here
  before it was run.
- **Two controls on the real data.** *Rewind:* delete every event dated on or after each cutoff, blank the final
  status and the snapshot totals, and rebuild the features; nothing may change. *Shuffled labels:* train on
  labels shuffled inside each training year; the honest test must then score about 0.5. Written here before they
  were run.

### 2026-12-23: two newer models, asked for by the owner after the sealed test

Written here before either model was run on real data.

- **Models:** CatBoost, and TabICLv2 (checkpoint `tabicl-classifier-v2-20260212`, a network pretrained on synthetic
  tables, so it cannot remember real companies). Same features, folds and test rows as the ladder.
- **Development years only** (test cutoffs 2007, 2008, 2009). The sealed year 2010 has been read, so it cannot judge a
  new model. *The* model and the sealed result do not change, whatever comes out.
- **Settings:** CatBoost is tuned like the other models, inside each fold's training years, over depth 4 or 6 and 300
  or 1,000 trees; its own defaults where no inner fold exists. TabICLv2 runs on its defaults and is not tuned.
- **The question:** mean average precision of the three years, against logistic regression. "Better" means that the
  95% interval of the paired difference is above zero. The same against gradient boosting is reported too. That
  makes four comparisons, so an interval that only just clears zero is weak evidence.
- **Also reported:** each year, ROC AUC, Brier score, and the spread over five random seeds.

### 2026-12-23: after an outside review (an addition, not a change)

Written after the numbers below had been read. The target, horizon, population, splits, headline metric, model and sealed
result are unchanged.

- **Boosting beside logistic regression in the three record groups.** The check above was planned for the predictions in
  general, but had been reported for *the* model only. The development models are fitted again and must give the scores in
  `ladder.json`. The 2010 groups are a re-slice of the sealed run, no refit.
- **The 0.78 line does not apply to a group.** It was set for three scores on all companies. Tuned boosting scores 0.784
  on the 2010 companies with all rounds on file. That does not cross the line, and is stated on the result page.
- **ROC AUC by test year,** read from `ladder.json` and `sealed_test.json`.
