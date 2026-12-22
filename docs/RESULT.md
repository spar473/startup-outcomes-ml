# How much startup prediction survives an honest test?

![ROC AUC after each fix, for two models](figures/07_decomposition_with_sealed.png)

**The usual public-notebook recipe scores a ROC AUC of 0.806 on Crunchbase 2013. Tested honestly, the same model
scores 0.693 on 2007 to 2009 and 0.752 on 2010, a year held back until the end.** What is left is real but
modest, and it is mostly skill at predicting the next funding round. It is much weaker on exits.

The first and last bars ask different questions, so their gap is not the size of the leak. On the same companies,
the share of apparent skill above chance that disappears depends on the question:

| Question held fixed | Gradient boosting | Logistic regression |
| --- | ---: | ---: |
| The recipe's own: acquired or listed by the end of the data | 35% (31% to 38%) | none; the honest score is higher |
| This study's: a new round or an exit within 24 months | 49% (46% to 51%) | 42% (40% to 44%) |
| The same, not counting what fewer training rows explain | 44% (41% to 46%) | 40% (38% to 43%) |

The second row is the harsher question. Features read at the end of the data already include the very rounds being
predicted, so the leaky model is partly reading the answer. Asked on 30 June instead of 31 December, the shares
are nearly the same: 51% and 43%.

![The same question throughout](figures/03_same_question.png)

*"Honest" means that every dated event used is from before the prediction date. Sector and country are read
from the 2013 file, because their history is not in the data.*

## Where the score goes

For gradient boosting, bar by bar in the first figure:

| Change | ROC AUC |
| --- | --- |
| Same recipe on the study's companies | 0.806 to 0.794 |
| Features as they stood on the prediction date | down to 0.757 |
| A 24-month outcome, which is easier to rank | up to 0.765 |
| No company in both training and test | down to 0.750 |
| Training on the past only (about a third of this step is simply having fewer rows) | down to 0.693 |

A separate trap is who is in the data. A model trained on a popular 923-company file, which leaves out companies
still operating, is right 79% of the time there when it predicts success, but 65% of that file are successes. On
all other funded companies, where 8% are, it is right 14% of the time.

## The honest score

Of 13,039 funded companies at risk on 31 December 2010, 33% raised again, were acquired or went public within
24 months. The models learned from 2005 to 2008. They are tuned and also use the investors' history, so boosting scores a
little higher here than in the first figure, which keeps to default settings and basic features.

| Sealed test, scored once | Average precision | ROC AUC |
| --- | ---: | ---: |
| Base rate | 0.328 | 0.500 |
| Best one-column rule: sort by most recent round* | 0.452 (0.437 to 0.467) | 0.667 (0.657 to 0.678) |
| **Logistic regression, chosen in advance** | **0.584 (0.567 to 0.599)** | **0.741 (0.732 to 0.749)** |
| Gradient boosting | 0.606 (0.589 to 0.622) | 0.762 (0.753 to 0.770) |
| Discrete-time hazard | 0.579 (0.562 to 0.595) | 0.737 (0.727 to 0.745) |

*\* Picked after the test as the strongest of five on this year. On 2007 to 2009 the strongest was the number of
investors.*

- **In practice:** 71% of the tenth of companies that the chosen model scored highest had an event, against
  33% of all.
- **It does not only tell stages apart.** Among companies of one stage its ROC AUC on 2010 runs from 0.685 (stage
  not recorded) to 0.751 (Series A). Sorting by most recent round gives 0.645 to 0.710. The weak spot is angel and
  seed companies: there the model is not clearly better than that simple sort (0.729 against 0.710).
- **It is much weaker on exits.** On 2007 to 2009 its ROC AUC is 0.723 for a new round and 0.601 for being
  acquired or listed. For exits, simply sorting companies by total money raised does better (0.627). A model
  trained on exits alone reaches 0.668.
- **The choice of model did not hold.** On 2007 to 2009 boosting was no better than logistic regression, so the
  rule fixed in advance picked the simpler one. On 2010 boosting was better by 0.022 average precision (0.014 to
  0.031). More training data may be the reason: with default settings on 2009, boosting trails by 0.031 ROC AUC
  with 1,500 training rows and by 0.002 with 11,660. The model for 2010 had 19,533.
- **The line drawn in advance was not crossed.** The plan said that a sealed ROC AUC above 0.78 would mean that
  leakage is not the main story. The three scores it named are 0.741, 0.752 and 0.734.
- **Probabilities ran high** in every test year: by 11 to 14 points in 2007 and 2008, 6 in 2009 and 3 in 2010.
  Recalibrating helped in 2009 but not clearly in 2010.

![Development and sealed scores](figures/07_sealed_scores.png)

## What to keep in mind

- **An event is not a good investment.** A down round or a cheap acquisition also counts.
- **Some hindsight is left.** Companies with no sector or country rarely have an event, probably because nobody
  completed the profile of a company that went quiet. Without them the sealed ROC AUC is 0.725 for logistic
  regression and 0.748 for boosting.
- **Many records were typed in later.** In 2007 to 2009, companies already on file scored 0.027 lower than
  everyone; in 2010, 0.020 higher. At
  the 2007 date, 87% of the companies at risk were not on file yet; at the 2010 date, 14%. The investor history, one
  of the features, no longer helps if only what was on file is counted; in 2007 and 2008 it then hurts.
- **One sealed year is one draw.** The intervals cover which companies were tested, not which year. Fitting the
  2007 to 2009 models again on resampled training companies spreads their ROC AUC over about 0.014.
- **The held-back year was not fully untouched.** The 2009 outcomes, used to choose the model, overlap the
  sealed period by 12 months.
- **If success were as rare as 1.9%,** the rate VCBench uses for its own, stricter definition, the same top tenth
  would be right about 9% of the time. This assumes that the hit rates carry over.
- **It is US-heavy data that ends in 2013.** It says nothing about New Zealand ventures or any live company.

## A second look at another export

A later Crunchbase file has one row per company. The question there: on the day of its first round, will a
company raise again within two years? Using nothing from later rounds, the ROC AUC is 0.617, and between 0.544
and 0.669 depending on how to count the 20% of companies for which the file cannot say. Much of that may be
hindsight: knowing only which profile fields are blank gives 0.594. With the blanks filled in, logistic regression
scores 0.565 and boosting 0.589. One harmless-looking column, the round types a company has had, lifts 0.617 to
0.784, because the file also lists types from later rounds. Many of these companies are also in the main dataset.

## Check it

Two controls on the real data came out clean. After deleting everything dated on or after each prediction date,
not one feature value changed; read at the end of the data instead, the features of 33% to 54% of companies
change. And models trained on shuffled outcomes score a ROC AUC of 0.49 to 0.50, which is chance. Neither control
can see hindsight in a field without a date, such as a blank sector, or in records typed in later.

All numbers come from [RESULTS.md](RESULTS.md), which names the notebook and commit behind each table. The
design was fixed in [EVALUATION_PLAN.md](EVALUATION_PLAN.md), with dated changes; it also says what was added
after the sealed test. That test ran once, at commit 11345ee, on 23 December 2026. Data problems are in the
[data card](DATA_CARD.md).

*Data: Crunchbase 2013 Snapshot © 2013 (CC-BY).*
