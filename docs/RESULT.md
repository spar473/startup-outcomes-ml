# How much startup prediction survives an honest test?

![ROC AUC after each fix, for two models](figures/07_decomposition_with_sealed.png)

**The usual public-notebook recipe scores a ROC AUC of 0.806 on Crunchbase 2013. Tested honestly, the same model
scores 0.693 on 2007 to 2009 and 0.752 on 2010, a year held back until the end.** What is left is real but
modest. It is mostly skill at predicting the next funding round, and it is much weaker on exits.

*"Honest" means that every dated event used is from before the prediction date. Sector and country are read
from the 2013 file, because their history is not in the data.*

## How much was leakage?

The first and last bars ask different questions, so their gap is not the answer. On the same companies, the share
of apparent skill above chance that disappears is:

| Question held fixed | Gradient boosting | Logistic regression |
| --- | ---: | ---: |
| The recipe's own: acquired or listed by the end of the data | 35% (31% to 39%) | none; the honest score is higher |
| This study's: a new round or an exit within 24 months | 49% (46% to 51%) | 42% (40% to 44%) |
| The same, not counting what fewer training rows explain | 44% (41% to 46%) | 40% (38% to 43%) |

In the first row the training outcomes themselves use later information, so its honest side is not fully honest.
The second row is the harsher question: features read at the end of the data already include the very rounds
being predicted. The [figure](figures/03_same_question.png) shows it step by step. Asked on 30 June instead of
31 December, the shares are 51% and 43%.

**A separate trap is who is in the data.** A popular 923-company file leaves out companies still operating. A
model trained on it is right 79% of the time there when it predicts success, in a file where 65% succeed. On all
other funded companies, where 8% do, it is right 14% of the time.

## The honest score

The question: will a funded company raise again, be acquired or go public within 24 months? The sealed test
covers 13,039 companies on 31 December 2010, of which 33% did.

| Average precision, unless marked | 2007 to 2009 | Sealed 2010, scored once | Sealed ROC AUC |
| --- | ---: | ---: | ---: |
| Base rate | 0.340 | 0.328 | 0.500 |
| Sort by most recent round | 0.407 (0.396 to 0.420) | 0.452 (0.437 to 0.467) | 0.667 (0.657 to 0.678) |
| **Logistic regression, chosen in advance** | **0.552 (0.538 to 0.568)** | **0.584 (0.567 to 0.599)** | **0.741 (0.732 to 0.749)** |
| Gradient boosting | 0.542 (0.527 to 0.557) | 0.606 (0.589 to 0.622) | 0.762 (0.753 to 0.770) |
| Discrete-time hazard | 0.553 (0.539 to 0.569) | 0.579 (0.562 to 0.595) | 0.737 (0.727 to 0.745) |

*These models are tuned and use the investors' history. The figure above uses default settings and basic
features, so its boosting score for 2010 is a little lower. Sorting by most recent round is the best of five
one-column rules on 2010. On 2007 to 2009 the number of investors was the strongest, at 0.428.*

- **In practice:** 71% of the tenth that the chosen model scored highest had an event, against 33% of all.
- **It does not only tell stages apart.** Inside one stage its ROC AUC on 2010 is 0.685 to 0.751. Sorting by most
  recent round gives 0.645 to 0.710. The weak spot is angel and seed companies, where the model is not clearly
  better than that simple sort (ROC AUC 0.729 against 0.710).
- **It is much weaker on exits.** On 2007 to 2009 its ROC AUC is 0.723 for a new round and 0.601 for an exit,
  where sorting by total money raised does better (0.627). A model trained on exits alone reaches 0.668.
- **The choice of model did not hold.** On the earlier years boosting was no better, so the rule fixed in advance
  picked the simpler model. On 2010 boosting was better by 0.022 average precision (0.014 to 0.031). More
  training data may be the reason.
- **Newer models did not clearly do better.** On 2007 to 2009, CatBoost scored 0.544 and TabICLv2, a 2026 network
  pretrained on synthetic tables, 0.559, against 0.552 for logistic regression. CatBoost was slightly behind;
  TabICLv2's lead is not clear and averages 0.003 over five seeds ([figure](figures/12_challengers.png)). Both were tried after the sealed test, so
  they were not scored on 2010.
- **The line drawn in advance was not crossed.** Above a sealed ROC AUC of 0.78, the plan would have said that
  leakage is not the main story. The three scores it named are 0.741, 0.752 and 0.734.
- **Probabilities ran high:** by 11 to 14 points in 2007 and 2008, 6 in 2009 and 3 in 2010. Recalibrating
  helped in 2009 but not clearly in 2010 (curves for [2007 to 2009](figures/05_reliability.png) and
  [2010](figures/07_reliability.png)).

## What to keep in mind

- **An event is not a good investment.** A down round or a cheap acquisition also counts.
- **Many records were typed in later:** 87% of the companies at risk in 2007 were not on file yet, and 14% in 2010.
  Companies already on file scored 0.027 lower than everyone in 2007 to 2009 and 0.020 higher in 2010.
- **Some hindsight is left.** Companies with no sector or country rarely have an event, probably because nobody
  completed the profile of a company that went quiet. Without them the sealed ROC AUC is 0.725 for logistic
  regression and 0.748 for boosting. Over all companies, the investors' history
  stops helping if only what was on file is counted.
- **One sealed year is one draw,** and its first 12 months overlap the 2009 outcomes that helped to choose the
  model. The intervals cover which companies were tested, not which year.
- **If success were as rare as 1.9%,** the rate VCBench uses for its own, stricter definition, the same top tenth
  would be right about 9% of the time, if the hit rates carry over.
- **It is US-heavy data that ends in 2013.** It says nothing about New Zealand ventures or any live company.

## Check it

- **Two controls on the real data.** Deleting every later round, exit and closure changes no feature value at the
  2005 to 2009 dates. Models trained on shuffled outcomes score a ROC AUC of 0.49 to 0.50, so the scoring itself
  gives nothing away. Neither check can see hindsight in fields without a date or in how the file was compiled.
- **A second Crunchbase file tells a similar story.** One harmless-looking column, the round types a company has
  had, lifts the ROC AUC from 0.617 to 0.784, because it includes later rounds. Even the 0.617 is partly
  hindsight: which profile fields are blank gives 0.594 alone. Many companies are in both files.
- **Every number** is in [RESULTS.md](RESULTS.md), with its notebook and commit. The design was fixed in
  [EVALUATION_PLAN.md](EVALUATION_PLAN.md); its dated notes say what was added after the sealed test. That test
  ran once, at commit 11345ee, on 23 December 2026. Data problems are in the [data card](DATA_CARD.md).

*Data: Crunchbase 2013 Snapshot © 2013 (CC-BY).*
