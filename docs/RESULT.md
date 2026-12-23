# How much startup prediction survives an honest test?

**In plain words.** We tested whether public records from before a given date can tell which funded startups will
raise money again, be bought or go public in the next two years. Some skill survives: among companies whose
funding rounds were already on file, the tenth ranked highest had such an event about twice as often as the average
company (1.8 times in 2007 to 2009, 2.4 times in 2010). For screening, that is at most a starting point for the
odds of a next round: it is weak on exits and says nothing about New Zealand or any live company.

![ROC AUC after each fix, for two models](figures/07_decomposition_with_sealed.png)

**Asked the same 24-month question, boosting loses 49% (46% to 51%) of its apparent skill above chance once it may
use only the past, and logistic regression loses 42% (40% to 44%).** The figure compares different questions: the
usual public-notebook recipe scores a ROC AUC of 0.806, and the same model tested honestly scores 0.693 on 2007 to
2009 and 0.752 on 2010, a year held back until the end. What is left is mostly skill at predicting the next round.

*"Only the past" means that every dated event used is from before the prediction date. Sector and country are read
from the 2013 file, because their history is not in the data.*

## How much was leakage?

On the same companies, the share of apparent skill above chance that disappears is:

| Question held fixed | Gradient boosting | Logistic regression |
| --- | ---: | ---: |
| This study's: a new round or an exit within 24 months | 49% (46% to 51%) | 42% (40% to 44%) |
| The same, not counting what fewer training rows explain | 44% (41% to 46%) | 40% (38% to 43%) |
| The recipe's own: acquired or listed by the end of the data | 35% (31% to 39%) | none; the honest score is higher |

The first row is the harsher question: features read at the end of the data already include the very rounds being
predicted ([step by step](figures/03_same_question.png)). In the last row the training outcomes still use later
information.

**On the recipe's own question, the leak is a boosting story.** Reading the same features at the end of the data, not
at the cutoff, lifts boosting from 0.757 to 0.832 (random split) and barely moves logistic regression, 0.704 to 0.709.
On the 24-month question both exploit it: boosting goes from 0.765 to 0.907, logistic regression from 0.747 to 0.867.

**A separate trap is who is in the data.** A popular 923-company file leaves out companies still operating. A model
trained on it is right 79% of the time there when it predicts success, in a file where 65% succeed. On all other funded
companies, where 8% do, it is right 14% of the time.

## The honest score

The question: will a funded company raise again, be acquired or go public within 24 months? The sealed test
covers 13,039 companies on 31 December 2010, of which 33% did.

| Average precision, unless marked | 2007 to 2009 | Sealed 2010, scored once | Sealed ROC AUC |
| --- | ---: | ---: | ---: |
| Base rate | 0.340 | 0.328 | 0.500 |
| Sort by most recent round | 0.407 (0.396 to 0.420) | 0.452 (0.437 to 0.467) | 0.667 (0.657 to 0.678) |
| **Logistic regression, chosen in advance** | **0.552 (0.538 to 0.568)** | **0.584 (0.567 to 0.599)** | **0.741 (0.732 to 0.749)** |
| Gradient boosting | 0.542 (0.527 to 0.557) | 0.606 (0.589 to 0.622) | 0.762 (0.753 to 0.770) |

*Tuned models that use the investors' history. The figure above uses default settings and basic features.*

**Honest by event date is not honest by what was known.** Of the companies at risk in 2007, 87% were typed into
Crunchbase after that date; in 2010 it was 14%. So the plan fixed three groups of test companies to score apart:

| AP = average precision | ROC AUC, 2007–09 | AP, 2007–09 | ROC AUC, 2010 | AP, 2010 |
| --- | ---: | ---: | ---: | ---: |
| Added later: logistic | 0.706 (0.693 to 0.718) | 0.500 (0.480 to 0.521) | 0.668 (0.642 to 0.693) | 0.530 (0.491 to 0.571) |
| Added later: boosting | 0.693 (0.682 to 0.705) | 0.482 (0.463 to 0.502) | 0.698 (0.673 to 0.723) | 0.566 (0.528 to 0.609) |
| Company on file: logistic | 0.688 (0.671 to 0.705) | 0.601 (0.579 to 0.627) | 0.761 (0.751 to 0.770) | 0.597 (0.580 to 0.616) |
| Company on file: boosting | 0.684 (0.667 to 0.700) | 0.604 (0.583 to 0.630) | 0.778 (0.769 to 0.787) | 0.618 (0.601 to 0.635) |
| All rounds on file too: logistic | 0.699 (0.679 to 0.721) | 0.588 (0.563 to 0.620) | 0.766 (0.756 to 0.776) | 0.584 (0.564 to 0.602) |
| All rounds on file too: boosting | 0.697 (0.678 to 0.717) | 0.592 (0.566 to 0.624) | 0.784 (0.774 to 0.794) | 0.609 (0.589 to 0.627) |

**The 2007 to 2009 headline is probably flattered, by up to about 0.03 ROC AUC.** With the company and all its rounds on
file, ROC AUC is 0.016 lower than for everyone for logistic regression (0.035 lower to 0.002 higher) and 0.008 lower for
boosting (0.028 lower to 0.011 higher), neither clear of zero. With only the company on file it is 0.027 and 0.022 lower,
both clear. On 2010 the sign turns: 0.026 and 0.022 *higher* with all rounds on file. AP is not comparable across groups,
because their event rates differ. Training still uses late records.

- **Years differ.** By test year, 2007 to 2010, boosting's ROC AUC is 0.682, 0.698, 0.735 and 0.762, and logistic
  regression's 0.709, 0.708, 0.729 and 0.741 ([figure](figures/13_by_year.png)). Boosting's swing from 2007 to 2009 is
  larger than its step from 0.794 to 0.757 in the first figure, so one sealed year is one draw. Later years also have more
  training data.
- **It does not only tell stages apart.** Inside one stage logistic regression's ROC AUC on 2010 is 0.685 to 0.751. For
  angel and seed companies (0.729) it is not clearly better than sorting by most recent round (0.710).
- **It is much weaker on exits.** On 2007 to 2009 its ROC AUC is 0.723 for a new round and 0.601 for an exit,
  where sorting by total money raised does better (0.627).
- **The choice of model did not hold.** On the earlier years boosting was no better, so the rule fixed in advance
  picked the simpler model. On 2010 boosting was better by 0.022 average precision (0.014 to 0.031).
- **Newer models did not clearly do better** on 2007 to 2009 ([CatBoost and TabICLv2](figures/12_challengers.png)).
- **The line drawn in advance was not crossed.** Above a sealed ROC AUC of 0.78, leakage would not have been the main
  story. The three scores that the plan named are 0.741, 0.752 and 0.734. Boosting's 0.784 in the last row above is not
  one of them: it covers only part of the companies.
- **Probabilities ran high,** by 3 to 14 points a year ([2010](figures/07_reliability.png)).

## What to keep in mind

- **An event is not a good investment.** A down round or a cheap acquisition also counts.
- **Some hindsight is left.** A blank sector or country probably marks a company that went quiet. Without such companies
  the sealed ROC AUC is 0.725 for logistic regression and 0.748 for boosting. Over all companies, the investors'
  history stops helping if only what was on file is counted.
- **The intervals cover which companies were tested, not which year.** The first 12 months of the sealed year also
  overlap the 2009 outcomes that helped to choose the model.
- **It is US-heavy data that ends in 2013.**

## Check it

- **Two controls on the real data.** Deleting every later round, exit and closure changes no feature value at the
  2005 to 2009 dates. Models trained on shuffled outcomes score a ROC AUC of 0.49 to 0.50. Neither can see hindsight in
  fields without a date.
- **A second Crunchbase file tells a similar story.** One harmless-looking column, the round types a company has had,
  lifts the ROC AUC from 0.617 to 0.784, because it includes later rounds.
- **Every number** is in [RESULTS.md](RESULTS.md), with its notebook and commit. The design was fixed in
  [EVALUATION_PLAN.md](EVALUATION_PLAN.md); its dated notes say what was added after the sealed test. That test
  ran once, at commit 11345ee, on 23 December 2026; the 2010 columns by record group re-slice its saved
  predictions, with no refit. Data problems are in the [data card](DATA_CARD.md).

*Data: Crunchbase 2013 Snapshot © 2013 (CC-BY).*
