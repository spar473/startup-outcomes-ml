# How much startup prediction survives an honest test?

![ROC AUC after each fix, for two models](figures/07_decomposition_with_sealed.png)

**Most of the skill survives, but less than the usual recipe shows.** The recipe of public notebooks scores a
ROC AUC of 0.806 on Crunchbase 2013. When a model may only use what was known at the time, the same model
scores 0.693 on average over 2007 to 2009, and 0.752 on a year held back until the end. About a fifth to a
third of the apparent skill above chance was leakage.

The held-back year was kinder to the models than the development years, and it overturned one conclusion.
Both are reported below as they came out.

## Where the difference goes

- **When features are measured matters most for flexible models.** The same features read at the end of the
  data, not on the prediction date, add 0.075 to gradient boosting and 0.005 to logistic regression. Boosting
  is better at finding a leak.
- **A random split hides time.** Training only on the past costs boosting another 0.057. About a third of
  that is simply having fewer rows to learn from.
- **The usual label is a different question.** "Acquired or listed by the end of the data" rewards old
  companies. The honest question is whether something happens in the next 24 months.
- **Survivorship is a separate trap.** A model trained on a popular 923-company file, which leaves out
  companies still operating, is right 79% of the time on that file when it predicts success. On all other
  funded companies it is right 14% of the time.

## The honest score

Of 13,039 funded companies at risk on 31 December 2010, 33% raised again, were acquired or went public within
24 months. The models learned from 2005 to 2008.

| Sealed test, scored once | Average precision | ROC AUC |
| --- | ---: | ---: |
| Base rate | 0.328 | 0.500 |
| **Logistic regression, chosen in advance** | **0.584 (0.567 to 0.599)** | **0.741 (0.732 to 0.749)** |
| Gradient boosting | 0.606 (0.589 to 0.622) | 0.762 (0.753 to 0.770) |
| Discrete-time hazard | 0.579 (0.562 to 0.595) | 0.737 (0.727 to 0.745) |

- **In practice:** of the tenth of companies the chosen model scored highest, 71% had an event, against 33%
  of all.
- **The choice of model did not hold.** On 2007 to 2009 boosting was no better than logistic regression, so the
  rule fixed in advance picked the simpler one. On 2010 boosting was better by 0.022 average precision (0.014
  to 0.031). The earliest year, with little training data, decided the choice.
- **Probabilities ran high.** The chosen model was too optimistic in every test year: by 11 to 14 points in
  2007 and 2008, 6 in 2009 and 3 in 2010. Recalibrating on the last training year removed most of the error in
  2009 and overshot slightly in 2010.

![Development and sealed scores](figures/07_sealed_scores.png)

## What this shows, and what it does not

- **It shows ranking skill for "something happens next", mostly more funding.** It does not show that the
  companies picked were good investments. A down round or a cheap acquisition also counts.
- **The strongest signals are money already raised and the size of the last round.** The model mostly finds
  companies that investors had already backed well.
- **If success were as rare as 1.9%,** the rate used by VCBench, the same top tenth would be right about 9% of
  the time, not 71%.
- **"Honest about time" is not the same as "available at the time".** Crunchbase filled in many records
  later. In 2007 to 2009, companies already on file scored 0.027 lower than everyone; in 2010 they scored 0.020
  higher. Part of the investor history was also typed in later, and without that part the feature no
  longer helps.
- **Year-to-year change is larger than the intervals.** They cover the luck of which companies were tested,
  not of which year. One sealed year is one draw.
- **The held-back year was not untouched.** The 2009 outcomes, used to choose the model, overlap the sealed
  period by 12 months.
- **It is US-heavy data that ends in 2013.** It says nothing about New Zealand ventures or any live company.

## A second look

On a later one-row-per-company Crunchbase export, the honest question is harder: on the day of its first
round, will a company raise again within two years? The honest ROC AUC is 0.617. Adding one harmless-looking
column, the round types the company has had, lifts it to 0.784, because the file also lists types from later
rounds.

## Check it

All numbers come from [RESULTS.md](RESULTS.md), which names the notebook and commit behind each table. The
design was fixed in [EVALUATION_PLAN.md](EVALUATION_PLAN.md), with dated changes. The sealed test ran once, at
commit 11345ee, on 23 December 2026. Data problems are in the [data card](DATA_CARD.md).

*Data: Crunchbase 2013 Snapshot © 2013 (CC-BY).*
