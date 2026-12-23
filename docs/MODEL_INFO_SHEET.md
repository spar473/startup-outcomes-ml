# Model info sheet

The questions are paraphrased from the model info sheet template of Kapoor and Narayanan
([reproducible.cs.princeton.edu](https://reproducible.cs.princeton.edu/), read on 2026-12-23). The sheet
asks for the arguments that a model does not suffer from leakage.

## 1. The report

1. **Author:** the repository owner, Sooyoung (Kevin) Park.
2. **Title:** startup-outcomes-ml: how much startup success prediction survives an honest test. See
   [RESULT.md](RESULT.md).
3. **Link:** this repository. There is no paper and no DOI.
4. **Licences:** the main data is the Crunchbase 2013 Snapshot © 2013, CC-BY. The owner confirmed
   which copy it is ([DATASETS.md](DATASETS.md)). No trained model is shared.
5. **Contact:** through the issues of this repository.

## 2. The claim

6. **What is claimed:** on Crunchbase 2013 data, the usual public-notebook setup scores a ROC AUC of 0.806. With
   features, labels and splits that respect time, the same model scores 0.693 (2007 to 2009) and 0.752 (sealed
   year 2010). On the same companies, the share of ranking skill above chance that is lost is
   35% for boosting on the recipe's own label and 49% on the 24-month label. The second is the harsher question: the
   leaky features already include the rounds being predicted. Which model is best is not stable from year to year.
7. **Population and sample:** (a) venture-funded companies recorded by Crunchbase that are still private and
   active at a cutoff date. (b) All such companies in the snapshot at 31 December of 2005 to 2010: 2,028 to
   13,039 companies per cutoff.
8. **Where it does not apply:** companies outside Crunchbase, later years, other definitions of success, New
   Zealand (34 funded companies in the data) and any single live company.

## 3. Is the split kept at every step?

9. **Type of split:** walk-forward by date. Test cutoffs 2007, 2008 and 2009 for development, and 2010 as a
   sealed test scored once.
10. **Duplicates:** exact duplicate rounds are merged before anything else. There is one row per company
    and cutoff.
11. **Dependent rows:** the same company can appear at several cutoffs. Intervals resample whole companies.
    Scoring each company with a model that never saw it changes ROC AUC by about 0.002.
12. **Preprocessing:** drop undated events, read zero amounts as missing, build features as of the cutoff,
    median imputation with missing flags, scaling, one-hot encoding.
13. **Split during preprocessing:** cleaning rules are fixed and look at no outcome. Imputation, scaling and
    encoding are fitted on training rows only, inside a scikit-learn pipeline. The two newer
    models of notebook 12 do their own, also from training rows only.
14. **Modelling steps:** choice among five candidate feature groups, tuning, choice among three models,
    isotonic calibration. After the sealed test, two newer models were compared on the development folds only;
    that chose nothing.
15. **Split during modelling:** tuning uses earlier cutoffs inside each training period. The calibrator uses
    the last training cutoff only. Feature groups and the model were chosen on the development test folds, so
    development scores are slightly flattered. The sealed test was not used for any choice.
16. **Evaluation steps:** average precision, ROC AUC, Brier score, precision at k and top-decile lift for each
    fold, with company-level bootstrap intervals.
17. **Split during evaluation:** every prediction comes from a model whose training label windows closed on or
    before the test cutoff. The labels of the 2009 development fold overlap the sealed outcome window by 12
    months. This matters for choices, not for fitting, and is disclosed in the
    [evaluation plan](EVALUATION_PLAN.md).

## 4. Is the test set the right one?

18. **Is it representative?** Only in part. It holds every eligible company in the snapshot, but many records
    were added after the cutoff (34% at 2009, 14% at 2010). Scores are also reported for the companies that
    were already on file.
19. **How was it selected?** By date alone. The sealed cutoff is the last one whose 24-month window fits
    inside the data.
20. **Is training always earlier than testing?** Yes. A training cutoff is used only if its 24-month label
    window has closed by the test cutoff. Tests change every later event and check that no feature or
    training label moves.

## 5. Is every feature legitimate?

21. All but sector and country are computed from events dated before the cutoff.

| Feature | Why it would be available, and what could go wrong |
| --- | --- |
| Number of rounds, total raised, size of last round | Public once announced. Rounds typed in later carry their original date, which is optimistic |
| Months since first and last round, highest stage | As above |
| Share of rounds with no amount | Known at the time. Some amounts may have been filled in later |
| Number of investors; track record of the best-connected investor | Counted from earlier rounds and exits only. Unrecorded investors are missing, not zero |
| Company age | Founding date. Treated as missing when it is after the first round |
| Category, country | Read from the 2013 snapshot, because the history is not in the data. **This is the weakest one:** a blank is probably hindsight. Hiding blanks lowers development ROC AUC from 0.715 to 0.710 |

Not used by any honest model: `funding_total_usd`, `funding_rounds`, `milestones`, `relationships`, final
`status`, or anything else measured at the end of the data.
