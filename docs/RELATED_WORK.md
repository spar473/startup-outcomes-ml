# Related work

What this project takes from each source. Titles, authors and years were checked on 2026-12-23 against
the page named in the last column. Nothing here claims more than was read: where only an abstract or a
record was open, it says so.

| Source | What this project takes from it | Checked against |
| --- | --- | --- |
| Kaufman, Rosset, Perlich and Stitelman (2012). "Leakage in data mining: Formulation, detection, and avoidance." *ACM Transactions on Knowledge Discovery from Data* 6(4). | The rule behind `view_before`: a feature is allowed only if it was observable before the prediction is made. | Crossref record (paper not read in full) |
| Kapoor and Narayanan (2023). "Leakage and the reproducibility crisis in machine-learning-based science." *Patterns* 4(9), 100804. | The eight leakage types used below, and the [model info sheet](MODEL_INFO_SHEET.md). | Crossref record; the 2022 preprint, arXiv 2207.07048 |
| Żbikowski and Antosiuk (2021). "A machine learning, bias-free approach for predicting business success using Crunchbase data." *Information Processing & Management* 58(4), 102555. | The closest earlier study: keep out features that carry look-ahead bias. This project adds a measured size for that bias. | Crossref record (abstract seen second-hand only) |
| Potanin, Chertok, Zorin and Shtabtsovsky (2023). "Startup success prediction and VC portfolio simulation using CrunchBase data." arXiv 2309.15552. | Testing by moving forward through time. Their portfolio simulation is not copied: this study makes no investment claim. | arXiv abstract, which describes a backtest and does not use the words "walk-forward" |
| Jafari, Mobini Dehkordi, Chitsaz and Yaghoobzadeh (2025). "Deconstructing the Crystal Ball: From Ad-Hoc Prediction to Principled Startup Evaluation with the SAISE Framework." arXiv 2508.05491. A review of 57 studies. | The gaps it names: no shared definition of success, loose validation, and little attention to ethics and explanation. The label, splits and [model card](MODEL_CARD.md) are written with these in mind. | arXiv abstract |
| Chen et al. (2025). "VCBench: Benchmarking LLMs in Venture Capital." arXiv 2509.14448. | Reading precision against a realistic base rate (1.9%). Its benchmark data is not used: the terms were not read. | arXiv abstract and paper |
| Mitchell et al. (2019). "Model Cards for Model Reporting." *FAT\* '19*. | The structure of [MODEL_CARD.md](MODEL_CARD.md). | arXiv record 1810.03993 |
| Gebru et al. (2021). "Datasheets for Datasets." *Communications of the ACM* 64(12), 86–92. | The datasheet part of [DATASETS.md](DATASETS.md). | Crossref record |
| Qu, Holzmüller, Varoquaux and Le Morvan (2026). "TabICLv2: A better, faster, scalable, and open tabular foundation model." *ICML 2026*, PMLR 306. | One of the two newer models of notebook 12. It is pretrained on synthetic tables only, so it cannot recall real companies. The paper leaves distribution shift to future work. | PMLR page; parts of arXiv 2602.11139 |
| Prokhorenkova, Gusev, Vorobev, Dorogush and Gulin (2017). "CatBoost: unbiased boosting with categorical features." arXiv 1706.09516. | The other newer comparison in notebook 12: boosting that handles categories itself. | arXiv abstract |

## The eight leakage types, and where this study meets them

The types are from Kapoor and Narayanan. The naive replication commits L2 and L3.1 on purpose, and random
rows over several years add L3.2.

| Type | In the naive recipe | In the honest pipeline |
| --- | --- | --- |
| L1.1 No separate test set | No | Test cutoffs are separate, and the last one is sealed |
| L1.2 Preprocessing on train and test together | No | Imputation, scaling and encoding are fitted inside the training pipeline |
| L1.3 Feature selection on train and test | No | Features were chosen on the development folds, so those scores are slightly flattered. The sealed test is the check |
| L1.4 Duplicates | No | Exact duplicate rounds are merged; one row per company and cutoff |
| L2 Features that are not legitimate | **Yes:** totals and counts from December 2013 | Only events dated before the cutoff. Sector and country are read as of 2013, and a blank there is probably hindsight |
| L3.1 Temporal leakage | **Yes:** a random split ignores time | Training label windows close on or before the test cutoff |
| L3.2 Train and test not independent | When rows from several years are split at random | The same company can appear in earlier training years, as it would in real use. Notebook 3 measures the effect: about zero |
| L3.3 Test set not from the population of interest | **Yes** in the 923-company file | Only partly solved: many records were added to Crunchbase after the cutoff. Notebook 6 re-scores the ones that already existed |

## One result that does not carry over

In a reproduction of civil-war prediction papers, Kapoor and Narayanan found that complex models stopped
beating logistic regression once leakage was removed. This study saw the same on its development years, 2007 to
2009, but not on the sealed year 2010, where gradient boosting was better. Training size is one possible reason
([notebook 11](../notebooks/11_questions_after_the_test.ipynb)).
