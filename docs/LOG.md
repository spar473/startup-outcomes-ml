# Work log

Times are local (from the machine clock). Honest and naive numbers are always kept apart.

## 2026-12-23

### 04:13 start; 1. Dataset registry
- **Datasets:** all four present (`crunchbase2013`, `crunchbase_flat`, `success923`,
  `ai_rounds_2021_2026`). No unknown files, no VCBench.
- **Changed:** `registry.py`, `data_registry.yaml`, `docs/DATASETS.md`, hash-checked
  `load_dataset(id)`, tests on synthetic files. `startup-data/` is git-ignored.
- **Sealed test:** written into the evaluation plan and enforced in `cli.run` before any model was
  fitted to real data. The last event is 2013-12-12, so the sealed cutoff is 2010-12-31.
- **Loader fixes from a first data profile:** zero amounts read as missing, exact duplicate rounds
  counted once, rounds of companies missing from `objects.csv` dropped.
- **Not verified:** which Kaggle copies were downloaded.

### 2. Data card and notebook 01
- **Datasets:** `crunchbase2013`, `crunchbase_flat`.
- **Key finding:** 87% of the population at the 2007 cutoff was added to Crunchbase after that date
  (66% at 2008, 34% at 2009, 14% at 2010). A backfill check was pre-registered in the evaluation plan
  before any model was fitted.
- **Changed:** `audit.py`, `bootstrap.py` (company-level intervals, checked against scikit-learn),
  `viz.py`, `figures.py`, `provenance.py`, `notebooks/01`, `docs/DATA_CARD.md`.

### 3. First development run, then two independent attacks on it
- **Dataset:** `crunchbase2013`. **Command:** `startup-outcomes run crunchbase2013 outputs/cb2013`.
- **Data auditor:** 5 wording or count errors in the data card (fixed) and 12 missed traps, of which
  four changed the code and the rest are disclosed or became sensitivity checks.
- **Leakage red team:** 6 attacks got through, 2 were blocked. All six are fixed and stay as tests in
  `tests/test_redteam_leaks.py`. The worst: `--horizon 12` would have scored the sealed year. No real
  run ever used it.
- **Honest development scores after the fixes** (mean of test cutoffs 2007 to 2009, base rate 0.340):
  logistic AP 0.537, ROC AUC 0.707; boosting AP 0.517, ROC AUC 0.693. Before the fixes: 0.537 and
  0.522. Intervals follow in item 6.
- **Naive replication** (not a result): ROC AUC 0.807. The README's "often above 0.9" is not what this
  replication gives.

### 4, 5 and 10. Naive replication, leakage decomposition, survivorship demo
- **Datasets:** `crunchbase2013`; `success923` for the survivorship demo only. **Commit run:** 9c3cf3b.
  **Notebooks:** 02 and 03, also `startup-outcomes decompose crunchbase2013`.
- **Naive (leaky, not a result):** ROC AUC 0.807 (0.789 to 0.822) against everyone, 0.816 (0.790 to
  0.841) against closed companies only.
- **Decomposition, ROC AUC:** 0.807 naive; 0.794 same leaks on the study rows; 0.757 features as of the
  cutoff; 0.765 24-month label; 0.750 no shared companies; 0.693 (0.683 to 0.701) walk-forward.
  37% (32% to 41%) of the naive skill above chance is gone.
- **Control:** training on other companies from any year, but with as few rows as walk-forward, gives
  0.733. So of the last drop (0.057), about 0.018 is less data and 0.040 is time.
- **Survivorship:** precision 79% on `success923`, 14% on all other funded companies.
- **README claim dropped:** no source was found for "public notebooks often report ROC AUC above 0.9".

### Review of items 1 to 5 and 10 (independent reviewer, read at 790fe48)
- **Verdicts:** registry PASS WITH NOTES; data card and notebook 01 FAIL; loader and first run FAIL;
  naive replication PASS WITH NOTES; decomposition FAIL; survivorship PASS WITH NOTES.
- **The main objection was right:** the decomposition used boosting only, and the size of the leak depends
  on the learner. It now runs for boosting and logistic regression, with the same settings in every bar.
- **Also fixed:** stale population counts in the card, the claim that the decomposition design was
  pre-registered (the history cannot show it), missing results page, stale README and DATA.md, intervals
  missing from tables, what the intervals do not cover, the overlap between the 2009 labels and the sealed
  window (now disclosed in the plan), wording of the survivorship demo.

### 05:02 A mistake of my own, found on reading the new table
- A new control suggested that walk-forward scores owed 0.11 to 0.13 ROC AUC to companies seen in earlier
  years. That was an artefact: it dropped the test year's companies from training, which left only
  companies that had already exited or closed. With company folds instead, the gain is 0.002 (-0.001 to
  0.006) for boosting and 0.001 (-0.000 to 0.003) for logistic regression. The wrong number was committed
  for one commit (5a97152, `docs/RESULTS.md`) and never pushed on its own.

### 4 and 5 again. Naive replication and decomposition, both learners
- **Dataset:** `crunchbase2013`. **Commit run:** 5a97152. **Notebooks:** 02 and 03.
- **Leaky to honest, ROC AUC:** boosting 0.806 (0.799 to 0.814) to 0.693 (0.683 to 0.701); logistic 0.749
  (0.740 to 0.758) to 0.707 (0.698 to 0.716). The leaky test ranks boosting first; the honest one ranks
  logistic regression first.
- On the same rows, boosting loses 35% (31% to 38%) of its skill above chance. Logistic regression gains.

### 6, 7, 8 and 9. Ladder, calibration, error analysis, features (development folds only)
- **Dataset:** `crunchbase2013`. **Commit run:** 5a97152. **Notebooks:** 04, 05, 06.
- **Features:** the investor track record is kept: +0.013 average precision (0.008 to 0.018) for logistic,
  +0.016 (0.010 to 0.022) for boosting. Region clears zero for boosting only, by 0.0001, and is left out.
  Round velocity, grouped market and first round do not clear the noise.
- **Ladder, mean average precision:** logistic 0.552 (0.538 to 0.568), boosting 0.542 (0.527 to 0.557),
  hazard 0.553 (0.539 to 0.569), base rate 0.340. Boosting minus logistic is -0.011 (-0.019 to -0.002);
  hazard minus logistic +0.001 (-0.002 to 0.004). By the plan's rule the model is logistic regression.
- **Calibration:** too optimistic every year. In 2009: predicted 40%, calibrated 36%, observed 33%.
- **Records on file at the cutoff:** ROC AUC 0.688 against 0.715 for everyone, a gap of -0.027 (-0.043 to
  -0.012). Companies added later had *fewer* events (29% against 43%), the opposite of the expectation.

### 12. Base rates
- **Dataset:** `crunchbase2013`. **Commit run:** 5a97152. **Notebook:** 08. **Command:**
  `startup-outcomes base-rates crunchbase2013`; the CSV is not committed.
- A new round within 24 months: angel or seed 22%, Series A 33%, Series B 35%, Series C or later 34%.

### 05:30 Second independent review (read at 07fe3f6)
- **Verdicts:** data card and notebook 01 PASS WITH NOTES; loader and first run PASS WITH NOTES;
  decomposition FAIL; ladder, calibration, error analysis, candidate features and base rates PASS WITH
  NOTES; sealed-test readiness FAIL. The reviewer rebuilt the main numbers with their own code and they
  matched.
- **Correction to the entry above:** "the honest one ranks logistic regression first" says too much. By
  year, only 2007 favours logistic regression on both metrics; in 2009 boosting is slightly ahead on ROC
  AUC. The finding is that boosting's lead goes away, not that the order reverses. Titles, notebooks and
  the plan now say so, with the differences by year.
- **Sealed run:** it now saves its predictions first, refuses an unclean or unknown commit, cannot be
  repeated silently after a crash, and keeps the first result if a bug fix ever forces a re-run. The figure
  title is built from the sealed scores, whichever way they go.
- **Disclosed and measured:** part of the investor history was typed in after the cutoff; a blank sector or
  country is probably hindsight. Both are now checks in notebook 6.
- **Also fixed:** the calibration title gave one cause where there are two; base rates are per company-year;
  the README was still stale although an earlier entry said it was fixed.

### 05:46 Item 11. Sealed test, scored once
- **Dataset:** `crunchbase2013`. **Commit run:** 11345ee. **Notebook:** 07. The whole path was rehearsed on
  the 2009 development fold first and gave the published 2009 numbers.
- 13,039 companies at risk on 31 December 2010, 4,276 with an event (33%).
- ***The* model (logistic regression):** average precision 0.584 (0.567 to 0.599), ROC AUC 0.741 (0.732 to
  0.749), Brier score 0.185, top-decile lift 2.18. Better than development (0.552 and 0.715).
- **Gradient boosting:** average precision 0.606, ROC AUC 0.762 (0.753 to 0.770). Minus logistic: +0.022
  (0.014 to 0.031) and +0.022 (0.017 to 0.026).
- **The two conditions fixed in advance:**
  - *Above 0.78?* No. *The* model scores 0.741 and the two default models 0.752 and 0.734.
  - *Boosting clearly above logistic?* **Yes. The model choice made on the development years did not hold.**
    The rule picked the simpler model, and on the sealed year the other one was better.
- **What this does to the story:** the leaky 0.806 becomes 0.752 for the same default boosting, not 0.693 as in
  development. So the size of the leak depends on the year. The claim "boosting loses its lead" holds for
  2007 to 2009 only and is dropped from the headline.
- **Not re-run, not tuned.** The predictions stay outside the repository; their SHA-256 is in the result.

### 05:56 Outside checks, result page, cards (items 10, 13 and the stretch list)
- **Second export** (`crunchbase_flat`, notebook 09, commit 955e2ca), run after the sealed test: honest ROC AUC
  0.617 (0.608 to 0.627) for "raises again within 24 months of the first round", with the rows the file
  cannot settle left out; 0.544 if they count as no and 0.666 if they count as yes. The leaky recipe on the
  same file gives 0.762. One leaky column, the round types seen by 2014, lifts the honest score to 0.784.
- **Then and now** (`crunchbase2013`, `ai_rounds_2021_2026`, notebook 10, commit 955e2ca): the stage mix is
  close; follow-on rounds within 24 months are rarer in the recent AI sample at every stage. The sources
  differ too much to say why. Descriptive only.
- **Written:** `RESULT.md`, `MODEL_CARD.md`, `MODEL_INFO_SHEET.md`, `RELATED_WORK.md`, a new `README.md`, and a
  self-contained `report.html`. A test checks that every three-decimal score quoted by hand is in the
  generated tables, and another that links between pages work.
- **Slip:** commit 53ac02d was pushed although ruff had failed on one over-long line, and before the full test
  run. The next commit fixes the line, after ruff and the full suite passed.

### 06:26 Third independent review (read at 39e98c1), and the fixes
- **Verdicts:** sealed test PASS (the reviewer recomputed it from the saved predictions and got the same
  numbers); then-and-now PASS; second-review fixes, figures, HTML report and tests PASS WITH NOTES;
  **result page and README FAIL; cards and related work FAIL; second-export check FAIL.**
- **Size of the leak.** The headline "a fifth to a third was leakage" compared different questions, companies
  and years. New: the same 24-month question on the same rows from the first bar on (notebook 03). Leaks were
  49% (46% to 51%) of boosting's skill above chance and 42% (40% to 44%) of logistic regression's.
- **"Only what was known at the time" was wrong.** Sector and country come from the 2013 snapshot. All pages now
  say so and give the sealed score without companies where one is blank: 0.725 logistic, 0.748 boosting.
- **Second export.** Its 0.617 is mostly hindsight carried by blank fields: the blanks alone give 0.611, and
  with blanks filled in the score is 0.565. Notebook 09, figure and pages now show this.
- **Dropped claim still in three places** (boosting loses its lead): removed from notebook 03, its figure and
  the related-work page.
- **Wrong statement removed:** "no data about people is read". Investors who are people are counted by id.
- **New questions answered** (notebook 11, added after the sealed test and declared in the plan first): the
  model beats every one-column rule, it predicts funding and not exits, and boosting needs more rows.
- **Slip while fixing:** the first version of the new path in commit 6681b5b carried a wrong step name
  ("+ 24-month outcome label" for the step that changes the features). The numbers were right. Caught by looking
  at the figure, fixed in the next commit.

### 07:10 Fourth independent review (read at a6ea56a), and the fixes
- **Verdicts:** result page and README **FAIL** (wording); cards and related work, code, notebooks and figures,
  tests PASS WITH NOTES. The reviewer rebuilt the fixed-question path, all five rules, the exit scores and the
  sealed descriptions with their own feature and label code, and they match.
- **"Half was leakage" needed its caveat.** It is the worst case: the leaky features already include the rounds
  being predicted. The pages now show three shares side by side. On the recipe's own label boosting loses 35%
  (31% to 38%) and logistic regression nothing; on the 24-month label 49% and 42%; without what fewer training
  rows explain, 44% (41% to 46%) and 40% (38% to 43%).
- **Exits.** "Sorting by total raised does as well" was too kind. A paired difference is new: on exits the model
  trails that sort by 0.026 ROC AUC (0.003 to 0.045). A model trained on exits scores 0.668.
- **Blank fields in the second export.** A blank state mostly means "not in the United States", so it no longer
  counts as a blank. Blanks alone now give 0.594, not 0.611.
- **Mid-year check** (declared first, `crunchbase2013`, notebook 11): asked on 30 June instead of 31 December,
  the shares are 51% (48% to 53%) and 43% (41% to 45%). Year ends are not the reason.
- **Tests.** The reviewer planted six bugs that the tests missed. All six are caught now.
- **Also fixed:** three committed pages showed a local folder path; a test now forbids that. `constraints.txt`
  records the exact versions. All notebooks were run again on one commit, 9aaeb65; the sealed result was only
  read and its file did not change.

### 07:22 Two weak points a sceptical reader would raise (declared in the plan first)
- **Dataset:** `crunchbase2013`, notebook 11, commit in the result file. Nothing about the model changed.
- **"Maybe it only knows that Series B companies raise more than seed companies."** No. Inside one stage the
  chosen model scores ROC AUC 0.670 to 0.713 on 2007 to 2009 and 0.685 to 0.751 on the saved sealed
  predictions. Inside groups with an equally old last round: 0.691 to 0.708 and 0.689 to 0.729.
- **"The intervals ignore the training sample."** True, so the fixed-question comparison was fitted 30 times
  again. The middle 95% of the honest scores is 0.013 to 0.014 wide, that of the leaky ones 0.001, and the share of
  skill lost stays between 49% and 53% (boosting) and between 42% and 46% (logistic regression).

### 07:50 Fifth independent review (read at 8bda58e), and the fixes
- **Verdicts:** result page and README **FAIL**; cards, new code, figures PASS WITH NOTES; project rules PASS (no
  rows, names, addresses or local paths in any commit). The reviewer recomputed the within-stage scores, the
  June comparison and the shares without the row effect with their own code.
- **The failure was a flattering comparison.** The new within-stage claim set the model against sorting by money
  raised, a weak rule. Against the date of the last round, the strongest rule on 2010, the model leads clearly at
  every stage but one: among angel and seed companies it scores 0.729 against 0.710, which is not clear of
  noise. Figure, tables and pages now show both rules and the paired lead.
- **A bug in the weak rule too:** inside a stage, a missing amount took the median of the whole year, which ranked
  such companies too high. It now takes the median of its own group (0.588 instead of 0.526 for angel and seed
  companies on 2010). A test covers it.
- **Also corrected:** "no test shows boosting pulling ahead" was wrong (tuned, it led on 2009 ROC AUC by 0.006);
  "worst case" (the June figure is higher, 51%); the investor history without late records does not "help less",
  it does not help; the June 2009 label window overlaps the sealed one, now stated in the code.

### 08:15 Two controls on the real data, and a reproduction check
- **Rewind** (`crunchbase2013`, notebook 11): every event dated on or after each development cutoff deleted, final
  status and snapshot totals wiped, 20 features rebuilt for 29,415 company rows. Values changed: 0. Read at the
  end of the data, the same features change for 33% to 54% of companies.
- **Shuffled labels:** 20 shuffles per learner. ROC AUC 0.496 (0.481 to 0.507) for boosting and 0.489 (0.463 to
  0.511) for logistic regression.
- **Reproduction:** `startup-outcomes decompose` gives the committed file digit for digit, and `registry` rebuilds
  the committed registry unchanged. A fresh clone with `constraints.txt` installs and passes all 200 tests of
  commit 3e63bb6 on Windows.

### 08:25 Result page cut to one page
- It had grown with every review to about 1,400 words. It now has one figure, two tables and short lists; what was
  cut is still in the notebooks and in `RESULTS.md`. The development and sealed scores share one table.

### 08:40 Sixth review, read at 82ea099, and its fixes
- **Verdicts:** RESULT FAIL, README FAIL, MODEL_INFO_SHEET FAIL (one shared error); MODEL_CARD PASS; controls PASS
  WITH NOTES; within-stage comparison and its figure PASS.
- **The error:** the share lost "on the recipe's own label" compared the final-status label with the 24-month
  label, so the question was not held fixed. This corrects the fourth-review entry above too. With the final-status
  label at both ends (`crunchbase2013`, notebook 03, commit 3c4e2fa): boosting 35% (31% to 39%), before 35% (31% to
  38%); logistic regression -19% (-30% to -8%), before -24%. No conclusion changes. The old rows stay in
  `RESULTS.md` under their own name. A new test holds the label at both ends.
- **Controls, said too strongly:** the reviewer planted four leaks. Rewind caught one. It missed a record-creation
  date, a leak made while loading the files, and a column added after the features are built. Shuffled labels show
  only that the scoring gives nothing away; they cannot find a leaky feature. The pages now say what they cover.
- **Not done:** blanking the record-creation date in the rewind, comparing against the rows the models use, and the
  2010 date in the notebook (the reviewer ran it: 0 changes).
- **Slip:** commit 3c4e2fa was made with one over-long line that ruff rejects. The next commit fixes it; the two
  were pushed together.
- **Stopped early:** the usage limit was reached, so the six hours were not completed.

### 23 December, later: the owner's answers
- Copies of `crunchbase2013`, `success923` and `ai_rounds_2021_2026` confirmed; the "post-IPO" population rule
  approved; the ignored data folder stays. Still open: the source page of `crunchbase_flat`.
- Read about.crunchbase.com's licensing policy from before 12 December 2013 (CC-BY) and the Creative Commons post
  of 13 December 2013. The official snapshot page still returns 404. No result changes.
- The branch `overnight/2026-12-23` is now `feature/leakage-aware-study`.

### 23 December, 13:30: two newer models, at the owner's request
- **Dataset:** `crunchbase2013`, notebook 12, development cutoffs 2007 to 2009. The rules were committed (08fdc11)
  before either model ran on real data. The sealed year was not used.
- **Average precision:** CatBoost 0.544 (0.530 to 0.560), TabICLv2 0.559 (0.544 to 0.575), logistic regression 0.552
  (0.538 to 0.568), gradient boosting 0.542 (0.527 to 0.557). Lead over logistic regression: CatBoost -0.008 (-0.017
  to 0.001), TabICLv2 +0.007 (-0.003 to 0.016). Neither is clear, so by the rule neither is better.
- **TabICLv2 against gradient boosting:** clearly ahead on average, +0.017 (0.011 to 0.025), from 2007 and 2008. In
  2009 it is not. Its first seed, fixed in advance, was the best of five: they run from 0.551 to 0.559.
- **Second run:** the notebook was run twice. The second run only changed the figure, the seed table and library
  warnings that showed local paths.
- **Not verified:** other encodings of sector and country for TabICLv2 (it gets plain numbers), a CPU run, and
  whether either model would have done better in 2010.

### 23 December, 13:45: seventh review, of notebook 12, read at 8b5a60d
- **Verdict:** plan and numbers PASS; code, wording and tests PASS WITH NOTES. The reviewer refitted both models and
  got the same scores and intervals. Corrupting all other test rows did not change a TabICLv2 prediction.
- **Fixed:** the rule check answered "better" for a misspelled model name, though no result used one. Tests now fail
  if the label reaches a new model, if the search space changes or if another seed is reported. The pages now say that
  TabICLv2's lead averages 0.003 over five seeds with one seed behind, and that CatBoost was behind.
- **Fair to the new models?** The features were chosen on these years with logistic regression and boosting. TabICLv2
  gets missing numbers as the mean, without a flag; the reviewer tried flags with three seeds and they did not help.
- **CI** installs CatBoost but not TabICLv2, so the row-independence test runs only where the weights are on disk.

### 23 December, later: last open question answered
- The owner confirmed the source page of `crunchbase_flat` (Kaggle, arindam235/startup-investments-crunchbase). Its CC0
  label stays "unconfirmed". No result changes.

### 23 December, evening: fixes after a further review
- **Branch** `fix/review-2026-12-23`, code commit 7722b5e. **Dataset:** `crunchbase2013`. Target, horizon, population,
  splits, headline metric, model, tests, seeds and the sealed result are unchanged.
- **Headline.** README and result page now lead with the same-question loss (boosting 49%, 46% to 51%; logistic regression
  42%, 40% to 44%). "0.806 against 0.693 and 0.752" comes second, marked as different questions, and the figure's title
  claims no leak size.
- **One point of the review did not hold, and is not on the pages.** It read 0.744 (last leaky step) against 0.734
  (sealed) as a sign that simple models barely use the leaked columns. At that step the features are already as of the
  cutoff, so it says nothing about those columns. Reading the same features at the end of the data lifts logistic regression
  from 0.747 to 0.867 on the 24-month label. Only on the recipe's own label is the leak a boosting story (0.757 to 0.832,
  against 0.704 to 0.709). The page says so.
- **Records on file, both models** (notebook 13, new). The tuned development predictions had never been saved, so the
  ladder's models were fitted again on the development folds and gave the scores in `ladder.json`. The 2010 groups are a
  **re-slice of the sealed run, no refit**. With the company and all its rounds on file, ROC AUC against everyone is
  -0.016 (-0.035 to 0.002) for logistic regression and -0.008 (-0.028 to 0.011) for boosting on 2007 to 2009, and +0.026
  and +0.022 on 2010. So the earlier headline is flattered, not clearly, and the sealed one is not.
- **0.784.** Tuned boosting on the 2010 companies with all rounds on file scores above the plan's 0.78. The line was set
  for three scores on all companies, so it was not crossed; the page and the plan say this openly.
- **Years.** Tuned models by test year are on the page, with a figure. The review compared an untuned boosting score with a
  tuned logistic one; the page compares tuned with tuned.
- **scikit-learn 1.10** renames `C` to `alpha` = 1/C. One helper in `models.py` handles both; `ladder.py` already goes
  through it, so it needed no change. On 1.9.0 the ladder gives `ladder.json` exactly, and `decompose` gives every number
  of `decomposition.json` exactly. On 1.10.0 logistic regression and the hazard model score the same to six decimals;
  boosting moves by up to 0.0007 average precision, which is not caused by the helper. Committed numbers stay on 1.9.0.
- **Notebooks run again:** 03 and 13 in full; 07 only showed the recorded result (`sealed_test.json` is byte for byte the
  same). 04 was not touched.

### 23 December, evening: eighth review, of these fixes, read at 0cf51ce
- **Verdict:** PASS WITH NOTES. The reviewer recomputed the 2010 record groups from the saved predictions with their own
  code, matched the file to its hash, and found no wrong figure, no refit on the sealed year and no weakened test.
- **A mistake of mine, fixed.** Commit 0cf51ce said that reading the features late *lowers* logistic regression from 0.704
  to 0.667 on the recipe's label. Those two scores also use different columns. With the same columns it goes from 0.704 to
  0.709 (+0.005, -0.000 to 0.010). `RESULTS.md` now shows the whole random-split grid.
- **Also fixed:** "flattered" now says probably; the base rates of the survivorship example are back; the year bullet names
  training size; "records were complete" became "funding rounds were already on file". New tests reach the `alpha` branch on
  any version and tie boosting to the earlier results.
- **Left as is:** the page is longer than before (the new table and the plain summary).

### 24 December: licence, and wording about reviews
- **MIT licence** for the code and documentation, chosen by the owner's request after looking at similar projects: folktables,
  tableshift, fairlearn and lifelines use MIT; scikit-learn and pandas use BSD-3-Clause. The data keeps its own terms, and
  the README says so. The build now needs setuptools 77 or later, the first version that reads this licence field.
- **Wording.** The review of 23 December is now called a "further review" on every page. The README still says that the
  checking was done by AI agents. No number changes.
