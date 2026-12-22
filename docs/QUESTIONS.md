# Questions for Kevin

## Open

1. **Which page did `investments_VC.csv` (`crunchbase_flat`) come from?** The name and size match
   kaggle.com/datasets/arindam235/startup-investments-crunchbase, "CC0: Public Domain", but other copies exist.
   *Meanwhile:* the licence stays "unconfirmed", the file is only a second check, and only aggregates are published.

## Answered on 2026-12-23

2. **Copies of the other datasets.** Kevin confirmed `crunchbase2013` (Kaggle, justinas/startup-investments),
   `success923` (Kaggle, manishkc06/startup-success-prediction) and `ai_rounds_2021_2026` (Mendeley Data, DOI
   10.17632/p53tv2j78f.1, CC BY-NC 4.0). The CC0 label of `success923` stays "unconfirmed": the uploader may not hold
   the rights to Crunchbase data.
3. **The data folder inside the clone** (`startup-data/`) stays where it is. Git ignores it, so no data file is in
   the repository. [DATA.md](DATA.md) says why the files are not published.
4. **The population rule is approved.** A company with a round of type "post-IPO" before the cutoff counts as
   already public and leaves the population (2 to 5 companies per cutoff out of 2,000 to 13,000).
