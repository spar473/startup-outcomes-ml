# Datasets

Every file this study can read, where it came from and how to cite it. The tables are generated from
[`data_registry.yaml`](../data_registry.yaml) by `startup-outcomes registry`. Code loads data by
dataset id (`load_dataset("crunchbase2013")`) and refuses a file whose SHA-256 has changed.

*Match* says how a file was tied to its source: **confirmed** (the owner named the file or its folder
matches), **inferred** (the columns match) or **unknown**. No file is unknown. VCBench is not
present and would not be loaded: its terms have not been read.

<!-- registry:start -->

### `crunchbase2013`: Crunchbase 2013 Snapshot (multi-table)

- **Source:** https://www.kaggle.com/datasets/justinas/startup-investments, a copy of https://data.crunchbase.com/docs/2013-snapshot
- **Licence:** CC BY 4.0. *confirmed: read from the Kaggle page, and the owner named this copy (2026-12-23). Crunchbase's policy before 12 December 2013 was also CC-BY. The official snapshot page returned 404 that day.*
- **Used for:** Main dataset: every honest result, the decomposition and the sealed test.
- **Cite as:** Crunchbase 2013 Snapshot © 2013. https://data.crunchbase.com/docs/2013-snapshot
- **Registry fingerprint:** `e29f66a87702`

| File | Match | Rows | Columns | Encoding | Size (bytes) | SHA-256 (first 12) |
| --- | --- | ---: | ---: | --- | ---: | --- |
| acquisitions.csv | confirmed (file named by the owner; expected columns present) | 9,562 | 12 | utf-8 | 2,099,350 | `5a89ca0f7550` |
| degrees.csv | inferred (table name and columns match the 2013 dump) | 109,610 | 8 | utf-8 | 11,955,128 | `b9987b748ae2` |
| funding_rounds.csv | confirmed (file named by the owner; expected columns present) | 52,928 | 23 | utf-8 | 13,134,510 | `f622ea495d19` |
| funds.csv | inferred (table name and columns match the 2013 dump) | 1,564 | 11 | utf-8 | 356,805 | `8b53b74384f6` |
| investments.csv | confirmed (file named by the owner; expected columns present) | 80,902 | 6 | utf-8 | 5,374,133 | `332b4f678e1d` |
| ipos.csv | confirmed (file named by the owner; expected columns present) | 1,259 | 13 | utf-8 | 143,038 | `0e610556b450` |
| milestones.csv | inferred (table name and columns match the 2013 dump) | 39,456 | 9 | utf-8 | 9,776,144 | `9f1069648a84` |
| objects.csv | confirmed (file named by the owner; expected columns present) | 462,651 | 40 | utf-8 | 284,809,039 | `89d3d024f6b9` |
| offices.csv | inferred (table name and columns match the 2013 dump) | 112,718 | 15 | utf-8 | 11,228,820 | `fb88aa326a30` |
| people.csv | inferred (table name and columns match the 2013 dump) | 226,709 | 6 | utf-8 | 10,162,108 | `6d3cd6dffdce` |
| relationships.csv | inferred (table name and columns match the 2013 dump) | 402,878 | 11 | utf-8 | 41,305,358 | `96436a82e854` |

| File | Date column | First | Last | Valid | Missing | Before 1900 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| acquisitions.csv | acquired_at | 1966-03-24 | 2013-12-12 | 9,533 | 29 | 0 |
| degrees.csv | graduated_at | 1920-01-01 | 2015-01-01 | 58,054 | 51,556 | 0 |
| funding_rounds.csv | funded_at | 1960-01-01 | 2013-12-12 | 52,680 | 248 | 0 |
| funds.csv | funded_at | 1975-11-12 | 2014-01-01 | 1,449 | 115 | 0 |
| ipos.csv | public_at | 1969-06-09 | 2013-12-11 | 659 | 600 | 0 |
| milestones.csv | milestone_at | 1960-01-01 | 2014-12-31 | 39,456 | 0 | 0 |
| objects.csv | founded_at | 1901-01-01 | 2014-10-01 | 100,441 | 362,210 | 0 |
| objects.csv | closed_at | 1960-07-22 | 2014-12-31 | 2,809 | 459,842 | 0 |
| objects.csv | first_investment_at | 1974-01-01 | 2013-12-12 | 16,956 | 445,695 | 0 |
| objects.csv | last_investment_at | 1974-01-01 | 2013-12-12 | 16,956 | 445,695 | 0 |
| objects.csv | first_funding_at | 1960-01-01 | 2013-12-12 | 31,507 | 431,144 | 0 |
| objects.csv | last_funding_at | 1960-01-01 | 2013-12-12 | 31,507 | 431,144 | 0 |
| objects.csv | first_milestone_at | 1960-01-01 | 2014-12-31 | 100,358 | 362,293 | 0 |
| objects.csv | last_milestone_at | 1960-01-01 | 2014-12-31 | 100,358 | 362,293 | 0 |
| relationships.csv | start_at | 1960-01-01 | 2014-11-01 | 206,995 | 195,883 | 0 |
| relationships.csv | end_at | 1960-01-01 | 2014-12-31 | 101,046 | 301,832 | 0 |

### `ai_rounds_2021_2026`: AI Startup Funding Rounds 2021-2026 (sample)

- **Source:** Mendeley Data, DOI 10.17632/p53tv2j78f.1
- **Licence:** CC BY-NC 4.0. *confirmed: shipped README and Mendeley page agree (read 2026-12-23)*
- **Used for:** Stretch item only: a descriptive check of round gaps and stage mix.
- **Cite as:** Fliar BI (2026). AI Startup Funding Rounds 2021-2026, version 1. Mendeley Data. https://doi.org/10.17632/p53tv2j78f.1. CC BY-NC 4.0.
- **Registry fingerprint:** `02cfaf770304`

| File | Match | Rows | Columns | Encoding | Size (bytes) | SHA-256 (first 12) |
| --- | --- | ---: | ---: | --- | ---: | --- |
| AI Startup Funding Rounds 2021-2026/ai_startup_funding_sample.csv | confirmed (folder name matches) | 5,000 | 19 | utf-8 | 2,523,168 | `bdc07c3f1dfe` |
| AI Startup Funding Rounds 2021-2026/README.md | confirmed (folder name matches) | n/a | n/a | n/a | 56,111 | `241cb292199d` |
| AI Startup Funding Rounds 2021-2026/report.pdf | confirmed (folder name matches) | n/a | n/a | n/a | 1,024,057 | `1b205d418676` |

| File | Date column | First | Last | Valid | Missing | Before 1900 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| AI Startup Funding Rounds 2021-2026/ai_startup_funding_sample.csv | announced_date | 2021-01-03 | 2026-06-12 | 5,000 | 0 | 0 |

### `crunchbase_flat`: Startup Investments (Crunchbase), flat file

- **Source:** https://www.kaggle.com/datasets/arindam235/startup-investments-crunchbase (file name and size match; other copies exist)
- **Licence:** CC0: Public Domain, as the Kaggle page states. *unconfirmed: read from the Kaggle page on 2026-12-23, owner to confirm. The uploader may not hold the rights to Crunchbase data.*
- **Used for:** Secondary: an outside check on a different Crunchbase export. Never mixed with crunchbase2013.
- **Cite as:** Startup Investments (Crunchbase), investments_VC.csv, Kaggle. Data to Dec 2014.
- **Registry fingerprint:** `75746d027b4c`

| File | Match | Rows | Columns | Encoding | Size (bytes) | SHA-256 (first 12) |
| --- | --- | ---: | ---: | --- | ---: | --- |
| investments_VC.csv | confirmed (file named by the owner; expected columns present) | 54,294 | 39 | latin-1 | 12,534,978 | `4232d61be9e9` |

| File | Date column | First | Last | Valid | Missing | Before 1900 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| investments_VC.csv | founded_at | 1636-09-08 | 2014-12-13 | 38,554 | 15,740 | 68 |
| investments_VC.csv | first_funding_at | 0001-05-14 | 2014-12-31 | 49,438 | 4,856 | 10 |
| investments_VC.csv | last_funding_at | 0001-05-14 | 2015-01-01 | 49,438 | 4,856 | 6 |

### `success923`: Startup Success Prediction (923 companies)

- **Source:** https://www.kaggle.com/datasets/manishkc06/startup-success-prediction (the copy the owner named on 2026-12-23)
- **Licence:** CC0: Public Domain, as the Kaggle page states. *unconfirmed: the copy is confirmed, the licence is not. The uploader may not hold the rights to Crunchbase data.*
- **Used for:** Survivorship demonstration only.
- **Cite as:** Startup Success Prediction, Kaggle (manishkc06/startup-success-prediction).
- **Registry fingerprint:** `c3bb25e6a923`

| File | Match | Rows | Columns | Encoding | Size (bytes) | SHA-256 (first 12) |
| --- | --- | ---: | ---: | --- | ---: | --- |
| startup data.csv | confirmed (dataset named by the owner; expected columns present) | 923 | 49 | utf-8 | 210,063 | `48fb89d773ad` |

| File | Date column | First | Last | Valid | Missing | Before 1900 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| startup data.csv | founded_at | 1984-01-01 | 2013-04-16 | 923 | 0 | 0 |
| startup data.csv | closed_at | 2001-01-01 | 2013-10-30 | 335 | 588 | 0 |
| startup data.csv | first_funding_at | 2000-01-01 | 2013-11-20 | 923 | 0 | 0 |
| startup data.csv | last_funding_at | 2001-01-01 | 2013-11-20 | 923 | 0 | 0 |

<!-- registry:end -->

## Datasheet: `crunchbase2013`

The questions follow Gebru et al. (2021), "Datasheets for Datasets". Counts are in
[DATA_CARD.md](DATA_CARD.md).

- **Why was it made?** It is a snapshot of Crunchbase's public startup directory. Crunchbase's own
  description could not be read (the official page returned 404 on 2026-12-23). It is a directory
  export, not a sample designed for prediction studies.
- **What is a row?** `objects.csv` holds companies, people, products and investors. The event tables
  hold one row per funding round, investment, acquisition or IPO.
- **How was it collected?** Records carry a creation date, and the earliest is in May 2007. Every event
  dated before that was entered afterwards, so companies that lasted long enough to be noticed are
  probably over-represented. Who entered each record is not stated in the tables read here.
- **What is missing?** Undisclosed amounts (written as 0), many founding dates, most closures and
  about half of IPO dates. Coverage is heavily US.
- **What was cleaned here?** Zero amounts are read as missing. Exact duplicate rounds are counted
  once. Undated events and rounds of companies absent from `objects.csv` are dropped.
- **Personal data?** `people.csv`, `degrees.csv` and `relationships.csv` name real people. This study
  opens them only to count rows and columns for the registry, and never commits rows from any table.
- **What should it not be used for?** Scoring a live company, any statement about New Zealand
  ventures, or judging a named person.
- **Maintenance?** None. It is a fixed snapshot that ends on 12 December 2013.
