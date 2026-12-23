# Data

Raw data never enters this repository's history. Keep it in a folder outside the clone and point
`STARTUP_DATA` at it. If that is not set, the loader looks for `startup-data/` in the clone (ignored by
git), then `/startup-data`.

Real data is loaded by its dataset id only, for example `startup-outcomes run crunchbase2013 OUT`. The
file hashes are checked against [`data_registry.yaml`](../data_registry.yaml) first.
[DATASETS.md](DATASETS.md) lists every file, its source and its licence, and
[DATA_CARD.md](DATA_CARD.md) says what is wrong with the data.

## Main source: Crunchbase 2013 Snapshot

- Content: companies, funding rounds, investments, acquisitions and IPOs up to December 2013,
  as a set of CSV tables (`objects.csv`, `funding_rounds.csv`, `investments.csv`,
  `acquisitions.csv`, `ipos.csv`, plus others this study does not read yet).
- Where: the official snapshot is at https://data.crunchbase.com/docs/2013-snapshot (free
  registration). Kaggle hosts re-uploads of the same tables under the name "Startup Investments".
- Licence: CC-BY. Credit it as "Crunchbase 2013 Snapshot © 2013". Check the licence field on any
  Kaggle re-upload before use, since a re-upload may state its own terms.

## Expected layout

`startup-outcomes run` checks for these columns and names any that are missing:

| File | Columns read |
| --- | --- |
| objects.csv | id, entity_type, name, category_code, status, founded_at, closed_at, country_code, funding_rounds, funding_total_usd, milestones, relationships |
| funding_rounds.csv | funding_round_id, object_id, funded_at, funding_round_type, raised_amount_usd |
| investments.csv | funding_round_id, funded_object_id, investor_object_id |
| acquisitions.csv | acquisition_id, acquired_object_id, acquired_at, price_amount |
| ipos.csv | ipo_id, object_id, public_at |

These names were checked against the real download on 2026-12-23. If another copy differs, the schema
check fails and lists the missing columns.

## Known limits of this source

- US-heavy; New Zealand is almost absent.
- Closures are recorded late or never, so "silence" and "failure" are hard to tell apart.
- Snapshot aggregates on `objects.csv` are measured at the end of the data and leak the future;
  only the naive replication reads them.

## Synthetic data

`startup-outcomes synth OUT` writes a small dataset in the same layout, used by the tests. It is
generated from a made-up model and says nothing about real companies.

## Why the data is not in the repository

The repository gives references, hashes and aggregates, never the files. This is a cautious reading of public
pages, not legal advice.

- `crunchbase2013`: CC-BY allows sharing with credit. But the files name real people, some media are not CC-BY, the
  official snapshot page is gone, and `objects.csv` (285 MB) is above GitHub's 100 MB limit for one file.
- `crunchbase_flat` and `success923`: Kaggle says CC0, but an uploader cannot give away rights they do not hold. The
  flat file also runs to December 2014, after Crunchbase changed its terms.
- `ai_rounds_2021_2026`: CC BY-NC 4.0 allows non-commercial sharing with credit.
