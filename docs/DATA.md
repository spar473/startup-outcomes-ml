# Data

Raw data never enters this repository. Keep it in a folder outside the clone and point
`STARTUP_DATA` (or the `run` command's first argument) at it.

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

These names follow the 2013 MySQL dump. They have not yet been checked against a real download;
if a download differs, the schema check fails with the list, and the loader gets a column map.

## Known limits of this source

- US-heavy; New Zealand is almost absent.
- Closures are recorded late or never, so "silence" and "failure" are hard to tell apart.
- Snapshot aggregates on `objects.csv` are measured at the end of the data and leak the future;
  only the naive replication reads them.

## Synthetic data

`startup-outcomes synth OUT` writes a small dataset in the same layout, used by the tests. It is
generated from a made-up model and says nothing about real companies.
