# Data card

What the audit found and what was done about it. Main dataset: `crunchbase2013` (registry
`e29f66a87702`), read on 23 December 2026. Every count comes from `src/startup_outcomes/audit.py`, run in
[`notebooks/01_dataset_registry_and_audit.ipynb`](../notebooks/01_dataset_registry_and_audit.ipynb).
No outcome rates were computed during the audit. A separate read-only audit, using its own code,
re-derived the counts; its corrections are included.

## In short

- The snapshot ends on **12 December 2013**, so 31 December 2010 is the last cutoff with a full
  24-month outcome window.
- **196,553** companies, of which **31,507** (16%) have a dated funding round. Only these can enter the
  study.
- **Many records were entered late.** Of the companies at risk at the 2007 cutoff, 87% were not yet in
  Crunchbase on that date. At 2009 it was 34%.
- **62%** of funded companies are in the United States. **34** are in New Zealand (0.1%).

![Share of the population added after each cutoff](figures/01_late_records.png)

## Study population

| Cutoff (31 December) | Companies at risk | Added to Crunchbase later |
| --- | ---: | ---: |
| 2005 | 2,028 | 100% |
| 2006 | 3,815 | 100% |
| 2007 | 5,817 | 87% |
| 2008 | 7,873 | 66% |
| 2009 | 9,882 | 34% |
| 2010 (sealed test) | 13,039 | 14% |

## Final status of funded companies

| Status | Companies | Share | With an exit date |
| --- | ---: | ---: | ---: |
| operating | 26,408 | 83.8% | n/a |
| acquired | 2,583 | 8.2% | 2,578 |
| closed | 2,027 | 6.4% | 2,027 |
| ipo | 489 | 1.6% | 301 |

"Operating" also covers companies that went quiet and were never marked closed.

## Problems found and what was done

| Problem | Size | Handling |
| --- | --- | --- |
| Amounts written as 0 | 6,000 of 52,928 rounds: 5,638 undisclosed, 362 given only in another currency | Read as missing |
| Rounds of companies that are not in `objects.csv` | 302 rounds | Dropped: nothing is known about their exits |
| Exact duplicate rounds | 108 (38 of them with no amount on either copy) | Counted once, investors merged |
| Rounds with no date | 248 | Dropped |
| IPOs with no date | 600 of 1,259 rows; 188 funded companies | Dropped as events, so those companies stay in the population. Sensitivity check in notebook 6 |
| Rounds dated 1 January | 2% to 26% a year since 2000 | Probably year-only dates. A 31 December cutoff keeps them on the right side of the line |
| Records entered after the event | See above | Cannot be removed by event dates. Predictions are re-scored on records that already existed |
| No investor recorded | 37% of rounds; 13% of the 2005 population, 25% of the 2010 population | Read as missing, not as zero investors |
| Founded after its own first round | 1,642 funded companies | Founding date treated as missing |
| Post-IPO round before the cutoff | 2 to 5 companies per cutoff | Treated as already public, so not at risk |
| "Series A" also holds rounds coded as seed or angel | 1,419 seed and 413 angel rounds | Kept as the source files them. "Series A" rates are therefore a mix |
| Debt, grants and secondary sales filed as rounds | Type "other": 3,393 debt, 773 grants, 16 secondary | They count as "raised again" under the fixed target. Equity-only sensitivity in notebook 6 |
| Closures look incomplete | 272 closures dated before 2010; 145 share one date | Quiet companies stay at risk; the model cannot tell a quiet company from a closed one |
| Record dated before its event | 1,447 rounds | A creation date shows that a record existed, not what it said. "Already recorded" is an optimistic bound |
| Category and country are as of 2013 | All companies | The history is not in the data. A blank sector is probably hindsight: companies without one have an event rate below 10%, against about a third for the rest, likely because nobody completed the profile of a company that went quiet. A sensitivity check hides the blanks |

![Missing fields](figures/01_missing_fields.png)

## `crunchbase_flat`

- 54,294 rows, of which **4,856 are blank**. That leaves 49,438 rows for
  49,436 distinct companies.
- Status: 41,829 operating, 3,692 acquired, 2,603 closed, 1,314 missing (6,170 when the blank rows are
  counted). There is no IPO status, and exits carry no date.
- `founded_at` is missing for 22% of companies (29% of rows when blanks are counted).
- Junk dates: 68 founding dates before 1900 (earliest 1636) and 11 first-funding dates before 1960
  (earliest in year 1).
- 62 companies are in New Zealand.

## Other files

- `success923`: 923 rows (922 distinct ids) of companies that were acquired or closed. Companies still
  operating were left out, which is the survivorship problem that notebook 2 shows. Every row matches a
  company in `crunchbase2013` with the same final status, so it is **not independent evidence**.
- `ai_rounds_2021_2026`: a 5,000-round sample drawn from news, January 2021 to June 2026. CC BY-NC 4.0.
