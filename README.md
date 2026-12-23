# startup-outcomes-ml

How much of "startup success prediction" on public venture data is real once the model can only see what
was known at the time?

![Leaky and honest scores for two models](docs/figures/07_decomposition_with_sealed.png)

**Asked the same 24-month question on the same companies, boosting loses 49% (46% to 51%) of its apparent skill above
chance once it may use only the past, and logistic regression loses 42% (40% to 44%).** The figure compares different
questions: the usual public-notebook recipe scores a ROC AUC of 0.806 on Crunchbase 2013, and the same model tested
honestly scores 0.693 on 2007 to 2009 and 0.752 on a sealed test year. The 24-month question is the harsher one; judged
on the recipe's own question, boosting loses 35% and logistic regression nothing. What is left mostly predicts the next
funding round. It is much weaker on exits.

**Start here:** [the one-page result](docs/RESULT.md).

## What was done

Public notebooks on this kind of data can share three habits: features measured at the end of the data,
success read from the final status, and a random train/test split. This repository repeats that recipe,
removes one habit at a time, and shows what is left.

- **Point-in-time features.** They come from events dated strictly before the prediction date, and tests change
  every later event to check that nothing moves. On the real data, deleting every later round,
  exit and closure changes no feature value (2005 to 2009). Sector and country are the exception: the data only has them
  as of 2013. The result page measures what blank ones give away; it cannot tell whether a filled-in one changed.
- **Fixed 24-month outcome.** Did the company raise again, get acquired or go public? Dates whose window runs
  past the end of the data are refused.
- **Walk-forward testing.** A model is trained only on years whose outcomes were already known.
- **A sealed test year.** 2010 was held back and scored once, after every choice was fixed.
- **Checked by separate AI agents.** One tried to leak the future into the features. Others reviewed the work
  eight times with their own code, and failed parts of it the first six times. The fixes are in the
  [work log](docs/LOG.md).

## Read more

| Page | What is in it |
| --- | --- |
| [RESULT.md](docs/RESULT.md) | One page: what survives, and what this does and does not show |
| [report.html](docs/report.html) | The result and all notebooks on one page, to download and share |
| [RESULTS.md](docs/RESULTS.md) | Every table, generated from the saved runs |
| [EVALUATION_PLAN.md](docs/EVALUATION_PLAN.md) | The plan, fixed first, with dated changes |
| [DATA_CARD.md](docs/DATA_CARD.md) | What is wrong with the data, and what was done about it |
| [DATASETS.md](docs/DATASETS.md) | Every file, its source, licence and hash |
| [MODEL_CARD.md](docs/MODEL_CARD.md) and [MODEL_INFO_SHEET.md](docs/MODEL_INFO_SHEET.md) | Intended use, limits, and the argument against leakage |
| [RELATED_WORK.md](docs/RELATED_WORK.md) | Sources, and what each one contributed |
| [QUESTIONS.md](docs/QUESTIONS.md) | Questions to the owner, and the answers |

The notebooks in [`notebooks/`](notebooks) run in order and show aggregates only:
registry and audit (01), naive replication (02), leakage decomposition (03), model ladder (04), calibration
(05), error analysis (06), sealed test (07), base rates (08), a second Crunchbase export (09), recent AI
rounds (10), follow-up questions asked after the sealed test (11), two newer models (12), and scores by what was on
file and by year (13).

## Run it

Python 3.12 on Linux or Windows.

```bash
python -m pip install -e ".[dev,notebooks]"
python -m pytest
```

For the exact versions behind the committed numbers, add `-c constraints.txt` to the install command.

The tests and all notebooks run on made-up data, so no download is needed. For the real data, follow
[DATA.md](docs/DATA.md), then:

```bash
startup-outcomes run crunchbase2013 outputs/cb2013        # honest scores on the development years
startup-outcomes decompose crunchbase2013                 # the leakage decomposition
startup-outcomes base-rates crunchbase2013                # how often companies raise again, as a CSV
startup-outcomes report                                   # rebuild docs/RESULTS.md
startup-outcomes html                                     # rebuild docs/report.html
```

Notebook 12 on the real data also needs CatBoost and TabICLv2: `python -m pip install -e ".[challengers]"`. This
brings PyTorch, and TabICLv2 downloads 110 MB of weights on first use. The committed run used an 8 GB
GPU and took seven minutes; a CPU run was not tried.

To run a notebook on made-up data, set `STARTUP_OUTCOMES_DATASET=synthetic`.

## Layout

| Path | What it does |
| --- | --- |
| `src/startup_outcomes/registry.py`, `ingest.py` | Load data by id, check file hashes, clean |
| `src/startup_outcomes/features.py`, `features_extra.py` | The `view_before` gate and the features |
| `src/startup_outcomes/labels.py`, `splits.py` | 24-month labels, walk-forward folds, the sealed year |
| `src/startup_outcomes/models.py`, `ladder.py`, `final.py` | Models, nested tuning, what was chosen |
| `src/startup_outcomes/challengers.py` | CatBoost and TabICLv2, compared after the sealed test |
| `src/startup_outcomes/bootstrap.py`, `calibrate.py`, `analysis.py`, `sensitivity.py` | Intervals, calibration, error analysis, robustness |
| `src/startup_outcomes/naive.py`, `decompose.py`, `survivorship.py` | The leaky recipe, kept to be explained |
| `src/startup_outcomes/sealed.py` | The sealed test. It refuses to run twice |
| `src/startup_outcomes/base_rates.py`, `flat.py`, `then_and_now.py` | Base rates and the two outside checks |
| `src/startup_outcomes/followup.py`, `controls.py`, `records.py` | Questions asked after the sealed test, two leak controls, and scores by what was on file |
| `src/startup_outcomes/figures.py`, `viz.py`, `report.py`, `html_report.py` | Figures and the generated pages |

## Limits

This is US-heavy data that ends in 2013. It says nothing about New Zealand ventures or about any live
company, and it is not investment advice.

## Licence

The code and documentation are under the [MIT licence](LICENSE). It does not cover the data. Each dataset keeps its own
terms, listed in [DATASETS.md](docs/DATASETS.md), and so do the tables and figures made from it. The recent AI rounds
(notebook 10) are CC BY-NC 4.0: no commercial use.

Data credit: Crunchbase 2013 Snapshot © 2013 (CC-BY).
