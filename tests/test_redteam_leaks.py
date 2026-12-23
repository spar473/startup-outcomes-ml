"""Red team: attacks that got through when written. Each docstring says what leaks and how."""

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from startup_outcomes import synthetic
from startup_outcomes.bootstrap import precision_at_prevalence
from startup_outcomes.cli import run
from startup_outcomes.features import features_as_of
from startup_outcomes.ingest import load, make_tables
from startup_outcomes.labels import usable_cutoffs
from startup_outcomes.splits import yearly_cutoffs

T = pd.Timestamp("2008-12-31")
SEALED = "2010-12-31"  # fixed by date in docs/EVALUATION_PLAN.md, 2026-12-23


@pytest.fixture(scope="module")
def files():
    return synthetic.generate(n_companies=600, seed=11)


def _write(files, folder, **changed):
    folder.mkdir(exist_ok=True)
    for name, df in {**files, **{f"{k}.csv": v for k, v in changed.items()}}.items():
        df.to_csv(folder / name, index=False)
    return folder


def _with_future_typo(files):
    typo = pd.DataFrame([{"ipo_id": 9999, "object_id": "c:1", "public_at": "2031-01-01"}])
    return pd.concat([files["ipos.csv"], typo], ignore_index=True)


def test_one_mistyped_future_date_does_not_make_censored_cutoffs_usable(files, tmp_path):
    """`data_end` is the maximum of all event dates, so one row dated 2031 moves it to 2031. The
    31 December 2011 cutoff then passes the censoring check although its label window runs past the
    real end of the data, and events missing from the snapshot are read as failures."""
    years = yearly_cutoffs(2005, 2011)
    clean = usable_cutoffs(load(_write(files, tmp_path / "clean")), years)
    typo = usable_cutoffs(load(_write(files, tmp_path / "typo", ipos=_with_future_typo(files))), years)
    assert clean[-1] == pd.Timestamp(SEALED)
    assert typo == clean


@pytest.mark.parametrize("attack", ["future_dated_row", "horizon_12"])
def test_run_never_scores_the_sealed_cutoff(files, tmp_path, attack):
    """`seal` holds back whichever fold is last, not the 2010-12-31 cutoff the plan names. Anything that
    makes the 2011 cutoff usable (a mistyped future date, or `--horizon 12`) seals 2011 instead, and the
    development command `run` scores 2010 and writes its labels and predictions to disk."""
    changed = {"ipos": _with_future_typo(files)} if attack == "future_dated_row" else {}
    data = _write(files, tmp_path / "data", **changed)
    run(str(data), str(tmp_path / "out"), 2005, 2011, 12 if attack == "horizon_12" else 24)
    scored = pd.read_csv(tmp_path / "out" / "walk_forward_metrics.csv")["test_cutoff"]
    assert SEALED not in set(scored)


def test_format_of_a_later_row_does_not_change_past_features(files, tmp_path):
    """`_dates` lets pandas infer one format from the first row and turns everything else into NaT. A
    2013 round written with a time of day at the top of the file therefore erases every date-only round
    before the cutoff, with no error. The reverse also holds: an exit dated before t but written with a
    time is dropped, which leaves an exited company at risk."""
    fr = files["funding_rounds.csv"]
    late = fr.iloc[[0]].assign(funding_round_id=99999, funded_at="2013-05-05 09:30:00")
    before = features_as_of(load(_write(files, tmp_path / "a")), T)
    changed = _write(files, tmp_path / "b", funding_rounds=pd.concat([late, fr], ignore_index=True))
    pdt.assert_frame_equal(before, features_as_of(load(changed), T))


def test_investment_without_a_round_does_not_change_past_features(files, tmp_path):
    """One investment row with an empty round id makes pandas read the id column as float, so ids become
    "1.0" and no longer match "1". Every link is lost and `n_investors` is 0 for every company. A row
    that belongs to no known round must not move any feature."""
    inv = files["investments.csv"]
    stray = pd.DataFrame([{"funding_round_id": np.nan, "funded_object_id": "c:1",
                           "investor_object_id": "f:1"}])
    before = features_as_of(load(_write(files, tmp_path / "a")), T)
    changed = _write(files, tmp_path / "b", investments=pd.concat([inv, stray], ignore_index=True))
    pdt.assert_frame_equal(before, features_as_of(load(changed), T), check_dtype=False)


def test_same_day_rounds_do_not_depend_on_file_order():
    """Two rounds on the same day before t: `log_last_round` takes whichever is lower in the file. If the
    file is in order of entry, that is when each record was typed in, which can be after t."""
    companies = pd.DataFrame({"company_id": ["a"], "name": "a", "category": "web", "country": "USA",
                              "status": "operating", "founded_at": pd.Timestamp("2005-01-01"),
                              "closed_at": pd.NaT})
    rounds = pd.DataFrame({"round_id": ["r1", "r2"], "company_id": "a", "date": pd.Timestamp("2008-01-01"),
                           "round_type": ["seed", "series-a"], "amount_usd": [1e5, 5e6]})
    inv = pd.DataFrame({"round_id": ["r1"], "company_id": ["a"], "investor_id": ["f1"]})
    no_exits = pd.DataFrame({"company_id": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]")})

    def features(r):
        snapshot = companies[["company_id"]]
        return features_as_of(make_tables(companies, snapshot, r, inv, no_exits, no_exits), T)

    pdt.assert_frame_equal(features(rounds), features(rounds.iloc[::-1]))


def test_restated_precision_does_not_reward_row_order():
    """`precision_at_prevalence` breaks ties by row position. Panel rows are sorted by company_id, which
    can carry the outcome (older ids had longer to succeed), so a constant score looks perfect when the
    positives come first. `weighted_metrics` already handles ties; this function does not."""
    y = np.r_[np.ones(20), np.zeros(80)]
    r = precision_at_prevalence(y, np.full(100, 0.3))
    assert r["observed_precision"] == pytest.approx(0.2)
