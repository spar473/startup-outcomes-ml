import numpy as np
import pandas as pd
import pytest

from startup_outcomes import base_rates as br
from startup_outcomes.features import at_risk, view_before
from startup_outcomes.labels import labels_at
from startup_outcomes.splits import SEALED_CUTOFF, SealedError

T = pd.Timestamp("2009-12-31")


def test_the_sealed_cutoff_is_refused_and_never_a_default(tables):
    assert SEALED_CUTOFF not in br.base_rate_cutoffs(tables)
    with pytest.raises(SealedError):
        br.outcome_rows(tables, [T, SEALED_CUTOFF])


def test_rows_match_the_study_population_and_label(tables):
    rows = br.outcome_rows(tables, [T]).set_index("company_id")
    assert set(rows.index) == set(at_risk(view_before(tables, T)))
    either = rows[["new_round", "exit"]].max(axis=1)
    pd.testing.assert_series_equal(either.sort_index(), labels_at(tables, T), check_names=False,
                                   check_dtype=False)


def test_stage_and_market_ignore_events_on_or_after_the_cutoff(tables):
    before = br.outcome_rows(tables, [T])
    late = tables.rounds.assign(round_type=tables.rounds["round_type"].where(tables.rounds["date"] < T,
                                                                             "private-equity"))
    after = br.outcome_rows(type(tables)(**{**vars(tables), "rounds": late}), [T])
    pd.testing.assert_frame_equal(before[["stage", "market_group"]], after[["stage", "market_group"]])


def test_interval_widens_when_companies_repeat():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.integers(0, 2, 300))
    once = br.clustered_rate(y, pd.Series(range(300)))
    thrice = br.clustered_rate(pd.concat([y] * 3, ignore_index=True), pd.Series(list(range(300)) * 3))
    assert thrice["rate"] == once["rate"]
    assert thrice["companies"] == 300
    # Three identical copies carry no more information than one.
    assert thrice["hi"] - thrice["lo"] == pytest.approx(once["hi"] - once["lo"], rel=0.02)


def test_all_zero_group_still_gets_an_upper_bound():
    r = br.clustered_rate(pd.Series([0] * 40), pd.Series(range(40)))
    assert r["rate"] == 0
    assert 0.05 < r["hi"] < 0.12


def test_small_cells_show_their_count_but_no_rate(tables):
    rows = br.outcome_rows(tables, [T]).head(br.MIN_COMPANIES - 1).assign(stage="Series A")
    out = br.base_rates(rows, ["stage"])
    assert out["rate"].isna().all()
    assert (out["companies"] == br.MIN_COMPANIES - 1).all()


def test_export_is_labelled_and_adds_up(tables, tmp_path):
    df = br.export(tables, "synthetic", tmp_path / "base_rates.csv")
    back = pd.read_csv(tmp_path / "base_rates.csv")
    assert len(back) == len(df)
    assert back["note"].str.contains("SYNTHETIC").all()
    rounds = back[(back["outcome"] == "new_round") & (back["records"] == "all")]
    total = rounds[(rounds["stage"] == "all") & (rounds["market_group"] == "all")]["rows"].iloc[0]
    assert rounds[(rounds["stage"] != "all") & (rounds["market_group"] == "all")]["rows"].sum() == total
    assert "company_id" not in back
