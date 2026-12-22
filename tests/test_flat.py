import numpy as np
import pandas as pd
import pytest

from startup_outcomes import flat


@pytest.fixture(scope="module")
def df(tables):
    return flat.clean(flat.synthetic_flat(tables))


def test_label_rules():
    first = ["2010-01-01"] * 5
    last = ["2010-01-01", "2011-12-31", "2012-01-01", "2013-06-01", "2010-01-01"]
    y = flat.second_round_labels(first, last, [1, 2, 2, 5, 2])
    assert y["y"].tolist()[:2] == [0, 1]
    # A last round on or after the end of the window says nothing about the window itself.
    assert y["y"].isna().tolist() == [False, False, True, True, False]
    assert y["y_low"].tolist() == [0, 1, 0, 0, 1]
    assert y["y_high"].tolist() == [0, 1, 1, 1, 1]


def test_training_windows_close_before_the_test_year():
    for year in flat.TEST_YEARS:
        latest = pd.Timestamp(f"{max(flat.training_years(year))}-12-31") + pd.DateOffset(months=24)
        assert latest < pd.Timestamp(f"{year}-01-01")


def test_every_test_window_ends_inside_the_data():
    assert pd.Timestamp(f"{max(flat.TEST_YEARS)}-12-31") + pd.DateOffset(months=24) <= flat.DATA_END


def test_junk_dates_become_missing(tables):
    raw = flat.synthetic_flat(tables).head(4)
    raw["founded_at"] = ["1636-09-08", "not a date", "2050-01-01", None]
    raw["first_funding_at"] = ["2005-01-01", "2005-01-01", "2005-01-01", "0001-05-14"]
    raw["last_funding_at"] = "2006-01-01"
    out = flat.clean(raw)
    assert len(out) == 3
    assert out["age_months"].isna().all()


def test_honest_features_ignore_everything_after_the_first_round(tables):
    raw = flat.synthetic_flat(tables)
    later = raw.assign(last_funding_at="2014-12-01", funding_rounds=9.0, status="acquired",
                       **{" funding_total_usd ": "9,999,999"}, round_C=1.0)
    cols = ["company_id", "t", *flat.NUMERIC, *flat.CATEGORICAL]
    pd.testing.assert_frame_equal(flat.clean(raw)[cols], flat.clean(later)[cols])
    assert not set(flat.SNAPSHOT) & {*flat.NUMERIC, *flat.CATEGORICAL}


def test_scores_have_the_same_rows_for_low_and_high(df):
    s = flat.honest_scores(df, n_boot=5)
    n = s.groupby("unknown")["n"].first()
    assert n["unknown counted as no"] == n["unknown counted as yes"] >= n["unknown rows dropped"]
    base = s[s["metric"] == "base_rate"].groupby("unknown")["estimate"].first()
    assert base["unknown counted as no"] <= base["unknown counted as yes"]
    assert np.isfinite(s["estimate"]).all()


def test_blank_check_hides_or_isolates_the_blanks(df):
    holes = df.assign(market=df["market"].where(np.arange(len(df)) % 5 > 0, "unknown"),
                      age_months=df["age_months"].where(np.arange(len(df)) % 7 > 0))
    filled = flat.fill_blanks(holes)
    assert not (filled["market"] == "unknown").any()
    assert filled["age_months"].notna().all()
    kept = holes["market"] != "unknown"
    assert (filled.loc[kept, "market"] == holes.loc[kept, "market"]).all()
    flags = flat.only_blanks(holes)
    assert set(flags["market"]) == {"known", "unknown"}
    assert (flags["market"] == "unknown").equals(holes["market"] == "unknown")
    assert set(flags["age_months"].dropna()) == {0.0}
    assert set(flat.only_blanks(holes.assign(state="unknown"))["state"]) == {"known"}
    # Rig the data so that a blank gives the answer away: only the version that keeps blanks may see it.
    rigged = df.assign(market=df["market"].where(df["y"] == 1, "unknown"))
    t = flat.blank_check(rigged, n_boot=5).query("metric == 'roc_auc' and model == 'logistic'")
    auc = t.set_index("version")["estimate"]
    assert auc["only which fields are blank"] > 0.95 > auc["blank fields filled in"]
