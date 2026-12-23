"""Feature definitions on a hand-made company, so each rule has one visible reason."""

import numpy as np
import pandas as pd

from startup_outcomes.features import at_risk, features_as_of, view_before
from startup_outcomes.ingest import make_tables

T = pd.Timestamp("2009-12-31")
D = pd.Timestamp


def world(rounds, investments=(), founded="2005-01-01"):
    ids = sorted({r[1] for r in rounds})
    companies = pd.DataFrame({"company_id": ids, "name": "x", "category": "web", "country": "USA",
                              "status": "operating", "founded_at": D(founded), "closed_at": pd.NaT})
    r = pd.DataFrame(rounds, columns=["round_id", "company_id", "date", "round_type", "amount_usd"])
    r["date"] = pd.to_datetime(r["date"])
    inv = pd.DataFrame(investments, columns=["round_id", "company_id", "investor_id"])
    none = pd.DataFrame({"company_id": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]")})
    return make_tables(companies, companies[["company_id"]], r, inv, none, none)


def test_unrecorded_investors_are_missing_not_zero():
    t = world([("r1", "a", "2008-01-01", "seed", 1e6), ("r2", "b", "2008-01-01", "seed", 1e6)],
              [("r1", "a", "f1"), ("r1", "a", "f2")])
    f = features_as_of(t, T)
    assert f.loc["a", "n_investors"] == 2
    assert np.isnan(f.loc["b", "n_investors"])


def test_undisclosed_last_round_is_missing_not_an_older_amount():
    t = world([("r1", "a", "2007-01-01", "seed", 1e6), ("r2", "a", "2008-01-01", "series-a", np.nan)])
    f = features_as_of(t, T)
    assert np.isnan(f.loc["a", "log_last_round"])
    assert f.loc["a", "log_total_raised"] == np.log1p(1e6)


def test_founding_date_after_the_first_round_is_not_believed():
    t = world([("r1", "a", "2007-01-01", "seed", 1e6)], founded="2008-06-01")
    assert np.isnan(features_as_of(t, T).loc["a", "age_months"])


def test_post_ipo_round_before_the_cutoff_means_already_public():
    rows = [("r1", "a", "2007-01-01", "seed", 1e6), ("r2", "a", "2009-01-01", "post-ipo", 1e8),
            ("r3", "b", "2007-01-01", "seed", 1e6), ("r4", "b", "2010-06-01", "post-ipo", 1e8)]
    assert list(at_risk(view_before(world(rows), T))) == ["b"]  # b's post-IPO round is still ahead
