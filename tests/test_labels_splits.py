import pandas as pd
import pytest

from startup_outcomes.evaluate import panel
from startup_outcomes.features import features_as_of
from startup_outcomes.ingest import make_tables
from startup_outcomes.labels import labels_at, usable_cutoffs
from startup_outcomes.splits import SealedError, seal, walk_forward, yearly_cutoffs

T = pd.Timestamp("2010-01-01")


def _tiny():
    d = pd.Timestamp
    companies = pd.DataFrame({
        "company_id": ["raises", "quiet", "acquired_in_window", "exited_before", "never_funded",
                       "closes_in_window"],
        "name": list("abcdef"),
        "category": "software",
        "country": "USA",
        "status": "operating",
        "founded_at": d("2005-01-01"),
        "closed_at": [pd.NaT] * 5 + [d("2010-06-01")],
    })
    snapshot = companies[["company_id"]].assign(funding_rounds=1, funding_total_usd=1.0,
                                                milestones=0, relationships=0)
    rounds = pd.DataFrame({
        "round_id": ["r1", "r2", "r3", "r4", "r5", "r6", "r7"],
        "company_id": ["raises", "raises", "quiet", "acquired_in_window", "exited_before",
                       "closes_in_window", "never_funded"],
        "date": [d("2008-01-01"), d("2011-03-01"), d("2008-01-01"), d("2009-01-01"),
                 d("2007-01-01"), d("2008-01-01"), d("2012-12-01")],
        "round_type": "seed",
        "amount_usd": 1e6,
    })
    investments = pd.DataFrame({"round_id": ["r1"], "company_id": ["raises"], "investor_id": ["f1"]})
    acquisitions = pd.DataFrame({"company_id": ["acquired_in_window", "exited_before"],
                                 "date": [d("2011-01-01"), d("2009-01-01")], "price": 1.0})
    ipos = pd.DataFrame({"company_id": ["x"], "date": [d("2013-12-31")]})
    return make_tables(companies, snapshot, rounds, investments, acquisitions, ipos)


def test_labels_cover_only_at_risk_companies_and_the_window():
    y = labels_at(_tiny(), T)
    assert set(y.index) == {"raises", "quiet", "acquired_in_window", "closes_in_window"}
    assert y["raises"] == 1  # new round inside the window
    assert y["acquired_in_window"] == 1
    assert y["quiet"] == 0
    assert y["closes_in_window"] == 0  # closure is a negative outcome


def test_features_and_labels_share_the_population():
    tables = _tiny()
    assert list(features_as_of(tables, T).index) == list(labels_at(tables, T).index)


def test_censored_cutoff_is_refused():
    with pytest.raises(ValueError, match="censored"):
        labels_at(_tiny(), pd.Timestamp("2012-12-31"))
    assert usable_cutoffs(_tiny(), [T, pd.Timestamp("2012-12-31")]) == [T]


def test_walk_forward_training_windows_close_before_test():
    folds = walk_forward(yearly_cutoffs(2004, 2011), horizon_months=24)
    assert folds, "expected at least one fold"
    for f in folds:
        for c in f.train_cutoffs:
            assert c + pd.DateOffset(months=24) <= f.test_cutoff
    assert folds[0].test_cutoff == pd.Timestamp("2006-12-31")


def test_seal_holds_back_the_cutoff_named_in_the_plan():
    folds = walk_forward(yearly_cutoffs(2005, 2010), horizon_months=24)
    dev, sealed = seal(folds)
    assert [f.test_cutoff.year for f in dev] == [2007, 2008, 2009]
    assert sealed.test_cutoff == pd.Timestamp("2010-12-31")
    assert [c.year for c in sealed.train_cutoffs] == [2005, 2006, 2007, 2008]
    assert all(sealed.test_cutoff not in (*f.train_cutoffs, f.test_cutoff) for f in dev)


def test_panel_refuses_the_sealed_cutoff_unless_told(tables):
    with pytest.raises(SealedError, match="2010-12-31"):
        panel(tables, [pd.Timestamp("2010-12-31")])
    assert len(panel(tables, [pd.Timestamp("2010-12-31")], unseal=True))


def test_shorter_horizon_does_not_unseal():
    dev, sealed = seal(walk_forward(yearly_cutoffs(2005, 2012), horizon_months=12))
    assert max(f.test_cutoff for f in dev) == pd.Timestamp("2009-12-31")
    assert sealed.test_cutoff == pd.Timestamp("2010-12-31")


def test_seal_without_folds():
    assert seal([]) == ([], None)
