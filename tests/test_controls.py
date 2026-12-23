"""The controls must pass on the honest pipeline and fail as soon as a leak is planted."""

import pandas as pd

from startup_outcomes import controls
from startup_outcomes.final import FINAL_CATEGORICAL, FINAL_NUMERIC, development_data

CUTOFFS = [pd.Timestamp("2008-12-31"), pd.Timestamp("2009-12-31")]


def test_rewind_removes_every_later_fact(tables):
    t = CUTOFFS[0]
    r = controls.rewind(tables, t)
    for events in (r.rounds, r.acquisitions, r.ipos):
        assert (events["date"] < t).all()
    assert set(r.companies["status"]) == {"unknown"}
    assert not (r.companies["closed_at"] >= t).any()
    assert r.snapshot.empty
    assert r.investments["round_id"].isin(r.rounds["round_id"]).all()


def test_rewind_check_is_clean_and_the_contrast_is_not(tables):
    c = controls.rewind_check(tables, CUTOFFS)
    assert c["same_companies"].all()
    assert (c["values_changed"] == 0).all()
    assert (c["companies_changed_at_the_end"] > 0.1).all()


def test_rewind_check_catches_a_planted_leak(tables, monkeypatch):
    honest = controls.features_as_of
    later = tables.rounds.groupby("company_id").size()

    def leaky(tables_now, t):
        X = honest(tables_now, t)
        return X.assign(n_rounds=tables_now.rounds.groupby("company_id").size().reindex(X.index))

    assert later.max() > 1
    monkeypatch.setattr(controls, "features_as_of", leaky)
    assert (controls.rewind_check(tables, CUTOFFS)["values_changed"] > 0).all()


def test_shuffled_labels_leave_nothing_to_learn(tables):
    folds, data = development_data(tables)
    s = controls.shuffled_labels(data, folds, FINAL_NUMERIC, FINAL_CATEGORICAL, repeats=8).set_index("model")
    assert (s["lo"] < 0.55).all()
    assert s["estimate"].between(0.44, 0.56).all()
