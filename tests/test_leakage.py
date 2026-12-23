"""The leakage guard: features built as of t must not change when anything dated
on or after t changes, nor when snapshot aggregates or final status change."""

from dataclasses import replace

import pandas as pd
import pandas.testing as pdt
import pytest

from startup_outcomes.features import features_as_of

CUTOFFS = ["2006-12-31", "2008-06-30", "2010-12-31"]


def _future_noise(tables, t):
    t = pd.Timestamp(t)
    ids = tables.companies["company_id"].tolist()
    new_rounds = pd.DataFrame({
        "round_id": [f"future-{i}" for i in range(len(ids))],
        "company_id": ids,
        "date": t,  # exactly at the cutoff: must be excluded too
        "round_type": "series-c+",
        "amount_usd": 1e9,
    })
    later = new_rounds.assign(round_id=lambda d: d["round_id"] + "b",
                              date=t + pd.Timedelta(days=400))
    new_inv = pd.DataFrame({"round_id": new_rounds["round_id"], "company_id": ids,
                            "investor_id": "f:future"})
    acq = pd.DataFrame({"company_id": ids, "date": t + pd.Timedelta(days=1), "price": 1e9})
    companies = tables.companies.assign(
        status="ipo",
        closed_at=tables.companies["closed_at"].where(tables.companies["closed_at"] < t, t),
        founded_at=tables.companies["founded_at"].where(tables.companies["founded_at"] < t, t),
    )
    snapshot = tables.snapshot.assign(funding_total_usd=1e12, relationships=999, milestones=999)
    return replace(
        tables,
        companies=companies,
        snapshot=snapshot,
        rounds=pd.concat([tables.rounds, new_rounds, later], ignore_index=True),
        investments=pd.concat([tables.investments, new_inv], ignore_index=True),
        acquisitions=pd.concat([tables.acquisitions, acq], ignore_index=True),
        ipos=pd.concat([tables.ipos, acq[["company_id", "date"]]], ignore_index=True),
    )


@pytest.mark.parametrize("t", CUTOFFS)
def test_features_ignore_everything_from_cutoff_on(tables, t):
    before = features_as_of(tables, t)
    after = features_as_of(_future_noise(tables, t), t)
    assert len(before) > 50
    pdt.assert_frame_equal(before, after)


def test_features_do_change_with_past_events(tables):
    """Guard against a vacuous test: a past event must move the features."""
    t = pd.Timestamp("2008-06-30")
    before = features_as_of(tables, t)
    cid = before.index[0]
    extra = pd.DataFrame({"round_id": ["past-1"], "company_id": [cid],
                          "date": [t - pd.Timedelta(days=1)], "round_type": ["seed"],
                          "amount_usd": [5e5]})
    changed = features_as_of(replace(tables, rounds=pd.concat([tables.rounds, extra])), t)
    assert changed.loc[cid, "n_rounds"] == before.loc[cid, "n_rounds"] + 1
