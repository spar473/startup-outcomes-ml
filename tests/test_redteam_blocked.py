"""Red team: attacks that are blocked, kept because test_leakage.py does not cover them."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from startup_outcomes.evaluate import run_walk_forward
from startup_outcomes.features import features_as_of
from startup_outcomes.labels import labels_at
from startup_outcomes.splits import Fold


def _world_as_of(tables, t):
    """The same tables with everything dated on or after t deleted, not merely altered."""
    c = tables.companies
    rounds = tables.rounds[tables.rounds["date"] < t]
    return replace(
        tables,
        companies=c.assign(status="unknown", recorded_at=pd.NaT,
                           founded_at=c["founded_at"].where(c["founded_at"] < t),
                           closed_at=c["closed_at"].where(c["closed_at"] < t)),
        snapshot=tables.snapshot.iloc[:0],
        rounds=rounds.assign(recorded_at=pd.NaT),
        investments=tables.investments[tables.investments["round_id"].isin(rounds["round_id"])],
        acquisitions=tables.acquisitions[tables.acquisitions["date"] < t],
        ipos=tables.ipos[tables.ipos["date"] < t],
    )


@pytest.mark.filterwarnings("ignore")
def test_test_fold_predictions_need_nothing_dated_from_the_test_cutoff_on(tables):
    """End to end: features, training labels, population, imputation, scaling and one-hot together.
    Deleting the whole future of the test cutoff must leave every prediction unchanged."""
    fold = Fold((pd.Timestamp("2005-12-31"), pd.Timestamp("2006-12-31")), pd.Timestamp("2008-12-31"))
    _, full = run_walk_forward(tables, [fold])
    _, cut = run_walk_forward(_world_as_of(tables, fold.test_cutoff), [fold])
    assert full["y"].sum() > 0 and cut["y"].sum() == 0  # the future really was there, and is gone
    assert full.loc[full["model"] == "boosting", "p"].nunique() > 10
    pdt.assert_frame_equal(full.drop(columns="y"), cut.drop(columns="y"))


def test_time_of_day_decides_which_side_of_the_cutoff_an_event_is_on(tables):
    """One second before midnight is a feature and not a label; midnight itself is a label only."""
    t = pd.Timestamp("2008-12-31")
    quiet = labels_at(tables, t).loc[lambda y: y == 0].index[0]
    base = features_as_of(tables, t).loc[quiet, "n_rounds"]
    for date, seen, label in [(t - pd.Timedelta(seconds=1), 1, 0), (t, 0, 1)]:
        extra = pd.DataFrame({"round_id": ["edge"], "company_id": [quiet], "date": [date],
                              "round_type": ["seed"], "amount_usd": [np.nan]})
        changed = replace(tables, rounds=pd.concat([tables.rounds, extra], ignore_index=True))
        assert features_as_of(changed, t).loc[quiet, "n_rounds"] == base + seen
        assert labels_at(changed, t)[quiet] == label
