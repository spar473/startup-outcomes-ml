import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest
from test_features import world
from test_leakage import CUTOFFS, _future_noise

from startup_outcomes.features import at_risk, view_before
from startup_outcomes.features_extra import CANDIDATES, extra_features, market_group

T = pd.Timestamp("2009-12-31")


def extras(tables, t=T):
    v = view_before(tables, t)
    return extra_features(v, at_risk(v))


@pytest.mark.parametrize("group", CANDIDATES)
@pytest.mark.parametrize("t", CUTOFFS)
def test_each_candidate_ignores_everything_from_the_cutoff_on(tables, t, group):
    cols = [c for part in CANDIDATES[group] for c in part]
    before, after = extras(tables, t)[cols], extras(_future_noise(tables, t), t)[cols]
    assert len(before) > 50 and before.notna().any().all()
    pdt.assert_frame_equal(before, after)


def test_investor_track_record_counts_only_what_was_known():
    rows = [("r1", "a", "2008-01-01", "seed", 1e6), ("r2", "b", "2007-01-01", "seed", 1e6),
            ("r3", "c", "2007-06-01", "seed", 1e6), ("r4", "d", "2010-06-01", "seed", 1e6)]
    links = [("r1", "a", "f1"), ("r2", "b", "f1"), ("r3", "c", "f1"), ("r4", "d", "f1")]
    t = world(rows, links)
    exits = pd.DataFrame({"company_id": ["b", "c"], "date": pd.to_datetime(["2009-01-01", "2011-01-01"])})
    t = type(t)(**{**t.__dict__, "acquisitions": exits})
    f = extras(t).loc["a"]
    assert f["investor_max_companies"] == np.log1p(2)  # b and c; d came later
    assert f["investor_max_exits"] == np.log1p(1)  # b only; c was acquired after the cutoff


def test_velocity_and_first_round():
    rows = [("r1", "a", "2006-01-01", "angel", 1e5), ("r2", "a", "2009-01-01", "series-a", 1e6),
            ("r3", "b", "2009-01-01", "venture", np.nan)]
    f = extras(world(rows))
    assert f.loc["a", "months_between_rounds"] == pytest.approx(36, abs=0.1)
    assert f.loc["a", "rounds_last_24m"] == 1
    assert f.loc["a", "log_amount_step_up"] == pytest.approx(np.log1p(1e6) - np.log1p(1e5))
    assert f.loc["a", "first_stage"] == 0 and f.loc["a", "log_first_round"] == np.log1p(1e5)
    assert f.loc["b", ["months_between_rounds", "log_amount_step_up", "log_first_round"]].isna().all()


def test_market_groups_keep_unknown_apart():
    got = market_group(pd.Series(["biotech", "unknown", "pets"]))
    assert got.tolist() == ["health", "unknown", "other"]
