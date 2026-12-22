import numpy as np
import pandas as pd
import pytest

from startup_outcomes import then_and_now as tn


def rounds(rows, end="2020-01-01"):
    df = pd.DataFrame(rows, columns=["company_id", "date", "stage"])
    return df.assign(date=pd.to_datetime(df["date"]), end=pd.Timestamp(end))


def test_spells_measure_the_gap_to_the_next_round_or_the_end():
    s = tn.spells(rounds([("a", "2018-01-01", "Series A"), ("a", "2019-01-01", "Series B"),
                          ("b", "2019-07-01", None)]))
    assert s["again"].tolist() == [True, False]
    assert s["months"].round().tolist() == [12, 12]


def test_kaplan_meier_without_censoring_is_a_plain_share():
    months, again = np.array([5.0, 10, 30, 40]), np.array([True, True, True, True])
    assert tn.kaplan_meier(months, again, np.ones(4), 24) == pytest.approx(0.5)


def test_kaplan_meier_textbook_example_with_censoring_and_ties():
    # Risk sets: 5 at t=1 (1 event), 4 at t=2 (2 tied events), then one censored at 2, last event at 4.
    months = np.array([1.0, 2, 2, 2, 4])
    again = np.array([True, True, True, False, True])
    assert tn.kaplan_meier(months, again, np.ones(5), 3) == pytest.approx(1 - (4 / 5) * (2 / 4))


def test_weights_equal_repeated_rows():
    rng = np.random.default_rng(0)
    m, a, w = rng.integers(1, 30, 50).astype(float), rng.random(50) < 0.5, rng.integers(0, 4, 50)
    repeated = tn.kaplan_meier(np.repeat(m, w), np.repeat(a, w), np.ones(w.sum()), 24)
    assert tn.kaplan_meier(m, a, w.astype(float), 24) == pytest.approx(repeated)


def test_old_window_has_the_same_length(tables):
    r = tn.old_rounds(tables, months=66)
    assert r["date"].min() > r["end"].max() - pd.DateOffset(months=66)
    share = tn.next_round_share(r, n_boot=5)
    assert ((share["lo"] <= share["rate"] + 0.1) & share["rate"].between(0, 1)).all()
    assert tn.stage_mix(r)["share"].sum() == pytest.approx(1)
