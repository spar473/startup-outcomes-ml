import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from startup_outcomes import bootstrap as bs


@pytest.fixture(scope="module")
def scored():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = np.round(np.clip(0.3 * y + rng.random(400) * 0.7, 0, 1), 2)  # rounding makes ties
    return y, p


def test_weighted_metrics_match_scikit_learn(scored):
    y, p = scored
    w = np.random.default_rng(1).integers(0, 4, (3, 400))
    m = bs.weighted_metrics(y, p, w)
    for i in range(3):
        assert m["roc_auc"][i] == pytest.approx(roc_auc_score(y, p, sample_weight=w[i]))
        assert m["average_precision"][i] == pytest.approx(average_precision_score(y, p, sample_weight=w[i]))
        assert m["brier"][i] == pytest.approx(brier_score_loss(y, p, sample_weight=w[i]))


def test_constant_scores_give_the_base_rate_whatever_the_row_order():
    y = np.r_[np.ones(20), np.zeros(80)]
    m = bs.weighted_metrics(y, np.full(100, 0.3), np.ones(100))
    assert m["precision_at_k"][0] == pytest.approx(0.2)
    assert m["top_decile_lift"][0] == pytest.approx(1.0)
    assert m["average_precision"][0] == pytest.approx(0.2)


def _frame(n=300, seed=2):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return pd.DataFrame({"company_id": np.repeat(np.arange(n // 2), 2), "cutoff": np.tile([1, 2], n // 2),
                         "y": y, "good": y + rng.normal(size=n), "noise": rng.normal(size=n)})


def test_rows_of_one_company_are_drawn_together():
    w = bs.company_weights(np.array([0, 0, 1, 2, 2]), 3, 50, np.random.default_rng(0))
    assert (w[:, 0] == w[:, 1]).all() and (w[:, 3] == w[:, 4]).all()
    assert w[:, [0, 2, 3]].sum(axis=1).tolist() == [3] * 50


def test_intervals_and_paired_difference():
    reps = bs.replicate(_frame(), ["good", "noise"], n_boot=300)
    ci = bs.intervals(reps).set_index(["fold", "model", "metric"])
    good = ci.loc[("mean", "good", "roc_auc")]
    assert good["lo"] < good["estimate"] < good["hi"]
    d = bs.difference(reps, "good", "noise")
    assert d["clear"] and d["lo"] > 0
    assert not bs.difference(reps, "good", "good")["clear"]


def test_replicates_are_reproducible():
    a = bs.replicate(_frame(), ["good"], n_boot=20)
    b = bs.replicate(_frame(), ["good"], n_boot=20)
    pd.testing.assert_frame_equal(a, b)


def test_wilson_interval_known_value():
    lo, hi = bs.rate_interval(10, 100)
    assert (round(lo, 4), round(hi, 4)) == (0.0552, 0.1744)


def test_precision_restated_at_a_lower_base_rate():
    y = np.r_[np.ones(10), np.zeros(90)]
    p = np.r_[np.ones(5), np.zeros(5), np.ones(5), np.zeros(85)]
    r = bs.precision_at_prevalence(y, p, prevalence=0.019)
    assert r["observed_precision"] == 0.5
    expected = 0.5 * 0.019 / (0.5 * 0.019 + (5 / 90) * 0.981)
    assert r["restated_precision"] == pytest.approx(expected)
    # At the sample's own base rate the restatement changes nothing.
    assert bs.precision_at_prevalence(y, p, prevalence=0.1)["restated_precision"] == pytest.approx(0.5)
