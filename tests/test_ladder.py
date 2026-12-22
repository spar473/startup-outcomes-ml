import numpy as np
import pandas as pd
import pytest

from startup_outcomes import ladder as ld
from startup_outcomes.decompose import development_folds
from startup_outcomes.evaluate import panel
from startup_outcomes.splits import Fold


@pytest.fixture(scope="module")
def setup(tables):
    folds = development_folds(tables)
    cutoffs = sorted({c for f in folds for c in (*f.train_cutoffs, f.test_cutoff)})
    return folds, panel(tables, cutoffs)


@pytest.fixture(scope="module")
def predictions(tables, setup):
    folds, data = setup
    return ld.ladder_predictions(tables, data, folds)


def test_tuning_never_reads_the_test_fold(setup):
    """Scrambling the test cutoff and everything after the training cutoffs changes no choice."""
    folds, data = setup
    fold = folds[-1]
    noisy = data.copy()
    outside = ~noisy["cutoff"].isin(fold.train_cutoffs)
    noisy.loc[outside, "y"] = 1 - noisy.loc[outside, "y"]
    noisy.loc[outside, ld.NUMERIC_FEATURES] = 0.0
    args = ("logistic", ld.NUMERIC_FEATURES, ld.CATEGORICAL_FEATURES)
    a, ta = ld.tune(data, fold, *args)
    b, tb = ld.tune(noisy, fold, *args)
    assert a == b
    pd.testing.assert_frame_equal(ta, tb)
    assert len(ta) == 3


def test_tuning_falls_back_to_defaults_without_an_inner_fold(setup):
    folds, data = setup
    params, table = ld.tune(data, folds[0], "boosting", ld.NUMERIC_FEATURES, ld.CATEGORICAL_FEATURES)
    assert params == {} and table.empty


def test_every_rung_predicts_a_probability_for_every_test_row(setup, predictions):
    folds, data = setup
    preds, chosen = predictions
    assert len(preds) == data["cutoff"].isin([f.test_cutoff for f in folds]).sum()
    assert preds[ld.RUNGS].notna().all().all()
    assert ((preds[ld.RUNGS] >= 0) & (preds[ld.RUNGS] <= 1)).all().all()
    assert chosen["tuned"].any() and not chosen["tuned"].all()


def test_hazard_rows_agree_with_the_24_month_label(tables, setup):
    folds, data = setup
    t = folds[0].train_cutoffs[0]
    h = ld.hazard_rows(tables, data, [t])
    per_company = h.groupby("company_id")["event"].agg(["sum", "size"])
    y = ld.rows(data, [t]).set_index("company_id")["y"]
    assert (per_company["sum"] <= 1).all() and per_company["size"].max() == 4
    # Same positives, except where a closure was recorded before the event.
    agree = (per_company["sum"].reindex(y.index) == y).mean()
    assert agree > 0.99


def test_hazard_training_does_not_depend_on_events_after_the_window(tables, setup):
    folds, data = setup
    fold = folds[0]
    end = fold.test_cutoff
    cut = type(tables)(**{**tables.__dict__, "rounds": tables.rounds[tables.rounds["date"] < end],
                          "acquisitions": tables.acquisitions[tables.acquisitions["date"] < end],
                          "ipos": tables.ipos[tables.ipos["date"] < end]})
    a = ld.hazard_rows(tables, data, fold.train_cutoffs)
    b = ld.hazard_rows(cut, data, fold.train_cutoffs)
    pd.testing.assert_series_equal(a["event"], b["event"])


def test_choice_needs_a_clear_win():
    rng = np.random.default_rng(0)
    n = 600
    y = rng.integers(0, 2, n)
    base = y + rng.normal(size=n)
    frame = pd.DataFrame({"company_id": range(n), "cutoff": 1, "y": y, "logistic": base,
                          "boosting": base + rng.normal(size=n) * 0.01, "hazard": y + rng.normal(size=n) / 4})
    assert ld.choose(frame, ("logistic", "boosting"), n_boot=200) == "logistic"
    assert ld.choose(frame, n_boot=200) == "hazard"


def test_rows_picks_only_the_named_cutoffs(setup):
    folds, data = setup
    f: Fold = folds[0]
    assert set(ld.rows(data, [f.test_cutoff])["cutoff"]) == {f.test_cutoff}


def test_feature_trials_judge_every_group_for_both_learners(tables, setup):
    folds, _ = setup
    cutoffs = sorted({c for f in folds for c in (*f.train_cutoffs, f.test_cutoff)})
    t = ld.feature_trials(panel(tables, cutoffs, extras=True), folds, n_boot=10)
    assert len(t) == 2 * len(ld.CANDIDATES)
    assert (t["keep"] == (t["lo"] > 0)).all()
