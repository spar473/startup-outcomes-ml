import numpy as np
import pandas as pd
import pytest

from startup_outcomes import challengers as ch
from startup_outcomes.final import FINAL_CATEGORICAL, FINAL_NUMERIC, development_data
from startup_outcomes.splits import SEALED_CUTOFF


@pytest.fixture(scope="module")
def setup(tables):
    return development_data(tables)


class Spy:
    """Stands in for a model and keeps the index of every row it was given."""

    fitted, scored = [], []

    def __init__(self, numeric, categorical, seed=0, **params):
        self.seed = seed

    def fit(self, X, y):
        assert list(X) == [*FINAL_NUMERIC, *FINAL_CATEGORICAL]  # nothing else, above all not the label
        Spy.fitted.append(X.index)
        return self

    def predict_proba(self, X):
        assert list(X) == [*FINAL_NUMERIC, *FINAL_CATEGORICAL]
        Spy.scored.append(X.index)
        return np.full((len(X), 2), self.seed / 10)


def test_models_train_on_the_past_only_and_never_see_the_sealed_year(setup):
    folds, data = setup
    Spy.fitted, Spy.scored = [], []
    ch.predictions(data, folds, FINAL_NUMERIC, FINAL_CATEGORICAL, ["tabicl"], seeds=(1,),
                   makers={"tabicl": Spy})
    assert len(Spy.fitted) == len(folds)
    for fold, fitted, scored in zip(folds, Spy.fitted, Spy.scored, strict=True):
        assert set(data.loc[fitted, "cutoff"]) == set(fold.train_cutoffs)
        assert set(data.loc[scored, "cutoff"]) == {fold.test_cutoff}
        assert max(fold.train_cutoffs) + pd.DateOffset(months=24) <= fold.test_cutoff
        assert fold.test_cutoff < SEALED_CUTOFF


def test_the_first_seed_is_the_one_reported(setup):
    folds, data = setup
    preds, _, spread = ch.predictions(data, folds, FINAL_NUMERIC, FINAL_CATEGORICAL, ["tabicl"],
                                      seeds=(1, 2, 3), makers={"tabicl": Spy})
    assert (preds["tabicl"] == 0.1).all()
    assert spread["seed"].tolist() == [1, 2, 3]


def test_the_settings_are_those_in_the_plan():
    assert ch.SEARCH_SPACE == {"catboost": {"depth": [4, 6], "iterations": [300, 1000]}}
    assert len(ch.SEEDS) == 5 and ch.CHECKPOINT == "tabicl-classifier-v2-20260212.ckpt"


def test_real_data_needs_both_models_and_synthetic_data_needs_none(monkeypatch):
    monkeypatch.setattr(ch, "find_spec", lambda name: None)
    assert ch.available("synthetic") == []
    with pytest.raises(ImportError, match="catboost, tabicl"):
        ch.available("crunchbase2013")


def test_better_needs_an_interval_above_zero():
    rng = np.random.default_rng(0)
    n = 900
    y = rng.integers(0, 2, n)
    base = y + rng.normal(size=n)
    frame = pd.DataFrame({"company_id": range(n), "cutoff": pd.Timestamp("2008-12-31"), "y": y,
                          "logistic": base, "boosting": base, "catboost": base + rng.normal(size=n) * 0.01,
                          "tabicl": y + rng.normal(size=n) / 4})
    r = ch.compare(frame, ["catboost", "tabicl"], n_boot=200)
    assert not ch.clearly_better(r, "catboost")
    assert ch.clearly_better(r, "tabicl") and ch.clearly_better(r, "tabicl", "boosting")
    with pytest.raises(KeyError):
        ch.clearly_better(r, "a misspelled name")


def test_catboost_scores_every_test_row_and_is_tuned_only_with_an_inner_fold(setup):
    pytest.importorskip("catboost")
    folds, data = setup
    preds, chosen, spread = ch.predictions(data, folds, FINAL_NUMERIC, FINAL_CATEGORICAL, ["catboost"],
                                           **{**ch.QUICK, "seeds": (1, 2)})
    assert len(preds) == data["cutoff"].isin([f.test_cutoff for f in folds]).sum()
    assert preds["catboost"].between(0, 1).all()
    assert chosen["tuned"].tolist() == [False, False, True]
    assert len(spread) == 2


def test_catboost_tuning_never_reads_the_test_fold(setup):
    pytest.importorskip("catboost")
    folds, data = setup
    fold, noisy = folds[-1], data.copy()
    outside = ~noisy["cutoff"].isin(fold.train_cutoffs)
    noisy.loc[outside, "y"] = 1 - noisy.loc[outside, "y"]
    args = ("catboost", FINAL_NUMERIC, FINAL_CATEGORICAL)
    kw = {"make": ch.catboost, "space": {"depth": [2, 4], "iterations": [20]}}
    pd.testing.assert_frame_equal(ch.tune(data, fold, *args, **kw)[1], ch.tune(noisy, fold, *args, **kw)[1])


def test_tabicl_scores_a_row_the_same_whatever_else_is_in_the_test_set(setup):
    """Otherwise it would learn from the test year's companies. Runs only where the weights are on disk."""
    pytest.importorskip("tabicl")
    from huggingface_hub import try_to_load_from_cache

    if not isinstance(try_to_load_from_cache("jingang/TabICL", ch.CHECKPOINT), str):
        pytest.skip("TabICLv2 weights not downloaded")
    folds, data = setup
    feats = [*FINAL_NUMERIC, *FINAL_CATEGORICAL]
    train, test = ch.rows(data, folds[0].train_cutoffs), ch.rows(data, [folds[0].test_cutoff])
    m = ch.tabicl(FINAL_NUMERIC, FINAL_CATEGORICAL).fit(train[feats], train["y"])
    some = test.iloc[::7]
    together, alone = m.predict_proba(test[feats])[::7, 1], m.predict_proba(some[feats])[:, 1]
    assert np.abs(together - alone).max() < 0.005
