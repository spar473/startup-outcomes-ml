"""The follow-up checks reuse the study's label and data; these tests tie them to it."""

import numpy as np
import pandas as pd
import pytest

from startup_outcomes import followup
from startup_outcomes.final import FINAL_CATEGORICAL, FINAL_NUMERIC, development_data
from startup_outcomes.ladder import ladder_predictions


@pytest.fixture(scope="module")
def dev(tables):
    folds, data = development_data(tables)
    preds, _ = ladder_predictions(tables, data, folds, numeric=FINAL_NUMERIC, categorical=FINAL_CATEGORICAL,
                                  rungs=("logistic", "boosting"))
    return folds, data, preds


def test_the_two_halves_make_up_the_label(tables, dev):
    _, data, _ = dev
    halves = followup.split_outcomes(tables, data)
    assert ((halves["y_round"] | halves["y_exit"]) == data["y"]).all()
    assert 0 < halves["y_exit"].sum() < halves["y_round"].sum()


def test_rules_read_one_known_column_and_missing_ranks_in_the_middle(dev):
    _, data, preds = dev
    blank = data.assign(log_total_raised=data["log_total_raised"].where(np.arange(len(data)) % 4 > 0))
    d = followup.add_rules(blank, preds)
    raw = d.pop("log_total_raised")
    score = d["Sort by total raised"]
    assert (score[raw.notna()] == raw[raw.notna()]).all()
    middle = raw.groupby(d["cutoff"]).transform("median")
    assert (score[raw.isna()] == middle[raw.isna()]).all()
    assert (d["Sort by most recent round"] == -d["months_since_last_round"]).all()


def test_learning_curve_grows_by_company_and_ends_with_everything(dev):
    folds, data, _ = dev
    fold = folds[-1]
    c = followup.learning_curve(data, fold, FINAL_NUMERIC, FINAL_CATEGORICAL, sizes=(300,), repeats=2)
    full = int(data["cutoff"].isin(fold.train_cutoffs).sum())
    assert sorted(c["rows"].unique()) == [300, full]
    s = followup.curve_summary(c).set_index(["rows", "model"])["estimate"]
    gap = s[full, "boosting"] - s[full, "logistic"]
    assert s[full, "boosting minus logistic"] == pytest.approx(gap)


def test_outcome_table_covers_each_half(tables, dev):
    folds, data, preds = dev
    t = followup.by_outcome(tables, data, folds, preds, FINAL_NUMERIC, FINAL_CATEGORICAL, n_boot=5)
    assert set(t["outcome"]) == set(followup.OUTCOMES.values())
    assert isinstance(t, pd.DataFrame)
    assert "trained_on_exits" in set(t.loc[t["outcome"] == "Acquired or listed", "model"])


def test_sealed_extras_only_describe_what_was_saved(tables, monkeypatch):
    from startup_outcomes import sealed

    saved, _ = sealed.predict(tables, sealed.sealed_fold(tables))
    for name in ("logistic", "boosting"):
        monkeypatch.setitem(followup.MAKERS, name, lambda *a, **k: pytest.fail("a model was fitted"))
    t = followup.sealed_extras(tables, saved, n_boot=5)
    everyone = t[(t["companies"] == "Everyone") & (t["metric"] == "roc_auc")].set_index("model")["estimate"]
    from sklearn.metrics import roc_auc_score
    assert everyone["logistic"] == pytest.approx(roc_auc_score(saved["y"], saved["logistic"]))
    assert t.groupby("companies")["n"].first()["Everyone"] == len(saved)


def test_midyear_check_stays_in_development_and_uses_dated_features(tables):
    from startup_outcomes import decompose
    from startup_outcomes.splits import SEALED_CUTOFF

    r = followup.midyear(tables, n_boot=5)
    assert r["cutoffs"] == ["2007-06-30", "2008-06-30", "2009-06-30"]
    assert max(pd.Timestamp(c) for c in r["cutoffs"]) < SEALED_CUTOFF
    assert set(r["skill_lost"]["learner"]) == set(decompose.LEARNERS)
    auc = r["scores"].query("metric == 'roc_auc'").set_index("model")["estimate"]
    lost = r["skill_lost"].set_index("learner")["estimate"]
    first, last = auc["logistic, leaky"], auc["logistic, honest"]
    assert lost["logistic"] == pytest.approx((first - last) / (first - 0.5))
