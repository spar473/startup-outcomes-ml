"""The follow-up checks reuse the study's label and data; these tests tie them to it."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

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


def test_outcome_table_judges_each_half_on_its_own_events(tables, dev):
    folds, data, preds = dev
    r = followup.by_outcome(tables, data, folds, preds, FINAL_NUMERIC, FINAL_CATEGORICAL, n_boot=5)
    t = r["scores"].query("metric == 'roc_auc'").set_index(["outcome", "model"])["estimate"]
    d = preds.join(followup.split_outcomes(tables, preds))
    for y, name in followup.OUTCOMES.items():
        by_year = [roc_auc_score(g[y], g["logistic"]) for _, g in d.groupby("cutoff")]
        assert t[name, "logistic"] == pytest.approx(np.mean(by_year))
    lead = r["lead"].query("metric == 'roc_auc'").set_index(["outcome", "model"])["estimate"]
    gap = t["New round", "logistic"] - t["New round", "Sort by total raised"]
    assert lead["New round", "logistic"] == pytest.approx(gap)


def test_exit_model_is_trained_on_exits(tables, dev, monkeypatch):
    folds, data, preds = dev
    seen = []
    real = followup.ladder_predictions
    monkeypatch.setattr(followup, "ladder_predictions",
                        lambda t, d, *a, **k: seen.append(d) or real(t, d, *a, **k))
    followup.by_outcome(tables, data, folds, preds, FINAL_NUMERIC, FINAL_CATEGORICAL, n_boot=5)
    assert (seen[0]["y"] == followup.split_outcomes(tables, data)["y_exit"]).all()


@pytest.mark.parametrize("rule", followup.RULES)
def test_rules_point_the_way_their_name_says(dev, rule):
    _, data, preds = dev
    column = followup.RULES[rule][0]
    d = followup.add_rules(data, preds)
    top = d.loc[d[rule].idxmax(), column]
    assert top == (d[column].min() if "recent" in rule else d[column].max())


def test_learning_curve_draws_whole_companies(dev, monkeypatch):
    folds, data, _ = dev
    fold, drawn = folds[-1], []

    class Spy:
        def fit(self, X, y):
            drawn.append(X.index)
            return self

        def predict_proba(self, X):
            return np.linspace(0, 1, 2 * len(X)).reshape(-1, 2)

    monkeypatch.setattr(followup, "MAKERS", {"logistic": lambda *a: Spy(), "boosting": lambda *a: Spy()})
    followup.learning_curve(data, fold, FINAL_NUMERIC, FINAL_CATEGORICAL, sizes=(300,), repeats=1)
    train = followup.rows(data, fold.train_cutoffs)
    part = train.loc[drawn[0], "company_id"]
    whole = train["company_id"].value_counts()
    here = part.value_counts()
    cut = (here < whole.reindex(here.index)).sum()
    assert len(part) == 300
    assert cut <= 1  # only the last company may be cut off by the row limit


def test_sealed_extras_only_describe_what_was_saved(tables, monkeypatch):
    from startup_outcomes import sealed

    saved, _ = sealed.predict(tables, sealed.sealed_fold(tables))
    for name in ("logistic", "boosting"):
        monkeypatch.setitem(followup.MAKERS, name, lambda *a, **k: pytest.fail("a model was fitted"))
    t = followup.sealed_extras(tables, saved, n_boot=5)
    everyone = t[(t["companies"] == "Everyone") & (t["metric"] == "roc_auc")].set_index("model")["estimate"]
    assert everyone["logistic"] == pytest.approx(roc_auc_score(saved["y"], saved["logistic"]))
    assert t.groupby("companies")["n"].first()["Everyone"] == len(saved)

    gone = set(saved["company_id"].iloc[::5])
    c = tables.companies.assign(category=lambda x: x["category"].mask(x["company_id"].isin(gone), "unknown"))
    t = followup.sealed_extras(replace(tables, companies=c), saved, n_boot=5)
    n = t.groupby("companies")["n"].first()
    assert n["Sector or country blank"] == len(gone)
    assert n["Sector and country filled in"] == len(saved) - len(gone)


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
