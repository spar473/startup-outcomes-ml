import numpy as np
import pandas as pd
import pytest

from startup_outcomes import decompose as dc
from startup_outcomes.naive import naive_table


@pytest.fixture(scope="module")
def result(tables):
    return dc.decompose(tables, n_boot=30)


def test_every_step_after_the_replication_uses_the_same_rows(tables):
    folds = dc.development_folds(tables)
    data = dc.leaky_panel(tables, folds)
    test = data["cutoff"].isin([f.test_cutoff for f in folds])
    for _, cell in dc.PATH:
        assert dc.cell_predictions(data, folds, cell)[test].notna().all()


def test_sealed_cutoff_never_enters_the_panel(tables):
    folds = dc.development_folds(tables)
    data = dc.leaky_panel(tables, folds)
    assert data["cutoff"].max() == max(f.test_cutoff for f in folds)
    assert data["cutoff"].max() < pd.Timestamp("2010-12-31")


def test_company_split_keeps_companies_apart():
    """A label that is constant per company and pure noise: only a split that puts the same company
    on both sides can 'predict' it."""
    rng = np.random.default_rng(0)
    n = 400
    data = pd.DataFrame({"company_id": np.repeat(np.arange(n), 3),
                         "cutoff": np.tile(pd.to_datetime(["2005-12-31", "2007-12-31", "2009-12-31"]), n)})
    for c in dc.NUMERIC_FEATURES:
        data[c] = np.repeat(rng.normal(size=n), 3)
    for c in dc.CATEGORICAL_FEATURES:
        data[c] = "x"
    data["y"] = np.repeat(rng.integers(0, 2, n), 3)

    def auc(split):
        p = dc.cell_predictions(data, [], dc.Cell("as_of_cutoff", "window", split))
        return dc.replicate(data.assign(p=p), ["p"], n_boot=0).query("metric == 'roc_auc' and fold == 'mean'")

    assert auc("random_rows")["value"].iloc[0] > 0.8
    # One-sided: pooled out-of-fold scores on pure noise sit a little below 0.5, because a fold with
    # more positives is scored by a model trained on fewer.
    assert auc("by_company")["value"].iloc[0] < 0.55


def test_size_control_trains_on_as_many_rows_as_walk_forward(tables, monkeypatch):
    folds = dc.development_folds(tables)
    data = dc.leaky_panel(tables, folds)
    sizes = []

    class Spy:
        def fit(self, X, y):
            sizes.append(len(X))
            return self

        def predict_proba(self, X):
            return np.zeros((len(X), 2))

    monkeypatch.setitem(dc.LEARNERS, "boosting", lambda *a, **k: Spy())
    dc.cell_predictions(data, folds, dc.Cell("as_of_cutoff", "window", dc.SAME_SIZE))
    walk = [int(data["cutoff"].isin(f.train_cutoffs).sum()) for f in folds]
    assert sizes == [n for n in walk for _ in range(5)]


def test_shapley_shares_add_up_to_the_total_drop():
    v = {frozenset(): 0.9, frozenset("a"): 0.7, frozenset("b"): 0.8, frozenset("ab"): 0.6}
    s = dc.shapley(v, ("a", "b"))
    assert s["a"] + s["b"] == pytest.approx(0.3)
    assert s["a"] == pytest.approx(0.2)


def test_decomposition_output(result):
    path = result["path"].query("learner == 'boosting'")
    assert path["order"].nunique() == 6
    auc = path[path["metric"] == "roc_auc"].set_index("order")
    assert (auc["lo"] <= auc["estimate"]).all() and (auc["estimate"] <= auc["hi"]).all()
    total = auc.loc[1, "estimate"] - auc.loc[5, "estimate"]
    shares = result["shapley"].query("learner == 'boosting'")
    assert shares["estimate"].sum() == pytest.approx(total)
    lost = result["skill_lost"].set_index("from")["estimate"]
    assert lost["boosting, leaky, same rows"] == pytest.approx(total / (auc.loc[1, "estimate"] - 0.5))


def test_same_question_path_keeps_the_label_and_ends_where_the_main_path_ends(result):
    assert {c.label for _, c in dc.SAME_QUESTION} == {"window"}
    assert not any("label" in name for name, _ in dc.SAME_QUESTION)
    q = result["same_question"].query("learner == 'boosting' and metric == 'roc_auc'").set_index("order")
    main = result["path"].query("learner == 'boosting' and metric == 'roc_auc'").set_index("order")
    assert q.loc[3, "estimate"] == main.loc[5, "estimate"]
    lost = result["skill_lost"].drop_duplicates("from").set_index("from")["estimate"]
    first, last = q.loc[0, "estimate"], q.loc[3, "estimate"]
    share = (first - last) / (first - 0.5)
    assert lost["boosting, leaky, same rows and 24-month label"] == pytest.approx(share)


def test_controls_split_the_last_step_exactly(result):
    c = result["controls"].query("learner == 'boosting'").set_index("difference")["estimate"]
    auc = result["path"].query("learner == 'boosting' and metric == 'roc_auc'").set_index("order")["estimate"]
    parts = c[[k for k in c.index if k.startswith("Walk-forward step")]]
    assert parts.sum() == pytest.approx(auc[4] - auc[5])


def test_new_company_check_shares_no_company_with_the_test_year(tables, monkeypatch):
    folds = dc.development_folds(tables)
    data = dc.leaky_panel(tables, folds)
    seen = []

    class Spy:
        def fit(self, X, y):
            seen.append(set(data.loc[X.index, "company_id"]))
            return self

        def predict_proba(self, X):
            assert not seen[-1] & set(data.loc[X.index, "company_id"])
            return np.zeros((len(X), 2))

    monkeypatch.setitem(dc.LEARNERS, "boosting", lambda *a, **k: Spy())
    dc.cell_predictions(data, folds, dc.Cell("as_of_cutoff", "window", dc.NEW_COMPANIES))
    assert len(seen) == 5 * len(folds)
    # Training must still hold companies that are alive in the test year, not only those that left.
    alive = set(data.loc[data["cutoff"] == folds[0].test_cutoff, "company_id"])
    assert len(alive & set().union(*seen[:5])) > 0.5 * len(alive)


def test_naive_table_covers_both_definitions_of_failure(tables):
    t = naive_table(tables, n_boot=10)
    assert set(t["variant"]) == {"all", "resolved"}
    assert set(t["model"]) == {"logistic", "random_forest", "boosting"}


def test_share_lost_on_the_recipes_label_keeps_that_label_at_both_ends(result):
    grid = result["grid"].query("metric == 'roc_auc'").set_index("cell")["estimate"]
    lost = result["skill_lost"].drop_duplicates("from").set_index("from")["estimate"]
    for m in dc.LEARNERS:
        leaky = grid[f"snapshot|final_status|random_rows|{m}"]
        honest = grid[f"as_of_cutoff|final_status|walk_forward|{m}"]
        share = lost[f"{m}, leaky, same rows and final-status label"]
        assert abs(share - (leaky - honest) / (leaky - 0.5)) < 1e-9
