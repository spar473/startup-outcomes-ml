"""The record groups of notebook 13 must agree with the results they re-slice."""

import json

import pandas as pd
import pytest

from startup_outcomes import records
from startup_outcomes.analysis import GROUP_NAMES, record_group
from startup_outcomes.decompose import development_folds
from startup_outcomes.evaluate import panel
from startup_outcomes.ladder import ladder_predictions
from startup_outcomes.registry import REPO

RESULTS = REPO / "docs" / "results"


def _load(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def scored(tables):
    folds = development_folds(tables)
    cutoffs = sorted({c for f in folds for c in (*f.train_cutoffs, f.test_cutoff)})
    preds, _ = ladder_predictions(tables, panel(tables, cutoffs), folds, rungs=records.LEARNERS)
    preds = preds.join(record_group(tables, preds))
    return preds, records.record_scores(preds, n_boot=20)


def test_every_group_is_scored_for_both_learners_on_its_own_rows(scored):
    preds, r = scored
    s = r["scores"]
    assert set(s["model"]) == set(records.LEARNERS)
    n = s.drop_duplicates("group").set_index("group")["n"]
    assert n["everyone"] == len(preds) == n["added_later"] + n["on_file"]
    assert all(n[g] == preds[g].sum() for g in GROUP_NAMES)


def test_the_gap_is_the_group_minus_everyone(scored):
    _, r = scored
    auc = r["scores"].query("metric == 'roc_auc'").set_index(["group", "model"])["estimate"]
    for g in r["gaps"].itertuples():
        assert g.gap == pytest.approx(auc[g.group, g.model] - auc["everyone", g.model])


@pytest.mark.parametrize("part, source, key", [("development", "analysis", "records"),
                                               ("sealed", "sealed_test", "record_groups")])
def test_the_committed_re_slice_agrees_with_the_earlier_results(part, source, key):
    """Logistic regression was scored in these groups before: in notebook 6 and in the sealed run itself."""
    ours = pd.DataFrame(_load("record_groups")[part]["scores"]).query("model == 'logistic'")
    both = pd.DataFrame(_load(source)[key]).merge(ours, on=["group", "metric"], suffixes=("", "_ours"))
    assert len(both) == 9
    for c in ("estimate", "lo", "hi", "n", "positives"):
        assert both[f"{c}_ours"].to_numpy() == pytest.approx(both[c].to_numpy(), abs=1e-9)


@pytest.mark.parametrize("part, source", [("development", "ladder"), ("sealed", "sealed_test")])
def test_everyone_scores_as_in_the_run_that_made_the_predictions(part, source):
    """Both learners, boosting included."""
    before = pd.DataFrame(_load(source)["metrics"])
    before = before[before["fold"] == "mean"] if "fold" in before else before
    ours = pd.DataFrame(_load("record_groups")[part]["scores"]).query("group == 'everyone'")
    both = ours.merge(before, on=["model", "metric"], suffixes=("", "_before"))
    assert len(both) == len(records.LEARNERS) * len(records.SHOWN)
    for c in ("estimate", "lo", "hi"):
        assert both[c].to_numpy() == pytest.approx(both[f"{c}_before"].to_numpy(), abs=1e-9)


def test_the_scores_by_year_are_read_from_the_saved_results():
    y = pd.DataFrame(_load("record_groups")["by_year"])
    again = records.scores_by_year(_load("ladder"), _load("sealed_test"))
    pd.testing.assert_frame_equal(y, again)
    assert list(y.loc[y["sealed"], "year"].unique()) == ["2010"]
