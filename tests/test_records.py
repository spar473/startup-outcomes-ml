"""The record groups of notebook 13 must agree with the results they re-slice, and must not touch a model."""

import pytest

from startup_outcomes import records
from startup_outcomes.analysis import GROUP_NAMES, record_group
from startup_outcomes.decompose import development_folds
from startup_outcomes.evaluate import panel
from startup_outcomes.ladder import ladder_predictions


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
