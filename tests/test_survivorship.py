import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from startup_outcomes import survivorship as sv


def test_rank_auc_matches_scikit_learn():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 2, 300), np.round(rng.random(300), 1)
    assert sv._scores(y, p)["roc_auc"] == pytest.approx(roc_auc_score(y, p))


def test_populations_do_not_overlap_and_base_rate_falls(tables):
    success = sv.success_frame(sv.synthetic_success(tables, 60))
    out = sv.survivorship(success, tables, n_boot=20).set_index(["population", "metric"])
    n = {p: int(out.loc[(p, "base_rate"), "n"]) for p in sv.POPULATIONS}
    funded = int((tables.snapshot["funding_rounds"] > 0).sum())
    assert n["success923"] + n["all_funded"] == funded
    assert n["resolved"] < n["all_funded"]
    assert out.loc[("all_funded", "base_rate"), "estimate"] < out.loc[("resolved", "base_rate"), "estimate"]
