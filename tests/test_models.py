import warnings

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from startup_outcomes import models
from startup_outcomes.models import logistic, regularisation


@pytest.mark.parametrize("C", [0.01, 0.1, 1.0])  # the whole search space of the ladder
def test_the_renamed_penalty_gives_the_same_coefficients_as_plain_c(C):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 5))
    y = (X[:, 0] + rng.normal(size=400) > 0).astype(int)
    ours = LogisticRegression(max_iter=2000, **regularisation(C)).fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # plain C is deprecated from 1.10 on
        plain = LogisticRegression(max_iter=2000, C=C).fit(X, y)
    np.testing.assert_array_equal(ours.coef_, plain.coef_)
    np.testing.assert_array_equal(ours.intercept_, plain.intercept_)


def test_the_new_name_is_used_where_it_exists_and_only_there(monkeypatch):
    """Both branches, whichever version is installed: `alpha` is 1/C, from scikit-learn 1.10 on."""
    class New:
        def __init__(self, *, alpha=1.0, C="deprecated"): ...

    class Old:
        def __init__(self, *, C=1.0): ...

    monkeypatch.setattr(models, "LogisticRegression", New)
    assert models.regularisation(0.1) == {"alpha": pytest.approx(10.0)}
    monkeypatch.setattr(models, "LogisticRegression", Old)
    assert models.regularisation(0.1) == {"C": 0.1}


def test_the_logistic_rung_uses_the_penalty_it_was_given():
    clf = logistic(C=0.1).named_steps["clf"]
    assert {k: getattr(clf, k) for k in regularisation(0.1)} == regularisation(0.1)
