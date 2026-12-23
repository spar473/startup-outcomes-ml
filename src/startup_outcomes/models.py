"""The model ladder. Each rung must beat the one below it on walk-forward folds
before it is worth keeping."""

from __future__ import annotations

import inspect

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

SEED = 20261222


BOOSTING_DEFAULTS = {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 15,
                     "l2_regularization": 1.0,
                     # The automatic rule switches on above 10,000 rows and then holds out random rows,
                     # so folds would be trained differently and one company could sit on both sides.
                     "early_stopping": False}


class BaseRate(ClassifierMixin, BaseEstimator):
    """Predicts the training positive rate for everyone. The floor every model must beat."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.rate_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        p = np.full(len(X), self.rate_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _onehot() -> OneHotEncoder:
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False)


def regularisation(C: float) -> dict[str, float]:
    """The same penalty under either name: `C` up to scikit-learn 1.9, `alpha` = 1/C from 1.10 on.

    `C` is deprecated in 1.10 and removed in 1.14. Reading the signature avoids parsing versions."""
    return {"alpha": 1 / C} if "alpha" in inspect.signature(LogisticRegression).parameters else {"C": C}


def logistic(numeric=NUMERIC_FEATURES, categorical=CATEGORICAL_FEATURES, C: float = 1.0) -> Pipeline:
    pre = ColumnTransformer(
        [
            (
                "num",
                make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
                list(numeric),
            ),
            ("cat", _onehot(), list(categorical)),
        ]
    )
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, **regularisation(C)))])


def boosting(numeric=NUMERIC_FEATURES, categorical=CATEGORICAL_FEATURES, **params) -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", "passthrough", list(numeric)),  # NaN handled natively
            ("cat", _onehot(), list(categorical)),
        ]
    )
    clf = HistGradientBoostingClassifier(**{**BOOSTING_DEFAULTS, **params}, random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


LADDER = {"base_rate": BaseRate, "logistic": logistic, "boosting": boosting}
