"""Isotonic calibration that uses training data only.

The calibrator is fitted on the last training cutoff alone, the year closest to the test year. Its
input is out-of-fold: each company in that year is scored by a model trained on other companies, so
the calibrator never sees a score from a model that has seen the same company's outcome.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

from .bootstrap import rate_interval
from .ladder import MAKERS, rows, tune
from .models import SEED
from .splits import Fold


def fit_calibrator(data: pd.DataFrame, fold: Fold, name: str, numeric, categorical,
                   params: dict) -> IsotonicRegression:
    train = rows(data, fold.train_cutoffs).reset_index(drop=True)
    feats, last = [*numeric, *categorical], max(fold.train_cutoffs)
    p = pd.Series(np.nan, index=train.index)
    for a, b in GroupKFold(5, shuffle=True, random_state=SEED).split(train, groups=train["company_id"]):
        b = b[(train["cutoff"].iloc[b] == last).to_numpy()]
        m = MAKERS[name](numeric, categorical, **params).fit(train[feats].iloc[a], train["y"].iloc[a])
        p.iloc[b] = m.predict_proba(train[feats].iloc[b])[:, 1]
    use = p.notna()
    return IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p[use], train.loc[use, "y"])


def calibrated_predictions(data: pd.DataFrame, folds: list[Fold], name: str, numeric,
                           categorical) -> pd.DataFrame:
    """Raw and calibrated out-of-time probabilities for one model."""
    numeric, categorical = list(numeric), list(categorical)
    feats, out = [*numeric, *categorical], []
    for fold in folds:
        params, _ = tune(data, fold, name, numeric, categorical)
        train, test = rows(data, fold.train_cutoffs), rows(data, [fold.test_cutoff])
        raw = MAKERS[name](numeric, categorical, **params).fit(train[feats], train["y"]) \
            .predict_proba(test[feats])[:, 1]
        iso = fit_calibrator(data, fold, name, numeric, categorical, params)
        out.append(test[["company_id", "cutoff", "y"]].assign(raw=raw, calibrated=iso.predict(raw)))
    return pd.concat(out, ignore_index=True)


def reliability_table(y, p, bins: int = 10) -> pd.DataFrame:
    """Mean predicted against observed rate in equal-count bins, with a Wilson interval.

    Tied scores stay together, so a calibrated model may fill fewer than `bins` bins."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df["p"], bins, labels=False, duplicates="drop")
    g = df.groupby("bin")
    out = g.agg(predicted=("p", "mean"), observed=("y", "mean"), positives=("y", "sum"), n=("y", "size"))
    ci = [rate_interval(int(a), int(b)) for a, b in zip(out["positives"], out["n"], strict=True)]
    return out.assign(lo=[c[0] for c in ci], hi=[c[1] for c in ci]).reset_index(drop=True)


def calibration_error(y, p, bins: int = 10) -> float:
    """Average gap between predicted and observed rates, weighted by bin size."""
    t = reliability_table(y, p, bins)
    return float((t["n"] * (t["predicted"] - t["observed"]).abs()).sum() / t["n"].sum())
