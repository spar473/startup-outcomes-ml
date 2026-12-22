"""Metrics and the walk-forward evaluation loop."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .bootstrap import weighted_metrics
from .features import features_as_of, view_before
from .features_extra import extra_features
from .ingest import Tables
from .labels import HORIZON_MONTHS, labels_at
from .models import LADDER
from .splits import Fold, refuse_sealed


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Point estimates for one test set. k in precision_at_k is the number of positives."""
    y = np.asarray(y)
    m = weighted_metrics(y, p, np.ones(len(y)))
    return {"n": int(len(y)), "positives": int(y.sum()), **{k: float(v[0]) for k, v in m.items()}}


def reliability(y, p, bins: int = 10) -> pd.DataFrame:
    """Mean predicted vs observed rate by predicted-probability decile."""
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), q=min(bins, len(df)), labels=False)
    return df.groupby("bin").agg(mean_predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))


def panel(tables: Tables, cutoffs, horizon_months: int = HORIZON_MONTHS, *,
          extras: bool = False, unseal: bool = False) -> pd.DataFrame:
    """Stack (company, cutoff) rows with features and labels. Refuses the sealed cutoff and anything
    later; only the final test passes `unseal=True`."""
    if not unseal:
        refuse_sealed(cutoffs)
    parts = []
    for t in cutoffs:
        X = features_as_of(tables, t)
        y = labels_at(tables, t, horizon_months)
        if extras:
            X = X.join(extra_features(view_before(tables, t), X.index))
        parts.append(X.join(y).assign(cutoff=pd.Timestamp(t)))
    return pd.concat(parts).reset_index()


def run_walk_forward(tables: Tables, folds: list[Fold], horizon_months: int = HORIZON_MONTHS):
    """Fit every ladder rung on each fold. Returns (per-fold metrics, test predictions)."""
    all_cutoffs = sorted({c for f in folds for c in (*f.train_cutoffs, f.test_cutoff)})
    data = panel(tables, all_cutoffs, horizon_months)
    feats = [c for c in data.columns if c not in ("company_id", "y", "cutoff")]
    rows, preds = [], []
    for fold in folds:
        train = data[data["cutoff"].isin(fold.train_cutoffs)]
        test = data[data["cutoff"] == fold.test_cutoff]
        if train["y"].nunique() < 2 or test.empty:
            continue
        for name, make in LADDER.items():
            model = make().fit(train[feats], train["y"])
            p = model.predict_proba(test[feats])[:, 1]
            rows.append({"test_cutoff": fold.test_cutoff.date().isoformat(), "model": name,
                         "n_train": len(train), **metrics(test["y"].to_numpy(), p)})
            preds.append(test[["company_id", "cutoff", "y"]].assign(model=name, p=p))
    return pd.DataFrame(rows), (pd.concat(preds) if preds else pd.DataFrame())
