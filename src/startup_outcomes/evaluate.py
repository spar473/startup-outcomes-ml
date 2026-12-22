"""Metrics and the walk-forward evaluation loop."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .features import features_as_of
from .ingest import Tables
from .labels import HORIZON_MONTHS, labels_at
from .models import LADDER
from .splits import Fold


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y)
    p = np.asarray(p)
    n_pos = int(y.sum())
    out = {"n": int(len(y)), "positives": n_pos, "base_rate": float(y.mean())}
    if 0 < n_pos < len(y):
        out["roc_auc"] = float(roc_auc_score(y, p))
        out["average_precision"] = float(average_precision_score(y, p))
        # Precision among the top-k scored, where k = number of positives (R-precision).
        top = np.argsort(-p, kind="stable")[:n_pos]
        out["precision_at_k"] = float(y[top].mean())
        decile = np.argsort(-p, kind="stable")[: max(1, len(y) // 10)]
        out["top_decile_lift"] = float(y[decile].mean() / y.mean())
    else:
        out.update(roc_auc=np.nan, average_precision=np.nan, precision_at_k=np.nan,
                   top_decile_lift=np.nan)
    out["brier"] = float(brier_score_loss(y, p))
    return out


def reliability(y, p, bins: int = 10) -> pd.DataFrame:
    """Mean predicted vs observed rate by predicted-probability decile."""
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), q=min(bins, len(df)), labels=False)
    return df.groupby("bin").agg(mean_predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))


def panel(tables: Tables, cutoffs, horizon_months: int = HORIZON_MONTHS) -> pd.DataFrame:
    """Stack (company, cutoff) rows with features and labels."""
    parts = []
    for t in cutoffs:
        X = features_as_of(tables, t)
        y = labels_at(tables, t, horizon_months)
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
