"""What happens when companies that are still operating are left out.

`success923` holds only companies that were acquired or closed. A model trained and tested there looks
precise. The same model is then applied to every other funded company in `crunchbase2013`, which is
what an investor would face. The features are snapshot totals, so everything here is leaky as well:
this shows one flaw in isolation and is never a result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

from .bootstrap import N_BOOT
from .ingest import Tables
from .models import SEED

FEATURES = ["relationships", "funding_rounds", "funding_total_usd", "milestones"]
POPULATIONS = {
    "success923": "The 923-company file (acquired or closed)",
    "resolved": "Other companies with a known ending",
    "all_funded": "All other funded companies",
}


def success_frame(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.drop_duplicates("id")
    return pd.DataFrame({"company_id": df["id"].astype(str), "y": (df["status"] == "acquired").astype(int),
                         **{f: df[f].astype(float) for f in FEATURES}}).reset_index(drop=True)


def synthetic_success(tables: Tables, n: int = 200) -> pd.DataFrame:
    """A stand-in for the 923-company file, for tests: a sample of synthetic companies that ended."""
    df = tables.companies.merge(tables.snapshot, on="company_id")
    df = df[df["status"].isin(["acquired", "closed"])].rename(columns={"company_id": "id"})
    return df.sample(min(n, len(df)), random_state=SEED)


def _model():
    return HistGradientBoostingClassifier(random_state=SEED)


def survivorship(success: pd.DataFrame, tables: Tables, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Precision, accuracy and ROC AUC of one model on three populations, with 95% intervals.

    "Precision" is the share of companies the model calls a success (score of at least 0.5) that were
    acquired or went public by the end of the snapshot."""
    X, y = success[FEATURES], success["y"].to_numpy()
    own = np.zeros(len(success))
    for train, test in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        own[test] = _model().fit(X.iloc[train], y[train]).predict_proba(X.iloc[test])[:, 1]
    rest = tables.companies.merge(tables.snapshot, on="company_id")
    rest = rest[(rest["funding_rounds"].fillna(0) > 0) & ~rest["company_id"].isin(success["company_id"])]
    p = _model().fit(X, y).predict_proba(rest[FEATURES].astype(float))[:, 1]
    won = rest["status"].isin(["acquired", "ipo"]).to_numpy().astype(int)
    ended = rest["status"].isin(["acquired", "ipo", "closed"]).to_numpy()
    sets = {"success923": (y, own), "resolved": (won[ended], p[ended]), "all_funded": (won, p)}

    rng = np.random.default_rng(SEED)
    rows = []
    for name, (yy, pp) in sets.items():
        stats = [_scores(yy, pp)]
        for _ in range(n_boot):
            i = rng.integers(0, len(yy), len(yy))
            stats.append(_scores(yy[i], pp[i]))
        s = pd.DataFrame(stats)
        for metric in s.columns:
            lo, hi = s[metric].iloc[1:].quantile([0.025, 0.975])
            rows.append({"population": name, "n": len(yy), "metric": metric,
                         "estimate": s[metric].iloc[0], "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def _scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    called = p >= 0.5
    order = pd.Series(p).rank().to_numpy()
    pos, neg = y.sum(), len(y) - y.sum()
    return {"base_rate": y.mean(), "precision": y[called].mean(), "accuracy": (called == y).mean(),
            "roc_auc": (order[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)}
