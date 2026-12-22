"""The naive replication: what a typical public notebook does with this data.

It is here on purpose, as the number to explain. It uses snapshot aggregates
(measured at the end of the data, so they include rounds raised after the
outcome), labels success from the final status, and splits rows at random.
Never use it as a model.
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

from .evaluate import metrics
from .ingest import Tables
from .models import SEED

NAIVE_FEATURES = ["funding_rounds", "funding_total_usd", "milestones", "relationships", "age_years"]


def naive_frame(tables: Tables) -> pd.DataFrame:
    df = tables.companies.merge(tables.snapshot, on="company_id")
    df = df[df["funding_rounds"].fillna(0) > 0].copy()
    df["age_years"] = (tables.data_end - df["founded_at"]).dt.days / 365.25
    df["y"] = df["status"].isin(["acquired", "ipo"]).astype(int)
    return df


def run_naive(tables: Tables, test_size: float = 0.2) -> dict[str, float]:
    df = naive_frame(tables)
    X = df[NAIVE_FEATURES].astype(float)
    y = df["y"].to_numpy()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)
    model = HistGradientBoostingClassifier(random_state=SEED).fit(Xtr, ytr)
    return metrics(yte, model.predict_proba(Xte)[:, 1]) | {"split": "random", "label": "final status"}


__all__ = ["run_naive", "naive_frame", "NAIVE_FEATURES"]
