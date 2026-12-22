"""The naive replication: what a typical public notebook does with this data.

It is here on purpose, as the number to explain. It uses snapshot aggregates
(measured at the end of the data, so they include rounds raised after the
outcome), labels success from the final status, and splits rows at random.
Never use it as a model.
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .bootstrap import N_BOOT, intervals, rate_interval, replicate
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


# --- the range of choices found in public notebooks -------------------------------------------------

VARIANTS = {
    "all": "Acquired or IPO against every other funded company",
    "resolved": "Acquired or IPO against closed only (operating companies dropped)",
}


def naive_models() -> dict:
    fill = SimpleImputer(strategy="median")
    return {
        "logistic": make_pipeline(fill, StandardScaler(), LogisticRegression(max_iter=2000)),
        "random_forest": make_pipeline(fill, RandomForestClassifier(300, n_jobs=-1, random_state=SEED)),
        "boosting": HistGradientBoostingClassifier(random_state=SEED),
    }


def naive_predictions(tables: Tables, variant: str = "all", test_size: float = 0.2) -> pd.DataFrame:
    """Leaky test-set predictions of each naive model for one choice of who counts as a failure."""
    df = naive_frame(tables)
    if variant == "resolved":
        df = df[df["status"].isin(["acquired", "ipo", "closed"])]
    X, y = df[NAIVE_FEATURES].astype(float), df["y"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)
    out = pd.DataFrame({"company_id": df.loc[Xte.index, "company_id"], "y": yte, "cutoff": "random split"})
    for name, model in naive_models().items():
        out[name] = model.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    return out


def naive_table(tables: Tables, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Every variant and model with intervals. These are the numbers to explain, not results."""
    parts = []
    for variant in VARIANTS:
        preds = naive_predictions(tables, variant)
        models = list(naive_models())
        ci = intervals(replicate(preds, models, n_boot=n_boot))
        ci = ci[(ci["fold"] == "mean") & ci["metric"].isin(["roc_auc", "average_precision", "base_rate"])]
        accuracy = []
        for m in models:
            right = int(((preds[m] >= 0.5) == preds["y"]).sum())
            lo, hi = rate_interval(right, len(preds))
            accuracy.append({"model": m, "metric": "accuracy", "estimate": right / len(preds), "lo": lo,
                             "hi": hi})
        parts.append(pd.concat([ci, pd.DataFrame(accuracy)]).assign(variant=variant, n_test=len(preds)))
    return pd.concat(parts, ignore_index=True).drop(columns="fold")


def split_luck(tables: Tables, seeds: int = 10, test_size: float = 0.2) -> pd.Series:
    """ROC AUC of the leaky boosting model over different random 80/20 splits."""
    df = naive_frame(tables)
    X, y = df[NAIVE_FEATURES].astype(float), df["y"]
    out = []
    for seed in [SEED, *range(seeds - 1)]:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
        p = HistGradientBoostingClassifier(random_state=SEED).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        out.append(metrics(yte, p)["roc_auc"])
    return pd.Series(out, name="roc_auc").describe()[["min", "mean", "max"]]


__all__ = ["run_naive", "naive_frame", "naive_predictions", "naive_table", "split_luck",
           "NAIVE_FEATURES", "VARIANTS"]
