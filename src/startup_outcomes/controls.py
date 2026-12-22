"""Two negative controls on the real data. If the pipeline is honest, both must come out empty-handed.

Rewind: without everything dated on or after the cutoff, the features must be exactly the same.
Shuffled labels: with nothing to learn, the walk-forward score must fall to chance.
Neither can see hindsight in fields without a date (sector, country, region) or events typed in later.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .features import features_as_of, features_from_view, view_before
from .features_extra import extra_features
from .ingest import Tables
from .ladder import MAKERS, rows
from .models import SEED
from .splits import Fold


def rewind(tables: Tables, t) -> Tables:
    """The tables as if the data had ended just before t. Final status and snapshot totals are wiped."""
    t = pd.Timestamp(t)
    past = {k: getattr(tables, k)[getattr(tables, k)["date"] < t] for k in ("rounds", "acquisitions", "ipos")}
    c = tables.companies
    dates = {k: c[k].where(c[k] < t) for k in ("founded_at", "closed_at")}
    return replace(tables, **past, companies=c.assign(status="unknown", **dates),
                   investments=tables.investments[tables.investments["round_id"].isin(past["rounds"]["round_id"])],
                   snapshot=tables.snapshot.iloc[:0], data_end=t)


def _features(tables: Tables, t) -> pd.DataFrame:
    X = features_as_of(tables, t)
    return X.join(extra_features(view_before(tables, t), X.index))


def _differs(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    return ~((a == b) | (a.isna() & b.isna()))


def rewind_check(tables: Tables, cutoffs) -> pd.DataFrame:
    """Per cutoff: feature values that change when the future is deleted (must be 0). For contrast, the share
    of companies whose base features change when measured at the end of the data instead."""
    out = []
    for t in cutoffs:
        full, cut = _features(tables, t), _features(rewind(tables, t), t)
        base = features_as_of(tables, t)
        end = features_from_view(view_before(tables, tables.data_end + pd.Timedelta(days=1)), base.index)
        timeless = [c for c in base if not c.startswith(("months_since", "age"))]  # these move with the clock
        out.append({"cutoff": str(pd.Timestamp(t).date()), "companies": len(full), "features": full.shape[1],
                    "same_companies": full.index.equals(cut.index) and list(full) == list(cut),
                    "values_changed": int(_differs(full, cut.reindex_like(full)).to_numpy().sum()),
                    "companies_changed_at_the_end": float(_differs(base, end)[timeless].any(axis=1).mean())})
    return pd.DataFrame(out)


def shuffled_labels(data: pd.DataFrame, folds: list[Fold], numeric, categorical, repeats: int = 20,
                    seed: int = SEED) -> pd.DataFrame:
    """Walk-forward ROC AUC (mean of the test years) after training on labels shuffled inside each year."""
    rng, feats, out = np.random.default_rng(seed), [*numeric, *categorical], []
    for repeat in range(repeats):
        scores = {m: [] for m in MAKERS}
        for f in folds:
            train, test = rows(data, f.train_cutoffs), rows(data, [f.test_cutoff])
            y = train.groupby("cutoff")["y"].transform(lambda s: rng.permutation(s.to_numpy()))
            for m, make in MAKERS.items():
                p = make(numeric, categorical).fit(train[feats], y).predict_proba(test[feats])[:, 1]
                scores[m].append(roc_auc_score(test["y"], p))
        out += [{"model": m, "repeat": repeat, "roc_auc": float(np.mean(v))} for m, v in scores.items()]
    g = pd.DataFrame(out).groupby("model")["roc_auc"]
    return pd.DataFrame({"estimate": g.mean(), "lo": g.quantile(0.025), "hi": g.quantile(0.975),
                         "repeats": g.size()}).reset_index()
