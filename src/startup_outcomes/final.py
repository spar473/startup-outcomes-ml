"""What was chosen on the development folds, frozen before the sealed test.

Features: the base set plus the investor track record, the only candidate group whose gain was clear
of the bootstrap noise for both learners. Region cleared it for boosting alone, by 0.0001 in ten
comparisons, and was left out. Model: logistic regression, because neither boosting nor the hazard
model beat it (notebook 4).
"""

from __future__ import annotations

import pandas as pd

from .decompose import development_folds
from .evaluate import panel
from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from .features_extra import CANDIDATES
from .ingest import Tables
from .labels import HORIZON_MONTHS
from .splits import Fold

FINAL_MODEL = "logistic"
FINAL_NUMERIC = [*NUMERIC_FEATURES, *CANDIDATES["investor_track_record"][0]]
FINAL_CATEGORICAL = list(CATEGORICAL_FEATURES)


def development_data(tables: Tables, horizon: int = HORIZON_MONTHS) -> tuple[list[Fold], pd.DataFrame]:
    """Development folds and their panel with every candidate feature. Never the sealed cutoff."""
    folds = development_folds(tables, horizon=horizon)
    cutoffs = sorted({c for f in folds for c in (*f.train_cutoffs, f.test_cutoff)})
    return folds, panel(tables, cutoffs, horizon, extras=True)
