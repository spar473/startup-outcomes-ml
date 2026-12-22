"""Walk-forward splits over cutoff dates.

A training cutoff is allowed for a test cutoff only if its whole label window
has closed by the test cutoff: train_t + horizon <= test_t. Otherwise the
training labels would contain events from the test period.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .labels import HORIZON_MONTHS, window_end


@dataclass(frozen=True)
class Fold:
    train_cutoffs: tuple[pd.Timestamp, ...]
    test_cutoff: pd.Timestamp


def walk_forward(cutoffs, horizon_months: int = HORIZON_MONTHS, min_train: int = 1) -> list[Fold]:
    cutoffs = sorted(pd.Timestamp(c) for c in cutoffs)
    folds = []
    for test_t in cutoffs:
        train = tuple(c for c in cutoffs if window_end(c, horizon_months) <= test_t)
        if len(train) >= min_train:
            folds.append(Fold(train, test_t))
    return folds


def yearly_cutoffs(first_year: int, last_year: int) -> list[pd.Timestamp]:
    """31 December of each year, inclusive."""
    return [pd.Timestamp(f"{y}-12-31") for y in range(first_year, last_year + 1)]


def seal(folds: list[Fold]) -> tuple[list[Fold], Fold | None]:
    """Split folds into (development folds, sealed test fold).

    The sealed fold is the most recent one. Development code must only ever see the first item;
    `sealed.py` is the only caller that may score the second.
    """
    folds = sorted(folds, key=lambda f: f.test_cutoff)
    return folds[:-1], (folds[-1] if folds else None)
