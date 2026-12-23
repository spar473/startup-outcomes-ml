"""Walk-forward splits over cutoff dates.

A training cutoff is allowed for a test cutoff only if its whole label window
has closed by the test cutoff: train_t + horizon <= test_t. Otherwise the
training labels would contain events from the test period.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .labels import HORIZON_MONTHS, window_end

# Fixed in docs/EVALUATION_PLAN.md on 2026-12-23, before any result was read.
SEALED_CUTOFF = pd.Timestamp("2010-12-31")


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

    The sealed cutoff is a date fixed in the evaluation plan, not "the last fold": a shorter horizon
    makes later cutoffs usable, and they must not push the sealed year into development. Everything
    from the sealed cutoff on is held back.
    """
    folds = sorted(folds, key=lambda f: f.test_cutoff)
    dev = [f for f in folds if f.test_cutoff < SEALED_CUTOFF]
    return dev, next((f for f in folds if f.test_cutoff == SEALED_CUTOFF), None)


class SealedError(RuntimeError):
    """Something tried to read the sealed test period during development."""


def refuse_sealed(cutoffs) -> None:
    late = [str(pd.Timestamp(c).date()) for c in cutoffs if pd.Timestamp(c) >= SEALED_CUTOFF]
    if late:
        raise SealedError(f"Cutoffs {late} are sealed until the final test (docs/EVALUATION_PLAN.md).")
