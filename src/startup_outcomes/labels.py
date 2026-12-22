"""Outcome labels over a fixed horizon after the cutoff.

For each company at risk at t, the label is 1 if it raised a new round, was
acquired or went public in [t, t + horizon); otherwise 0 (including closure).
A cutoff is usable only if t + horizon is on or before the data end, so no
label is cut short by the end of the snapshot (no right-censoring).
"""

from __future__ import annotations

import pandas as pd

from .features import at_risk, view_before
from .ingest import Tables

HORIZON_MONTHS = 24


def window_end(t, horizon_months: int = HORIZON_MONTHS) -> pd.Timestamp:
    return pd.Timestamp(t) + pd.DateOffset(months=horizon_months)


def usable_cutoffs(tables: Tables, cutoffs, horizon_months: int = HORIZON_MONTHS):
    return [pd.Timestamp(t) for t in cutoffs if window_end(t, horizon_months) <= tables.data_end]


def labels_at(tables: Tables, t, horizon_months: int = HORIZON_MONTHS) -> pd.Series:
    t = pd.Timestamp(t)
    end = window_end(t, horizon_months)
    if end > tables.data_end:
        raise ValueError(
            f"Cutoff {t.date()} + {horizon_months} months runs past the data end "
            f"{tables.data_end.date()}; its labels would be censored."
        )
    ids = at_risk(view_before(tables, t))

    def hit(df: pd.DataFrame) -> pd.Index:
        m = (df["date"] >= t) & (df["date"] < end)
        return pd.Index(df.loc[m, "company_id"].unique())

    positive = hit(tables.rounds).union(hit(tables.acquisitions)).union(hit(tables.ipos))
    y = pd.Series(ids.isin(positive).astype(int), index=ids.rename("company_id"), name="y")
    return y.sort_index()
