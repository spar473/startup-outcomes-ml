"""Does the honest result depend on a data choice? Each variant changes one thing and refits.

Development folds only. Some variants use information that was not known at the cutoff (marked); they
bound a problem and are never results."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from .bootstrap import N_BOOT, intervals, replicate
from .final import FINAL_CATEGORICAL, FINAL_MODEL, FINAL_NUMERIC, development_data
from .ingest import Tables
from .ladder import ladder_predictions


def equity_only(tables: Tables) -> Tables:
    """Type `other` holds debt, grants and secondary sales."""
    return replace(tables, rounds=tables.rounds[tables.rounds["round_type"] != "other"])


def merge_close_rounds(tables: Tables, days: int = 30) -> Tables:
    """Count rounds of one company within `days` of the previous one as a single round."""
    r = tables.rounds.sort_values(["company_id", "date"])
    gap = r.groupby("company_id")["date"].diff().dt.days
    return replace(tables, rounds=r[~(gap <= days)])


def drop_undated_exits(tables: Tables) -> Tables:
    """Uses final status, so not point in time: removes companies whose exit has no date."""
    c = tables.companies
    dated = set(tables.acquisitions["company_id"]) | set(tables.ipos["company_id"])
    bad = c["status"].isin(["acquired", "ipo"]) & ~c["company_id"].isin(dated)
    return replace(tables, rounds=tables.rounds[~tables.rounds["company_id"].isin(c.loc[bad, "company_id"])])


VARIANTS = {
    "As in the plan": (lambda t: t, 24),
    "Equity rounds only (no debt, grants)": (equity_only, 24),
    "Rounds within 30 days merged": (merge_close_rounds, 24),
    "Companies with undated exits removed*": (drop_undated_exits, 24),
    "12-month horizon": (lambda t: t, 12),
}


def run_sensitivity(tables: Tables, n_boot: int = N_BOOT) -> pd.DataFrame:
    out = []
    for name, (change, horizon) in VARIANTS.items():
        t = change(tables)
        folds, data = development_data(t, horizon)
        # The same three test years for every horizon.
        folds = [f for f in folds if f.test_cutoff.year in (2007, 2008, 2009)]
        preds, _ = ladder_predictions(t, data, folds, numeric=FINAL_NUMERIC, categorical=FINAL_CATEGORICAL,
                                      rungs=(FINAL_MODEL,), horizon=horizon)
        ci = intervals(replicate(preds, [FINAL_MODEL], n_boot=n_boot))
        ci = ci[(ci["fold"] == "mean") & ci["metric"].isin(["average_precision", "roc_auc", "base_rate"])]
        out.append(ci.assign(variant=name, horizon=horizon, n=len(preds)))
    return pd.concat(out, ignore_index=True).drop(columns=["fold", "model"])
