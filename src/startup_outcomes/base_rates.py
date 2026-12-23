"""How often did companies like this one raise again within 24 months? Counts and intervals only.

An outside view: no model, just the share of companies at each stage (and market group) with an event
in the window. Stage and market are read as of the cutoff, through the same gate as the features. The
sealed cutoff is never used. Rates are also given for companies that were already in Crunchbase at the
cutoff, because later additions have a different rate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .bootstrap import rate_interval
from .features import at_risk, features_from_view, view_before
from .features_extra import market_group
from .ingest import Tables
from .labels import HORIZON_MONTHS, usable_cutoffs, window_end
from .splits import SEALED_CUTOFF, refuse_sealed, yearly_cutoffs

LABEL = "US-heavy Crunchbase data, outside view only"
# This source files seed rounds under the type "angel", so the two cannot be told apart.
STAGES = {0: "Angel or seed", 1: "Angel or seed", 2: "Series A", 3: "Series B", 4: "Series C or later",
          5: "Private equity"}
UNKNOWN_STAGE = "Stage not recorded"
STAGE_ORDER = [*dict.fromkeys(STAGES.values()), UNKNOWN_STAGE]
OUTCOMES = ["new_round", "exit"]
MIN_COMPANIES = 30  # smaller cells are exported with their count but no rate


def base_rate_cutoffs(tables: Tables, last_n: int = 3) -> list[pd.Timestamp]:
    """The most recent usable cutoffs before the sealed one."""
    return [t for t in usable_cutoffs(tables, yearly_cutoffs(2005, 2011)) if t < SEALED_CUTOFF][-last_n:]


def outcome_rows(tables: Tables, cutoffs) -> pd.DataFrame:
    """One row per company at risk and cutoff: stage, market group, and what happened in the window."""
    refuse_sealed(cutoffs)
    recorded = tables.companies.set_index("company_id")["recorded_at"]
    parts = []
    for t in map(pd.Timestamp, cutoffs):
        end = window_end(t, HORIZON_MONTHS)
        if end > tables.data_end:
            raise ValueError(f"The window of cutoff {t.date()} runs past the data end.")
        view = view_before(tables, t)
        ids = at_risk(view)
        x = features_from_view(view, ids)

        def hit(events: pd.DataFrame, index=x.index, t=t, end=end) -> np.ndarray:
            inside = events[(events["date"] >= t) & (events["date"] < end)]
            return index.isin(inside["company_id"]).astype(int)

        parts.append(pd.DataFrame({
            "company_id": x.index, "cutoff": t,
            "stage": x["max_stage"].map(STAGES).fillna(UNKNOWN_STAGE).to_numpy(),
            "market_group": market_group(x["category"]).to_numpy(),
            "on_file": x.index.map(recorded).to_numpy() < t,
            "new_round": hit(tables.rounds),
            "exit": np.maximum(hit(tables.acquisitions), hit(tables.ipos)),
        }))
    return pd.concat(parts, ignore_index=True)


def clustered_rate(y: pd.Series, company: pd.Series) -> dict[str, float]:
    """Share of ones with a 95% Wilson interval that allows for a company appearing more than once.

    The sample size is divided by the design effect: how much larger the variance of the rate is when
    whole companies are the unit, compared with independent rows. It is never set below one.
    """
    n, rate = len(y), float(y.mean())
    flat = rate * (1 - rate) / n
    sums = (y - rate).groupby(company.to_numpy()).sum()
    n_companies = len(sums)
    effect = max(1.0, float((sums**2).sum()) / n**2 / flat) if flat > 0 else n / n_companies
    lo, hi = rate_interval(rate * n / effect, n / effect)
    return {"rows": n, "companies": n_companies, "rate": rate, "lo": lo, "hi": hi}


def base_rates(rows: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Rates of a new round, and of an exit, per group."""
    groups = rows.groupby(by, observed=True) if by else [((), rows)]
    out = []
    for key, g in groups:
        for outcome in OUTCOMES:
            r = clustered_rate(g[outcome], g["company_id"])
            if r["companies"] < MIN_COMPANIES:
                r |= {"rate": np.nan, "lo": np.nan, "hi": np.nan}
            out.append(dict(zip(by or [], key, strict=True)) | {"outcome": outcome} | r)
    df = pd.DataFrame(out)
    if by and "stage" in by:
        df["stage"] = pd.Categorical(df["stage"], STAGE_ORDER, ordered=True)
        df = df.sort_values([*by, "outcome"], ascending=[True] * len(by) + [False]).reset_index(drop=True)
    return df


def export(tables: Tables, dataset_id: str, path: str | Path) -> pd.DataFrame:
    """Write the full table (all, by stage, by market group, by both) as CSV. Not for committing."""
    cutoffs = base_rate_cutoffs(tables)
    rows = outcome_rows(tables, cutoffs)
    parts = []
    for records, subset in (("all", rows), ("already in Crunchbase at the cutoff", rows[rows["on_file"]])):
        for by in ([], ["stage"], ["market_group"], ["stage", "market_group"]):
            p = base_rates(subset, by)
            parts.append(p.astype({c: str for c in by}).assign(records=records))
    df = pd.concat(parts)
    df[["stage", "market_group"]] = df[["stage", "market_group"]].fillna("all")
    note = "SYNTHETIC data, not evidence" if dataset_id == "synthetic" else LABEL
    df = df.assign(horizon_months=HORIZON_MONTHS, cutoffs=" ".join(str(t.date()) for t in cutoffs),
                   dataset=dataset_id, note=note)
    df = df[["records", "stage", "market_group", "outcome", "companies", "rows", "rate", "lo", "hi",
             "horizon_months", "cutoffs", "dataset", "note"]]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df
