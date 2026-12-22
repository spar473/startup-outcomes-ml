"""Point-in-time features.

`view_before(tables, t)` is the only gate between the data and the features:
it drops every event dated on or after t and blanks company fields that are
not yet known at t. `features_as_of` then reads only that view, so it cannot
see the future even by mistake. Snapshot aggregates and the final `status`
column are never passed through the gate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .ingest import Tables

# Ordinal stage of a funding round. Unknown types map to NaN, not zero:
# missing is not zero.
STAGE = {
    "angel": 0,
    "crowdfunding": 0,
    "seed": 1,
    "series-a": 2,
    "series-b": 3,
    "series-c+": 4,
    "private-equity": 5,
    "post-ipo": 6,
}

NUMERIC_FEATURES = [
    "n_rounds",
    "log_total_raised",
    "log_last_round",
    "months_since_first_round",
    "months_since_last_round",
    "age_months",
    "n_investors",
    "max_stage",
    "amount_missing_share",
]
CATEGORICAL_FEATURES = ["category", "country"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass(frozen=True)
class View:
    """What was known strictly before cutoff t."""

    t: pd.Timestamp
    companies: pd.DataFrame  # company_id, category, country, region, founded_at (NaT if >= t)
    rounds: pd.DataFrame
    investments: pd.DataFrame
    exits: pd.DataFrame  # company_id, date, kind ('acquired' | 'ipo' | 'closed')


def view_before(tables: Tables, t) -> View:
    t = pd.Timestamp(t)
    rounds = tables.rounds[tables.rounds["date"] < t]
    investments = tables.investments.merge(
        rounds[["round_id"]], on="round_id", how="inner"
    )  # an investment is known when its round is
    known = ["company_id", "category", "country", "region", "founded_at", "closed_at"]
    companies = tables.companies[[c for c in known if c in tables.companies]]
    companies = companies.assign(
        founded_at=companies["founded_at"].where(companies["founded_at"] < t),
    )
    closed = companies.loc[companies["closed_at"] < t, ["company_id", "closed_at"]].rename(
        columns={"closed_at": "date"}
    )
    exits = pd.concat(
        [
            tables.acquisitions.loc[tables.acquisitions["date"] < t, ["company_id", "date"]].assign(
                kind="acquired"
            ),
            tables.ipos.loc[tables.ipos["date"] < t, ["company_id", "date"]].assign(kind="ipo"),
            closed.assign(kind="closed"),
            # Many IPOs have no date, but a post-IPO round shows the company was already public.
            rounds.loc[rounds["round_type"] == "post-ipo", ["company_id", "date"]].assign(kind="ipo"),
        ],
        ignore_index=True,
    )
    return View(t, companies.drop(columns="closed_at"), rounds, investments, exits)


def at_risk(view: View) -> pd.Index:
    """Companies in the study population at t: funded at least once before t and
    not yet acquired, public or closed."""
    funded = pd.Index(view.rounds["company_id"].unique())
    gone = pd.Index(view.exits["company_id"].unique())
    return funded.difference(gone)


def _months(delta: pd.Series) -> pd.Series:
    return delta.dt.days / 30.4375


def features_as_of(tables: Tables, t) -> pd.DataFrame:
    """One row per at-risk company, indexed by company_id, built from the view only."""
    view = view_before(tables, t)
    return features_from_view(view, at_risk(view))


def features_from_view(view: View, ids: pd.Index) -> pd.DataFrame:
    """The feature definitions. They see one View and nothing else."""
    r = view.rounds[view.rounds["company_id"].isin(ids)].sort_values(
        ["company_id", "date", "amount_usd"], na_position="first"  # same-day order: by size, not file order
    )
    g = r.groupby("company_id")
    stage = r["round_type"].map(STAGE)

    out = pd.DataFrame(index=ids.rename("company_id"))
    out["n_rounds"] = g.size()
    out["log_total_raised"] = np.log1p(g["amount_usd"].sum(min_count=1))
    out["log_last_round"] = np.log1p(r.drop_duplicates("company_id", keep="last")
                                   .set_index("company_id")["amount_usd"])
    out["months_since_first_round"] = _months(view.t - g["date"].min())
    out["months_since_last_round"] = _months(view.t - g["date"].max())
    out["max_stage"] = stage.groupby(r["company_id"]).max()
    out["amount_missing_share"] = r["amount_usd"].isna().groupby(r["company_id"]).mean()
    out["n_investors"] = (
        view.investments[view.investments["company_id"].isin(ids)]
        .groupby("company_id")["investor_id"]
        .nunique()
    )
    # No investor row means the investors were not recorded, not that there were none: stays NaN.

    comp = view.companies.set_index("company_id").reindex(ids)
    # A company "founded" after its own first round has a wrong founding date.
    founded = comp["founded_at"].where(comp["founded_at"] <= g["date"].min().reindex(ids))
    out["age_months"] = _months(view.t - founded)
    out["category"] = comp["category"].fillna("unknown").astype(str)
    out["country"] = comp["country"].fillna("unknown").astype(str)
    return out[FEATURES].sort_index()
