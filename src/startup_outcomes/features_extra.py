"""Candidate features. Each group is kept only if it beats the bootstrap noise on development folds.

Like the base features, they read one `View` and nothing else, so they cannot see past the cutoff.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import STAGE, View

MARKET_GROUPS = {
    "software": ["software", "enterprise", "analytics", "security", "network_hosting"],
    "consumer_internet": ["web", "search", "social", "messaging", "photo_video", "games_video", "music",
                          "news", "mobile"],
    "commerce": ["ecommerce", "fashion", "travel", "hospitality", "local", "automotive", "real_estate"],
    "business_services": ["advertising", "public_relations", "consulting", "legal", "finance"],
    "health": ["biotech", "health", "medical"],
    "hardware_energy": ["cleantech", "hardware", "semiconductor", "manufacturing", "nanotech",
                        "transportation"],
}
_GROUP_OF = {c: g for g, cs in MARKET_GROUPS.items() for c in cs}

# group name -> (numeric columns, categorical columns)
CANDIDATES: dict[str, tuple[list[str], list[str]]] = {
    "investor_track_record": (["investor_max_companies", "investor_max_exits"], []),
    "round_velocity": (["months_between_rounds", "rounds_last_24m", "log_amount_step_up"], []),
    "region": ([], ["region"]),
    "market_group": ([], ["market_group"]),
    "first_round": (["log_first_round", "first_stage"], []),
}


def market_group(category: pd.Series) -> pd.Series:
    """Seven broad groups; `unknown` stays unknown and everything else is `other`."""
    return category.where(category == "unknown", category.map(_GROUP_OF).fillna("other"))


def extra_features(view: View, ids: pd.Index) -> pd.DataFrame:
    out = pd.DataFrame(index=ids)
    r = view.rounds[view.rounds["company_id"].isin(ids)].sort_values(
        ["company_id", "date", "amount_usd"], na_position="first")
    g = r.groupby("company_id")
    n, first, last = g.size(), g["date"].min(), g["date"].max()

    # Investors: how many other companies each had backed, and seen exit, before the cutoff.
    links = view.investments[["company_id", "investor_id"]].drop_duplicates()
    won = view.exits.loc[view.exits["kind"].isin(["acquired", "ipo"]), "company_id"].unique()
    links = links.assign(exited=links["company_id"].isin(won))
    totals = links.groupby("investor_id").agg(companies=("company_id", "size"), exits=("exited", "sum"))
    mine = links[links["company_id"].isin(ids)].merge(totals, left_on="investor_id", right_index=True)
    best = mine.assign(others=mine["companies"] - 1).groupby("company_id")[["others", "exits"]].max()
    out["investor_max_companies"] = np.log1p(best["others"])
    out["investor_max_exits"] = np.log1p(best["exits"])

    out["months_between_rounds"] = ((last - first).dt.days / 30.4375 / (n - 1)).where(n > 1)
    recent = r[r["date"] >= view.t - pd.DateOffset(months=24)]
    out["rounds_last_24m"] = recent.groupby("company_id").size().reindex(ids).fillna(0)
    amounts = np.log1p(r["amount_usd"]).groupby(r["company_id"])
    known = amounts.count()
    out["log_amount_step_up"] = (amounts.last() - amounts.first()).where(known > 1)

    opening = r.drop_duplicates("company_id", keep="first").set_index("company_id")
    out["log_first_round"] = np.log1p(opening["amount_usd"])
    out["first_stage"] = opening["round_type"].map(STAGE)

    comp = view.companies.set_index("company_id").reindex(ids)
    out["market_group"] = market_group(comp["category"].fillna("unknown").astype(str))
    region = comp["region"] if "region" in comp else pd.Series("unknown", index=ids)
    out["region"] = region.fillna("unknown").astype(str)
    return out
