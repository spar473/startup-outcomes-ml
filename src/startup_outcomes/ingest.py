"""Load the Crunchbase 2013 snapshot tables (Kaggle "Startup Investments" layout).

The loader reads five CSV files from a data folder outside the repository and
returns tidy tables with one row per company or per dated event. Column names
follow the Crunchbase 2013 MySQL dump; if a download uses other names, the
schema check fails and names every missing column.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS: dict[str, list[str]] = {
    "objects.csv": [
        "id",
        "entity_type",
        "name",
        "category_code",
        "status",
        "founded_at",
        "closed_at",
        "country_code",
        # Snapshot aggregates: used ONLY by the naive replication, never by
        # the point-in-time features.
        "funding_rounds",
        "funding_total_usd",
        "milestones",
        "relationships",
    ],
    "funding_rounds.csv": [
        "funding_round_id",
        "object_id",
        "funded_at",
        "funding_round_type",
        "raised_amount_usd",
    ],
    "investments.csv": ["funding_round_id", "funded_object_id", "investor_object_id"],
    "acquisitions.csv": ["acquisition_id", "acquired_object_id", "acquired_at", "price_amount"],
    "ipos.csv": ["ipo_id", "object_id", "public_at"],
}


class SchemaError(ValueError):
    """Raised when a source file is missing or lacks required columns."""


@dataclass(frozen=True)
class Tables:
    """Tidy tables. Every event table has a `date` column (pandas Timestamp)."""

    companies: pd.DataFrame  # company_id, name, category, country, status, founded_at, closed_at
    snapshot: pd.DataFrame  # company_id + snapshot aggregates (naive replication only)
    rounds: pd.DataFrame  # round_id, company_id, date, round_type, amount_usd
    investments: pd.DataFrame  # round_id, company_id, investor_id
    acquisitions: pd.DataFrame  # company_id, date, price
    ipos: pd.DataFrame  # company_id, date
    data_end: pd.Timestamp  # latest event date in the snapshot


def _dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce")


def check_schema(data_dir: Path) -> None:
    problems: list[str] = []
    for name, cols in REQUIRED_COLUMNS.items():
        path = data_dir / name
        if not path.exists():
            problems.append(f"{name}: file not found in {data_dir}")
            continue
        header = pd.read_csv(path, nrows=0).columns
        missing = [c for c in cols if c not in header]
        if missing:
            problems.append(f"{name}: missing columns {missing}")
    if problems:
        raise SchemaError("Source data does not match the expected layout:\n  " + "\n  ".join(problems))


def load(data_dir: str | Path) -> Tables:
    data_dir = Path(data_dir)
    check_schema(data_dir)

    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(data_dir / name, usecols=REQUIRED_COLUMNS[name], low_memory=False)

    obj = read("objects.csv")
    obj = obj[obj["entity_type"] == "Company"].copy()
    companies = pd.DataFrame(
        {
            "company_id": obj["id"].astype(str),
            "name": obj["name"],
            "category": obj["category_code"].fillna("unknown"),
            "country": obj["country_code"].fillna("unknown"),
            "status": obj["status"].fillna("unknown"),
            "founded_at": _dates(obj["founded_at"]),
            "closed_at": _dates(obj["closed_at"]),
        }
    ).reset_index(drop=True)
    snapshot = pd.DataFrame(
        {
            "company_id": obj["id"].astype(str),
            "funding_rounds": obj["funding_rounds"],
            "funding_total_usd": obj["funding_total_usd"],
            "milestones": obj["milestones"],
            "relationships": obj["relationships"],
        }
    ).reset_index(drop=True)

    fr = read("funding_rounds.csv")
    rounds = pd.DataFrame(
        {
            "round_id": fr["funding_round_id"].astype(str),
            "company_id": fr["object_id"].astype(str),
            "date": _dates(fr["funded_at"]),
            "round_type": fr["funding_round_type"].fillna("other"),
            "amount_usd": pd.to_numeric(fr["raised_amount_usd"], errors="coerce"),
        }
    ).dropna(subset=["date"])

    inv = read("investments.csv")
    investments = pd.DataFrame(
        {
            "round_id": inv["funding_round_id"].astype(str),
            "company_id": inv["funded_object_id"].astype(str),
            "investor_id": inv["investor_object_id"].astype(str),
        }
    )

    acq = read("acquisitions.csv")
    acquisitions = pd.DataFrame(
        {
            "company_id": acq["acquired_object_id"].astype(str),
            "date": _dates(acq["acquired_at"]),
            "price": pd.to_numeric(acq["price_amount"], errors="coerce"),
        }
    ).dropna(subset=["date"])

    ipo = read("ipos.csv")
    ipos = pd.DataFrame(
        {"company_id": ipo["object_id"].astype(str), "date": _dates(ipo["public_at"])}
    ).dropna(subset=["date"])

    return make_tables(companies, snapshot, rounds, investments, acquisitions, ipos)


def make_tables(companies, snapshot, rounds, investments, acquisitions, ipos) -> Tables:
    dates = pd.concat([rounds["date"], acquisitions["date"], ipos["date"]])
    data_end = pd.Timestamp(dates.max()).normalize()
    return Tables(companies, snapshot, rounds, investments, acquisitions, ipos, data_end)
