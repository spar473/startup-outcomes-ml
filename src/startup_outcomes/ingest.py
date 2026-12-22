"""Load the Crunchbase 2013 snapshot tables (Kaggle "Startup Investments" layout).

The loader reads five CSV files from a data folder outside the repository and
returns tidy tables with one row per company or per dated event. Column names
follow the Crunchbase 2013 MySQL dump; if a download uses other names, the
schema check fails and names every missing column.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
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


# Read if present. `created_at` is when Crunchbase created the record: for audits of backfilling only,
# never a feature. `region` is a candidate feature with the same caveat as country (a 2013 value).
# Files without them still load.
OPTIONAL_COLUMNS = {"objects.csv": ["created_at", "region"], "funding_rounds.csv": ["created_at"]}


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


# This layout is the 2013 snapshot, so an event dated later is a typing error. Without this limit one
# such row would move the data end and make censored cutoffs look usable.
SNAPSHOT_LIMIT = pd.Timestamp("2013-12-31 23:59:59")
ID_COLUMNS = ("id", "funding_round_id", "object_id", "funded_object_id", "investor_object_id",
              "acquisition_id", "acquired_object_id", "ipo_id")


def _dates(s: pd.Series) -> pd.Series:
    """ISO dates, with or without a time of day. Text that is not a date is an error, not a gap."""
    out = pd.to_datetime(s, format="ISO8601", errors="coerce")
    bad = int((out.isna() & s.notna()).sum())
    if bad:
        raise SchemaError(f"Column {s.name!r}: {bad} values are not ISO dates")
    return out


def _ids(s: pd.Series) -> pd.Series:
    """Ids as text. A file that was once saved with a gap writes 1 as 1.0; both mean the same id."""
    return s.astype(str).str.removesuffix(".0")


def _events(df: pd.DataFrame) -> pd.DataFrame:
    """Dated events only, and none after the snapshot was taken."""
    return df[df["date"] <= SNAPSHOT_LIMIT]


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
        wanted = {*REQUIRED_COLUMNS[name], *OPTIONAL_COLUMNS.get(name, [])}
        return pd.read_csv(data_dir / name, usecols=lambda c: c in wanted, low_memory=False,
                           dtype=dict.fromkeys(ID_COLUMNS, str))

    def recorded(df: pd.DataFrame) -> pd.Series:
        return _dates(df["created_at"]) if "created_at" in df else pd.Series(pd.NaT, index=df.index)

    obj = read("objects.csv")
    obj = obj[obj["entity_type"] == "Company"].copy()
    companies = pd.DataFrame(
        {
            "company_id": _ids(obj["id"]),
            "name": obj["name"],
            "category": obj["category_code"].fillna("unknown"),
            "country": obj["country_code"].fillna("unknown"),
            "status": obj["status"].fillna("unknown"),
            "founded_at": _dates(obj["founded_at"]),
            "closed_at": _dates(obj["closed_at"]),
            "recorded_at": recorded(obj),
            "region": obj["region"].fillna("unknown") if "region" in obj else "unknown",
        }
    ).reset_index(drop=True)
    snapshot = pd.DataFrame(
        {
            "company_id": _ids(obj["id"]),
            "funding_rounds": obj["funding_rounds"],
            "funding_total_usd": obj["funding_total_usd"],
            "milestones": obj["milestones"],
            "relationships": obj["relationships"],
        }
    ).reset_index(drop=True)

    fr = read("funding_rounds.csv")
    rounds = pd.DataFrame(
        {
            "round_id": _ids(fr["funding_round_id"]),
            "company_id": _ids(fr["object_id"]),
            "date": _dates(fr["funded_at"]),
            "round_type": fr["funding_round_type"].fillna("other"),
            # The dump writes undisclosed amounts as 0. Missing is not zero.
            "amount_usd": pd.to_numeric(fr["raised_amount_usd"], errors="coerce").replace(0, np.nan),
            "recorded_at": recorded(fr),
        }
    ).pipe(_events)
    # A few rounds point at companies that are not in objects.csv, so nothing is known about their
    # status or exit. They are left out of the population.
    rounds = rounds[rounds["company_id"].isin(companies["company_id"])]

    inv = read("investments.csv").dropna(subset=["funding_round_id", "investor_object_id"])
    investments = pd.DataFrame(
        {
            "round_id": _ids(inv["funding_round_id"]),
            "company_id": _ids(inv["funded_object_id"]),
            "investor_id": _ids(inv["investor_object_id"]),
        }
    )

    rounds, investments = _drop_duplicate_rounds(rounds, investments)

    acq = read("acquisitions.csv")
    acquisitions = pd.DataFrame(
        {
            "company_id": _ids(acq["acquired_object_id"]),
            "date": _dates(acq["acquired_at"]),
            "price": pd.to_numeric(acq["price_amount"], errors="coerce"),
        }
    ).pipe(_events)

    ipo = read("ipos.csv")
    ipos = pd.DataFrame(
        {"company_id": _ids(ipo["object_id"]), "date": _dates(ipo["public_at"])}
    ).pipe(_events)

    return make_tables(companies, snapshot, rounds, investments, acquisitions, ipos)


def _drop_duplicate_rounds(rounds: pd.DataFrame, investments: pd.DataFrame):
    """Count a round once when company, date, type and amount all repeat; keep all its investors."""
    key = ["company_id", "date", "round_type", "amount_usd"]
    first = rounds.groupby(key, dropna=False)["round_id"].transform("first")
    to_first = dict(zip(rounds["round_id"], first, strict=True))
    kept = rounds[rounds["round_id"] == first].reset_index(drop=True)
    return kept, investments.assign(round_id=investments["round_id"].map(lambda r: to_first.get(r, r)))


def make_tables(companies, snapshot, rounds, investments, acquisitions, ipos) -> Tables:
    dates = pd.concat([rounds["date"], acquisitions["date"], ipos["date"]])
    data_end = pd.Timestamp(dates.max()).normalize()
    return Tables(companies, snapshot, rounds, investments, acquisitions, ipos, data_end)
