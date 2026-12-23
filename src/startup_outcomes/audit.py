"""Data audit: aggregates for the data card and notebook 01. No outcome rates are computed here, so
the audit cannot reveal anything about the sealed test year."""

from __future__ import annotations

import pandas as pd

from .features import at_risk, view_before
from .ingest import Tables


def funnel(tables: Tables, cutoffs) -> pd.DataFrame:
    """From every company in the snapshot to the study population at each cutoff."""
    funded = tables.companies["company_id"].isin(tables.rounds["company_id"])
    rows = [("Companies in the snapshot", len(tables.companies)),
            ("With at least one dated round", int(funded.sum()))]
    rows += [(f"At risk on {pd.Timestamp(t).date()}", len(at_risk(view_before(tables, t))))
             for t in cutoffs]
    return pd.DataFrame(rows, columns=["step", "companies"])


def rounds_by_year(tables: Tables, first: int = 2000) -> pd.DataFrame:
    """Rounds per year, undisclosed amounts, and how long after the event each was recorded."""
    r = tables.rounds.assign(year=tables.rounds["date"].dt.year)
    r = r[r["year"] >= first]
    r = r.assign(lag=(r["recorded_at"] - r["date"]).dt.days,
                 jan1=(r["date"].dt.month == 1) & (r["date"].dt.day == 1))
    g = r.groupby("year")
    return pd.DataFrame({
        "rounds": g.size(),
        "amount_missing": g["amount_usd"].apply(lambda s: s.isna().mean()),
        "dated_1_january": g["jan1"].mean(),
        "median_days_to_record": g["lag"].median(),
        "recorded_over_1_year_late": g["lag"].apply(lambda s: (s > 365).mean()),
    }).reset_index()


def status_mix(tables: Tables) -> pd.DataFrame:
    """Final status of funded companies, and how many of the exits carry a date."""
    c = tables.companies[tables.companies["company_id"].isin(tables.rounds["company_id"])]
    dated = set(tables.acquisitions["company_id"]) | set(tables.ipos["company_id"])
    c = c.assign(dated=c["company_id"].isin(dated) | c["closed_at"].notna())
    out = c.groupby("status").agg(companies=("company_id", "size"), with_exit_date=("dated", "sum"))
    out["share"] = out["companies"] / out["companies"].sum()
    out.loc["operating", "with_exit_date"] = pd.NA
    return out.sort_values("companies", ascending=False).reset_index()


def missing_shares(tables: Tables) -> pd.DataFrame:
    c = tables.companies[tables.companies["company_id"].isin(tables.rounds["company_id"])]
    r = tables.rounds
    rows = [("Founding date (companies)", c["founded_at"].isna().mean()),
            ("Category (companies)", (c["category"] == "unknown").mean()),
            ("Country (companies)", (c["country"] == "unknown").mean()),
            ("Amount (rounds)", r["amount_usd"].isna().mean()),
            ("Investors (rounds)", (~r["round_id"].isin(tables.investments["round_id"])).mean()),
            ("Stage: 'venture' or 'other' (rounds)", r["round_type"].isin(["venture", "other"]).mean())]
    return pd.DataFrame(rows, columns=["field", "missing_share"])


def country_mix(tables: Tables, top: int = 8, always=("NZL",)) -> pd.DataFrame:
    """Funded companies by country: the largest few, any named in `always`, and the rest pooled."""
    c = tables.companies[tables.companies["company_id"].isin(tables.rounds["company_id"])]
    n = c["country"].value_counts()
    keep = list(dict.fromkeys([*n.index[:top], *[a for a in always if a in n.index]]))
    out = n.loc[keep].rename_axis("country").reset_index(name="companies")
    out.loc[len(out)] = ["all others", int(n.drop(keep).sum())]
    return out.assign(share=out["companies"] / len(c))


def late_records(tables: Tables, cutoffs) -> pd.DataFrame:
    """Share of the at-risk population that Crunchbase had not yet recorded at each cutoff.

    These companies are in the study because someone added them later, possibly because they did well.
    Event dates alone cannot remove that kind of look-ahead."""
    rec = tables.companies.set_index("company_id")["recorded_at"]
    first = tables.rounds.groupby("company_id")["recorded_at"].min()
    rows = []
    for t in map(pd.Timestamp, cutoffs):
        ids = at_risk(view_before(tables, t))
        rows.append({"cutoff": t.year, "at_risk": len(ids),
                     "company_added_later": float((rec.reindex(ids) >= t).mean()),
                     "first_round_added_later": float((first.reindex(ids) >= t).mean())})
    return pd.DataFrame(rows)


def flat_facts(flat: pd.DataFrame) -> pd.DataFrame:
    """Headline facts of the flat export, with blank rows and junk years counted."""
    df = flat.rename(columns=str.strip)
    blank = df["permalink"].isna()
    df = df[~blank]
    first = df["first_funding_at"].astype("string")
    rows = [("Rows in the file", len(flat)), ("Entirely blank rows", int(blank.sum())),
            ("Companies", len(df)), ("Duplicate permalinks", int(df["permalink"].duplicated().sum()))]
    rows += [(f"Status: {k}", int(v)) for k, v in df["status"].fillna("missing").value_counts().items()]
    rows += [("Founding date missing", int(df["founded_at"].isna().sum())),
             ("Founded before 1900 (junk or very old)",
              int((df["founded_at"].astype("string") < "1900").sum())),
             ("First funding before 1960 (junk)", int((first < "1960").sum())),
             ("Companies in New Zealand", int((df["country_code"] == "NZL").sum()))]
    return pd.DataFrame(rows, columns=["fact", "count"])
