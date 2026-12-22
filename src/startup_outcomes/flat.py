"""Outside check on a second export: the flat file `crunchbase_flat` (Crunchbase to December 2014).

This file has one row per company and no dated events apart from the first and the last round, so the main
study cannot be repeated on it. What can be asked is narrower: on the day of its first round, how well can
one predict that a company will raise again within 24 months? Features are the founding date, market and
place. The export states them as of 2014, not as of that day, so a blank field is probably hindsight:
nobody completed the profile of a company that went quiet. `blank_check` measures how
much of the score that is.

Label traps. Acquisitions and closures carry no date, so they are not outcomes here. If the last round is
later than the window, a round inside the window may or may not exist: those rows are *unknown*, and they
are dropped, set to 0 and set to 1 in turn. Many companies are also in `crunchbase2013`, so this is a
check on a different export, not independent evidence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .bootstrap import N_BOOT, intervals, replicate
from .labels import HORIZON_MONTHS
from .models import SEED, boosting, logistic

DATA_END = pd.Timestamp("2014-12-31")
NUMERIC, CATEGORICAL = ["age_months"], ["market", "country", "state", "region"]
SNAPSHOT = ["funding_rounds", "log_total"]  # leaky on purpose
TYPES = ["seed", "angel", "round_A", "round_B", "round_C", "venture", "convertible_note", "debt_financing",
         "grant", "private_equity", "equity_crowdfunding", "undisclosed"]
LABELS = {"unknown rows dropped": "y", "unknown counted as no": "y_low", "unknown counted as yes": "y_high"}
TEST_YEARS = (2009, 2010, 2011, 2012)
MODELS = {"logistic": logistic, "boosting": boosting}


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per company with usable dates. Junk dates become missing, never a guess."""
    df = raw.rename(columns=str.strip).dropna(subset=["permalink", "first_funding_at"])
    df = df.drop_duplicates("permalink")
    dates = {c: pd.to_datetime(df[c], errors="coerce", format="%Y-%m-%d")
             for c in ("founded_at", "first_funding_at", "last_funding_at")}
    df = df.assign(**dates)
    ok = (df["first_funding_at"] >= "1990-01-01") & (df["first_funding_at"] <= DATA_END)
    df = df[ok & (df["last_funding_at"] >= df["first_funding_at"])]
    t = df["first_funding_at"]
    age = (t - df["founded_at"]).dt.days / 30.4375
    total = pd.to_numeric(df["funding_total_usd"].astype(str).str.replace(r"[,\s]", "", regex=True),
                          errors="coerce")
    known = df[TYPES].apply(pd.to_numeric, errors="coerce").fillna(0) > 0
    out = pd.DataFrame({
        "company_id": df["permalink"], "t": t, "year": t.dt.year,
        "age_months": age.where((age >= 0) & (df["founded_at"] >= "1900-01-01")),
        "market": df["market"].str.strip(), "country": df["country_code"], "state": df["state_code"],
        "region": df["region"], "status": df["status"], "funding_rounds": df["funding_rounds"],
        "log_total": np.log1p(total), "types_seen": known.dot(known.columns + " ").str.strip(),
    }).reset_index(drop=True)
    text = [*CATEGORICAL, "types_seen"]
    out[text] = out[text].astype(object).replace("", np.nan).fillna("unknown").astype(str)
    return out.join(second_round_labels(t.to_numpy(), df["last_funding_at"].to_numpy(),
                                        df["funding_rounds"].to_numpy()))


def second_round_labels(first, last, n_rounds) -> pd.DataFrame:
    """`y` is 1 or 0 when certain and missing when not; `y_low` and `y_high` are its bounds."""
    first, last = pd.Series(pd.to_datetime(first)), pd.Series(pd.to_datetime(last))
    again = pd.Series(n_rounds) >= 2
    inside = last < first + pd.DateOffset(months=HORIZON_MONTHS)
    y = pd.Series(np.where(~again, 0.0, np.where(inside, 1.0, np.nan)))
    return pd.DataFrame({"y": y, "y_low": y.fillna(0), "y_high": y.fillna(1)})


def training_years(test_year: int, first: int = 2000) -> list[int]:
    """First-funding years whose whole 24-month window closed before the test year began."""
    return list(range(first, test_year - HORIZON_MONTHS // 12))


def honest_scores(df: pd.DataFrame, n_boot: int = N_BOOT, extra: list[str] | None = None,
                  labels=tuple(LABELS)) -> pd.DataFrame:
    """Walk-forward by first-funding year, for each treatment of the unknown rows."""
    cats = [*CATEGORICAL, *(extra or [])]
    parts = []
    for name, label in ((k, LABELS[k]) for k in labels):
        d = df.dropna(subset=label)
        d = d.assign(target=d[label].astype(int), base_rate=np.nan)
        for year in TEST_YEARS:
            train, test = d[d["year"].isin(training_years(year))], d["year"] == year
            d.loc[test, "base_rate"] = train["target"].mean()
            for m, make in MODELS.items():
                fitted = make(NUMERIC, cats).fit(train[[*NUMERIC, *cats]], train["target"])
                d.loc[test, m] = fitted.predict_proba(d.loc[test, [*NUMERIC, *cats]])[:, 1]
        d = d[d["year"].isin(TEST_YEARS)]
        ci = intervals(replicate(d, ["base_rate", *MODELS], y="target", fold="year", n_boot=n_boot))
        parts.append(ci[ci["fold"] == "mean"].drop(columns="fold").assign(unknown=name, n=len(d)))
    return pd.concat(parts, ignore_index=True)


def fill_blanks(df: pd.DataFrame) -> pd.DataFrame:
    """Blank text gets the most common value and a blank age the median, so that a blank says nothing."""
    out = df.copy()
    for c in CATEGORICAL:
        out[c] = df[c].where(df[c] != "unknown", df.loc[df[c] != "unknown", c].mode().get(0, "unknown"))
    return out.assign(age_months=df["age_months"].fillna(df["age_months"].median()))


def only_blanks(df: pd.DataFrame) -> pd.DataFrame:
    """Forget every value and keep only whether each field is filled in.

    A blank state is left out: it mostly means a company outside the United States, not a thin profile."""
    blank = {c: np.where((df[c] == "unknown") & (c != "state"), "unknown", "known") for c in CATEGORICAL}
    return df.assign(**blank, age_months=df["age_months"].where(df["age_months"].isna(), 0.0))


def blank_check(df: pd.DataFrame, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Honest scores, certain labels only: with blanks hidden, and with nothing but the blanks."""
    versions = {"blank fields filled in": fill_blanks(df),
                "only which fields are blank": only_blanks(df)}
    first = next(iter(LABELS))
    return pd.concat([honest_scores(d, n_boot, labels=(first,)).assign(version=name)
                      for name, d in versions.items()], ignore_index=True)


def naive_scores(df: pd.DataFrame, n_boot: int = N_BOOT) -> pd.DataFrame:
    """The usual recipe on this file: totals and final status, random folds. Leaky, never a result."""
    d = df[df["status"].isin(["operating", "acquired", "closed"])].reset_index(drop=True)
    d = d.assign(target=(d["status"] == "acquired").astype(int), fold="random folds")
    X = d[[*SNAPSHOT, *NUMERIC, *CATEGORICAL]]
    for m, make in MODELS.items():
        for train, test in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, d["target"]):
            fitted = make([*SNAPSHOT, *NUMERIC], CATEGORICAL).fit(X.iloc[train], d["target"].iloc[train])
            d.loc[test, m] = fitted.predict_proba(X.iloc[test])[:, 1]
    ci = intervals(replicate(d, list(MODELS), y="target", fold="fold", n_boot=n_boot))
    return ci[ci["fold"] == "mean"].drop(columns="fold").assign(n=len(d))


def label_counts(df: pd.DataFrame) -> pd.DataFrame:
    """How many rows per first-funding year have a certain label, and how many cannot be known."""
    d = df[df["year"].between(2000, max(TEST_YEARS))]
    return d.assign(yes=d["y"] == 1, no=d["y"] == 0, unknown=d["y"].isna()) \
        .groupby("year")[["yes", "no", "unknown"]].sum()


def synthetic_flat(tables) -> pd.DataFrame:
    """The synthetic tables in the flat layout, for tests."""
    r = tables.rounds.groupby("company_id")
    c = tables.companies.set_index("company_id")
    flat = pd.DataFrame({"first_funding_at": r["date"].min().dt.strftime("%Y-%m-%d"),
                         "last_funding_at": r["date"].max().dt.strftime("%Y-%m-%d"),
                         "funding_rounds": r.size().astype(float),
                         " funding_total_usd ": r["amount_usd"].sum().map(" {:,.0f} ".format)})
    flat = flat.join(c[["category", "country", "founded_at"]]).rename(
        columns={"category": " market ", "country": "country_code"})
    flat["founded_at"] = flat["founded_at"].dt.strftime("%Y-%m-%d")
    flat["status"] = c["status"].replace("ipo", "operating")
    flat["state_code"], flat["region"] = np.nan, np.nan
    kind = tables.rounds.assign(v=1.0).pivot_table(index="company_id", columns="round_type", values="v")
    for col in TYPES:
        source = {"round_A": "series-a", "round_B": "series-b", "round_C": "series-c+"}.get(col, col)
        flat[col] = kind[source] if source in kind else 0.0
    return flat.rename_axis("permalink").reset_index()
