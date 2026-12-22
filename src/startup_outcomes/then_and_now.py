"""Descriptive only: do round gaps and stage mix in 2008-13 look like those in 2021-26?

`crunchbase2013` covers every sector in a directory; `ai_rounds_2021_2026` is a sample of AI companies found
in business news. A difference between the two can come from the period, the sector or the way the
data was collected, and nothing here can tell which. No model is trained or tested on either window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .bootstrap import N_BOOT, SEED
from .ingest import Tables

STAGES = ["Angel or seed", "Series A", "Series B", "Series C or later"]
OLD = {"angel": STAGES[0], "crowdfunding": STAGES[0], "seed": STAGES[0], "series-a": STAGES[1],
       "series-b": STAGES[2], "series-c+": STAGES[3]}
NEW = {"Pre-seed": STAGES[0], "Seed": STAGES[0], "Angel": STAGES[0], "Crowdfunding": STAGES[0],
       "Pre-Series A": STAGES[0], "Series A": STAGES[1], "Pre-Series B": STAGES[1], "Series B": STAGES[2],
       **{f"Series {x}": STAGES[3] for x in "CDEFGH"}}
MONTH = 30.4375


def old_rounds(tables: Tables, months: int = 66) -> pd.DataFrame:
    """Rounds in the last `months` months of the 2013 snapshot, the same length as the new file."""
    r = tables.rounds[["company_id", "date", "round_type"]]
    end = r["date"].max()
    r = r[r["date"] > end - pd.DateOffset(months=months)]
    return r.assign(stage=r["round_type"].map(OLD), end=end)[["company_id", "date", "stage", "end"]]


def new_rounds(raw: pd.DataFrame) -> pd.DataFrame:
    date = pd.to_datetime(raw["announced_date"], format="ISO8601")
    # Companies are matched on their web domain, which is steadier than a name.
    return pd.DataFrame({"company_id": raw["company_domain"], "date": date, "stage": raw["stage"].map(NEW),
                         "end": date.max()})


def spells(rounds: pd.DataFrame) -> pd.DataFrame:
    """Each staged round with the months to the company's next round, or to the end of the data."""
    r = rounds.sort_values(["company_id", "date"], kind="stable").reset_index(drop=True)
    r = r.drop_duplicates(["company_id", "date"], keep="last")
    after = r.groupby("company_id")["date"].shift(-1)
    r["again"] = after.notna()
    r["months"] = (after.fillna(r["end"]) - r["date"]).dt.days / MONTH
    return r.dropna(subset="stage")[["company_id", "stage", "months", "again"]]


def kaplan_meier(months: np.ndarray, again: np.ndarray, weight: np.ndarray, horizon: float) -> float:
    """Share with a next round within `horizon` months, allowing for rounds too recent to know."""
    order = np.argsort(months, kind="stable")
    m, a, w = months[order], again[order], weight[order]
    at_risk = w.sum() - np.r_[0.0, np.cumsum(w)[:-1]]
    first = np.searchsorted(m, m, side="left")  # tied times share one risk set
    use = a & (m <= horizon) & (w > 0)
    times, position = np.unique(m[use], return_inverse=True)
    events = np.bincount(position, weights=w[use], minlength=len(times))
    risk = at_risk[first[np.searchsorted(m, times, side="left")]]
    return float(1 - np.prod(1 - events / risk)) if len(times) else 0.0


def next_round_share(rounds: pd.DataFrame, horizon: int = 24, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Kaplan-Meier share with a next round within the horizon, by stage; companies are resampled."""
    s = spells(rounds)
    codes, unique = pd.factorize(s["company_id"])
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=n_boot)
    out = []
    for stage in STAGES:
        i = np.flatnonzero(s["stage"] == stage)
        months, again = s["months"].to_numpy()[i], s["again"].to_numpy()[i]
        boot = [kaplan_meier(months, again, d[codes[i]].astype(float), horizon) for d in draws]
        lo, hi = np.quantile(boot, [0.025, 0.975])
        out.append({"stage": stage, "rounds": len(i),
                    "rate": kaplan_meier(months, again, np.ones(len(i)), horizon), "lo": lo, "hi": hi})
    return pd.DataFrame(out)


def stage_mix(rounds: pd.DataFrame) -> pd.DataFrame:
    counts = rounds["stage"].value_counts().reindex(STAGES)
    return pd.DataFrame({"stage": STAGES, "rounds": counts.to_numpy(),
                         "share": (counts / counts.sum()).to_numpy()})
