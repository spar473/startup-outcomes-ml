"""A small synthetic dataset in the Crunchbase 2013 layout, for tests and demos.

It is NOT evidence about real startups. A latent quality drives rounds, exits
and closures; snapshot aggregates (milestones, relationships) grow after an
exit, which reproduces the kind of leakage the naive replication exploits.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = ["software", "web", "mobile", "ecommerce", "biotech", "enterprise",
              "games_video", "advertising", "cleantech", "hardware"]
COUNTRIES = ["USA"] * 7 + ["GBR", "CAN", "IND", "NZL"]
DATA_END = pd.Timestamp("2013-12-31")


def _stage_type(n: int, rng: np.random.Generator) -> str:
    if rng.random() < 0.15:
        return str(rng.choice(["venture", "other"]))
    return ["angel", "series-a", "series-b"][n] if n < 3 else "series-c+"


def generate(n_companies: int = 2500, seed: int = 7) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2000-01-01")
    months_total = (DATA_END.year - start.year) * 12 + DATA_END.month - start.month + 1
    investor_quality = rng.normal(size=400)
    month_starts = [start + pd.DateOffset(months=m) for m in range(months_total)]

    objects, rounds, invs, acqs, ipos = [], [], [], [], []
    rid = 0
    for i in range(n_companies):
        cid = f"c:{i + 1}"
        q = rng.normal()
        f_month = int(rng.integers(0, 144))  # founded 2000..2011
        founded = month_starts[f_month] + pd.Timedelta(days=int(rng.integers(0, 28)))
        n_rounds, total, status, closed_at, exited = 0, 0.0, "operating", None, False
        for m in range(f_month + 1, months_total):
            day = month_starts[m] + pd.Timedelta(days=int(rng.integers(0, 28)))
            if day > DATA_END:
                break
            if n_rounds == 0:
                h_round = 0.03 * np.exp(0.5 * q)
            else:
                h_round = 0.02 * np.exp(0.6 * q + 0.15 * min(n_rounds, 4))
            if rng.random() < h_round:
                rid += 1
                stage = min(n_rounds, 3)
                amount = float(np.exp(rng.normal(13 + 1.0 * stage + 0.3 * q, 0.8)))
                total += amount
                rounds.append({
                    "funding_round_id": rid, "object_id": cid, "funded_at": day.date().isoformat(),
                    "funding_round_type": _stage_type(n_rounds, rng),
                    "raised_amount_usd": amount if rng.random() > 0.2 else np.nan,
                })
                weights = np.exp(1.0 * q * investor_quality)
                k = int(rng.integers(1, 5))
                for inv in rng.choice(400, size=k, replace=False, p=weights / weights.sum()):
                    invs.append({"funding_round_id": rid, "funded_object_id": cid,
                                 "investor_object_id": f"f:{inv + 1}"})
                n_rounds += 1
                continue
            if n_rounds == 0:
                continue
            if rng.random() < 0.002 * np.exp(0.8 * q):
                status, exited = "acquired", True
                acqs.append({"acquisition_id": len(acqs) + 1, "acquired_object_id": cid,
                             "acquired_at": day.date().isoformat(),
                             "price_amount": float(np.exp(rng.normal(17 + q, 1)))})
                break
            if n_rounds >= 3 and rng.random() < 0.0003 * np.exp(1.2 * q):
                status, exited = "ipo", True
                ipos.append({"ipo_id": len(ipos) + 1, "object_id": cid,
                             "public_at": day.date().isoformat()})
                break
            if rng.random() < 0.004 * np.exp(-0.7 * q):
                # Crunchbase often never records a closure.
                if rng.random() < 0.5:
                    status, closed_at = "closed", day.date().isoformat()
                break
        objects.append({
            "id": cid, "entity_type": "Company", "name": f"Synthetic {i + 1}",
            "category_code": CATEGORIES[int(rng.integers(len(CATEGORIES)))],
            "status": status,
            "founded_at": founded.date().isoformat() if rng.random() > 0.15 else None,
            "closed_at": closed_at,
            "country_code": COUNTRIES[int(rng.integers(len(COUNTRIES)))],
            "funding_rounds": n_rounds, "funding_total_usd": total if n_rounds else np.nan,
            # Measured at the snapshot: they grow after an exit (leaky on purpose).
            "milestones": int(rng.poisson(1 + 2 * exited + 0.3 * n_rounds)),
            "relationships": int(rng.poisson(3 + 6 * exited + n_rounds)),
        })
    # Investors also appear as objects in the real dump; keep one to exercise the filter.
    objects.append({"id": "f:1", "entity_type": "FinancialOrg", "name": "Synthetic Fund",
                    "category_code": None, "status": "operating", "founded_at": None,
                    "closed_at": None, "country_code": "USA", "funding_rounds": 0,
                    "funding_total_usd": np.nan, "milestones": 0, "relationships": 0})
    # When each record was typed in: some at once, some years later. A separate generator keeps the
    # companies and events above identical with or without these columns.
    lag_rng = np.random.default_rng(seed + 1)
    obj, fr = pd.DataFrame(objects), pd.DataFrame(rounds)

    def recorded(dates: pd.Series) -> pd.Series:
        lag = pd.to_timedelta(np.round(lag_rng.exponential(250, len(dates))), unit="D")
        return (pd.to_datetime(dates).fillna(start) + lag).clip(upper=DATA_END).dt.date.astype(str)

    obj["region"] = lag_rng.choice(["SF Bay", "New York", "Boston", "Other"], len(obj))
    fr["created_at"] = recorded(fr["funded_at"])
    obj["created_at"] = recorded(obj["id"].map(fr.groupby("object_id")["funded_at"].min()))
    return {
        "objects.csv": obj,
        "funding_rounds.csv": fr,
        "investments.csv": pd.DataFrame(invs),
        "acquisitions.csv": pd.DataFrame(acqs),
        "ipos.csv": pd.DataFrame(ipos),
    }


def write(out_dir: str | Path, **kwargs) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in generate(**kwargs).items():
        df.to_csv(out / name, index=False)
    return out
