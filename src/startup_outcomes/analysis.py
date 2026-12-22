"""Error analysis of the chosen model on the development folds: what it uses, where it works, where it
is confidently wrong, and how much of its score rests on backfilled records."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .bootstrap import N_BOOT, SEED, intervals, replicate, weighted_metrics
from .ingest import Tables
from .ladder import MAKERS, rows, tune
from .splits import Fold

GROUP_NAMES = {
    "added_later": "Added to Crunchbase after the cutoff",
    "on_file": "Company on file at the cutoff",
    "all_on_file": "Company and all its rounds on file",
}
MIN_POSITIVES = 50  # below this a subgroup is not reported


def permutation_importance(data: pd.DataFrame, folds: list[Fold], name: str, numeric, categorical,
                           repeats: int = 20) -> pd.DataFrame:
    """Mean drop in test average precision when one feature is shuffled among the test rows.

    The interval is the spread over shuffles and folds means, not over companies."""
    feats = [*numeric, *categorical]
    rng = np.random.default_rng(SEED)
    drops = {f: np.zeros(repeats) for f in feats}
    for fold in folds:
        params, _ = tune(data, fold, name, list(numeric), list(categorical))
        tr, te = rows(data, fold.train_cutoffs), rows(data, [fold.test_cutoff])
        m = MAKERS[name](numeric, categorical, **params).fit(tr[feats], tr["y"])
        full = average_precision_score(te["y"], m.predict_proba(te[feats])[:, 1])
        for f in feats:
            for r in range(repeats):
                shuffled = te[feats].assign(**{f: te[f].to_numpy()[rng.permutation(len(te))]})
                ap = average_precision_score(te["y"], m.predict_proba(shuffled)[:, 1])
                drops[f][r] += (full - ap) / len(folds)
    return pd.DataFrame([{"feature": f, "drop": d.mean(), "lo": np.quantile(d, 0.025),
                          "hi": np.quantile(d, 0.975)} for f, d in drops.items()]) \
        .sort_values("drop", ascending=False, ignore_index=True)


def record_group(tables: Tables, frame: pd.DataFrame) -> pd.DataFrame:
    """Flags per (company, cutoff): was the company, and were all its earlier rounds, on file at t?"""
    added = tables.companies.set_index("company_id")["recorded_at"]
    parts = []
    for t, g in frame.groupby("cutoff"):
        past = tables.rounds[tables.rounds["date"] < t]
        latest = past.groupby("company_id")["recorded_at"].max().reindex(g["company_id"]).to_numpy()
        on_file = added.reindex(g["company_id"]).to_numpy() < np.datetime64(t)
        parts.append(pd.DataFrame({"added_later": ~on_file, "on_file": on_file,
                                   "all_on_file": on_file & (latest < np.datetime64(t))}, index=g.index))
    return pd.concat(parts).reindex(frame.index)


def subgroup_scores(preds: pd.DataFrame, score: str, groups: dict[str, pd.Series],
                    n_boot: int = N_BOOT, show_small: bool = False) -> pd.DataFrame:
    """Metrics with intervals inside each group. Folds are averaged. Groups with too few events are left
    out, or listed with their counts and no scores if `show_small`."""
    out, shown = [], ["average_precision", "roc_auc", "base_rate"]
    for name, mask in groups.items():
        g = everything = preds[mask.to_numpy()]
        counts = g.groupby("cutoff")["y"].agg(["sum", "size"])
        g = g[g["cutoff"].isin(counts.index[(counts["sum"] >= 10) & (counts["size"] > counts["sum"])])]
        if g["y"].sum() < MIN_POSITIVES:
            if show_small:
                out.append(pd.DataFrame({"metric": shown, "estimate": np.nan, "lo": np.nan, "hi": np.nan,
                                         "group": name, "n": len(everything),
                                         "positives": int(everything["y"].sum())}))
            continue
        ci = intervals(replicate(g, [score], n_boot=n_boot))
        ci = ci[(ci["fold"] == "mean") & ci["metric"].isin(shown)].drop(columns=["fold", "model"])
        out.append(ci.assign(group=name, n=len(g), positives=int(g["y"].sum())))
    return pd.concat(out, ignore_index=True)


def gap_to_everyone(preds: pd.DataFrame, score: str, groups: dict[str, pd.Series],
                    metric: str = "roc_auc", n_boot: int = N_BOOT) -> pd.DataFrame:
    """Score inside each group minus the score on everyone, on the same draws of companies: the mean over
    test years first, then each year."""
    parts = [preds.assign(block="everyone")]
    parts += [preds[m.to_numpy()].assign(block=name) for name, m in groups.items()]
    both = pd.concat(parts, ignore_index=True)
    both["cell"] = both["block"] + "|" + both["cutoff"].dt.year.astype(str)
    reps = replicate(both, [score], fold="cell", n_boot=n_boot)
    reps = reps[(reps["metric"] == metric) & (reps["fold"] != "mean")].copy()
    reps[["block", "year"]] = reps["fold"].str.split("|", expand=True).to_numpy()
    years = {"Mean": reps, **{y: g for y, g in reps.groupby("year")}}
    out = []
    for year, r in years.items():
        value = r.groupby(["block", "replicate"])["value"].mean().unstack("block")
        for name in groups:
            if name in value:
                d = value[name] - value["everyone"]
                lo, hi = d[d.index >= 0].quantile([0.025, 0.975])
                out.append({"group": name, "metric": metric, "year": year, "gap": d.loc[-1], "lo": lo,
                            "hi": hi})
    return pd.DataFrame(out)


def by_attribute(data: pd.DataFrame, preds: pd.DataFrame) -> dict[str, dict[str, pd.Series]]:
    """Masks for sector, country and founding cohort, aligned with `preds`."""
    info = preds[["company_id", "cutoff"]].merge(
        data[["company_id", "cutoff", "market_group", "country", "age_months"]], how="left")
    founded = info["cutoff"].dt.year - info["age_months"] / 12
    top = info["country"].value_counts().drop("unknown", errors="ignore").index[:4]
    sector = {g.replace("_", " "): info["market_group"] == g for g in sorted(info["market_group"].unique())}
    country = {c: info["country"] == c for c in top}
    country["other countries"] = ~info["country"].isin([*top, "unknown"])
    country["unknown"] = info["country"] == "unknown"
    cohort = {"before 2000": founded < 2000, "2000 to 2003": founded.between(2000, 2004, "left"),
              "2004 to 2006": founded.between(2004, 2007, "left"), "2007 or later": founded >= 2007,
              "unknown": founded.isna()}
    return {"Sector": sector, "Country": country, "Founded": cohort}


def confident_errors(data: pd.DataFrame, preds: pd.DataFrame, score: str, numeric) -> pd.DataFrame:
    """Typical company in each corner of the score range, as medians (no rows, no names).

    "Confident" means the top or bottom tenth of scores within a test year."""
    rank = preds.groupby("cutoff")[score].rank(pct=True, method="first")
    corner = np.select([(rank > 0.9) & (preds["y"] == 1), (rank > 0.9) & (preds["y"] == 0),
                        (rank <= 0.1) & (preds["y"] == 0), (rank <= 0.1) & (preds["y"] == 1)],
                       ["High score, success", "High score, no event", "Low score, no event",
                        "Low score, success"], default="")
    df = preds[["company_id", "cutoff"]].merge(data, how="left").assign(corner=corner)
    df = df[df["corner"] != ""]
    out = df.groupby("corner")[list(numeric)].median()
    out.insert(0, "company-years", df.groupby("corner").size())
    return out.T


def score_summary(y, p) -> dict[str, float]:
    return {k: float(v[0]) for k, v in weighted_metrics(y, p, np.ones(len(y))).items()}
