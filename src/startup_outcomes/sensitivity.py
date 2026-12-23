"""Does the honest result depend on a data choice? Each variant changes one thing and refits.

Development folds only. Some variants use information that was not known at the cutoff (marked); they
bound a problem and are never results."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from .analysis import record_group
from .bootstrap import N_BOOT, difference, intervals, replicate
from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, view_before
from .features_extra import CANDIDATES, extra_features
from .final import FINAL_CATEGORICAL, FINAL_MODEL, FINAL_NUMERIC, development_data
from .ingest import Tables
from .ladder import ladder_predictions, rows
from .models import logistic


def equity_only(tables: Tables) -> Tables:
    """Type `other` holds debt, grants and secondary sales."""
    return replace(tables, rounds=tables.rounds[tables.rounds["round_type"] != "other"])


def merge_close_rounds(tables: Tables, days: int = 30) -> Tables:
    """Count rounds of one company within `days` of the previous one as a single round."""
    r = tables.rounds.sort_values(["company_id", "date"])
    gap = r.groupby("company_id")["date"].diff().dt.days
    return replace(tables, rounds=r[~(gap <= days)])


def drop_undated_exits(tables: Tables) -> Tables:
    """Uses final status, so not point in time: removes companies whose exit has no date."""
    c = tables.companies
    dated = set(tables.acquisitions["company_id"]) | set(tables.ipos["company_id"])
    bad = c["status"].isin(["acquired", "ipo"]) & ~c["company_id"].isin(dated)
    return replace(tables, rounds=tables.rounds[~tables.rounds["company_id"].isin(c.loc[bad, "company_id"])])


def hide_blanks(tables: Tables) -> Tables:
    """Give companies with no sector or country the most common one, so that a blank tells nothing.

    A blank is probably hindsight: profiles of companies that went quiet were never filled in."""
    c = tables.companies
    funded = c[c["company_id"].isin(tables.rounds["company_id"])]
    fill = {k: funded[k].replace("unknown", None).mode().iloc[0] for k in ("category", "country")}
    return replace(tables, companies=c.assign(**{k: c[k].replace("unknown", None).fillna(v)
                                                 for k, v in fill.items()}))


VARIANTS = {
    "As in the plan": (lambda t: t, 24),
    "Equity rounds only (no debt, grants)": (equity_only, 24),
    "Rounds within 30 days merged": (merge_close_rounds, 24),
    "Companies with undated exits removed*": (drop_undated_exits, 24),
    "Blank sector and country hidden": (hide_blanks, 24),
    "12-month horizon": (lambda t: t, 12),
}


def run_sensitivity(tables: Tables, n_boot: int = N_BOOT) -> pd.DataFrame:
    out = []
    for name, (change, horizon) in VARIANTS.items():
        t = change(tables)
        folds, data = development_data(t, horizon)
        # The same three test years for every horizon.
        folds = [f for f in folds if f.test_cutoff.year in (2007, 2008, 2009)]
        preds, _ = ladder_predictions(t, data, folds, numeric=FINAL_NUMERIC, categorical=FINAL_CATEGORICAL,
                                      rungs=(FINAL_MODEL,), horizon=horizon)
        ci = intervals(replicate(preds, [FINAL_MODEL], n_boot=n_boot))
        ci = ci[(ci["fold"] == "mean") & ci["metric"].isin(["average_precision", "roc_auc", "base_rate"])]
        out.append(ci.assign(variant=name, horizon=horizon, n=len(preds)))
    return pd.concat(out, ignore_index=True).drop(columns=["fold", "model"])


def track_record_check(tables: Tables, data: pd.DataFrame, folds, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Does the investor track record still help if only rounds on file at the cutoff can be counted?

    The feature uses rounds *dated* before the cutoff, some of which were typed in later. Here the model is
    trained as usual, and at test time the history is limited to rounds already recorded. Exits have no
    recording date in the data used here, so they still count by event date. Training is not limited,
    because nothing at all was on file at the first training cutoffs; this may overstate the loss.
    """
    track = CANDIDATES["investor_track_record"][0]
    base = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
    full = [*NUMERIC_FEATURES, *track, *CATEGORICAL_FEATURES]
    out = []
    for f in folds:
        train, test = rows(data, f.train_cutoffs), rows(data, [f.test_cutoff]).reset_index(drop=True)
        view = view_before(tables, f.test_cutoff)
        recorded = view.rounds.loc[view.rounds["recorded_at"] < f.test_cutoff, "round_id"]
        seen = replace(view, investments=view.investments[view.investments["round_id"].isin(recorded)])
        then = extra_features(seen, pd.Index(test["company_id"]))[track].reset_index(drop=True)
        plain = logistic(NUMERIC_FEATURES, CATEGORICAL_FEATURES).fit(train[base], train["y"])
        rich = logistic([*NUMERIC_FEATURES, *track], CATEGORICAL_FEATURES).fit(train[full], train["y"])
        limited = test.assign(**{c: then[c] for c in track})
        p = test[["company_id", "cutoff", "y"]].assign(
            base=plain.predict_proba(test[base])[:, 1], dated=rich.predict_proba(test[full])[:, 1],
            recorded=rich.predict_proba(limited[full])[:, 1])
        on_file = record_group(tables, p)["all_on_file"].to_numpy()
        for who, keep in (("everyone", slice(None)), ("company and all its rounds on file", on_file)):
            reps = replicate(p[keep], ["base", "dated", "recorded"], n_boot=n_boot)
            for history, frame in (("dated", test), ("recorded", limited)):
                out.append({"year": f.test_cutoff.year, "companies": who, "n": len(p[keep]),
                            "history": history, "missing": frame.loc[keep, track[0]].isna().mean(),
                            **difference(reps, history, "base")})
    return pd.DataFrame(out)
