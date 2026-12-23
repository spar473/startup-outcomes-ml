"""The honest model ladder: nested, time-ordered tuning and a discrete-time hazard rung."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .bootstrap import N_BOOT, difference, intervals, replicate
from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from .features_extra import CANDIDATES
from .ingest import Tables
from .labels import HORIZON_MONTHS, window_end
from .models import BaseRate, boosting, logistic
from .splits import Fold, walk_forward

# Small on purpose, and recorded here. Every combination is judged only inside the training cutoffs.
SEARCH_SPACE = {
    "logistic": {"C": [0.01, 0.1, 1.0]},
    "boosting": {"max_leaf_nodes": [7, 15], "min_samples_leaf": [20, 100], "max_iter": [100, 300]},
}
MAKERS = {"logistic": logistic, "boosting": boosting}
HAZARD_STEP_MONTHS = 6
RUNGS = ["base_rate", "logistic", "boosting", "hazard"]


def rows(data: pd.DataFrame, cutoffs) -> pd.DataFrame:
    return data[data["cutoff"].isin(list(cutoffs))]


def tune(data: pd.DataFrame, fold: Fold, name: str, numeric, categorical,
         horizon: int = HORIZON_MONTHS, *, make=None, space=None) -> tuple[dict, pd.DataFrame]:
    """Best parameters by walk-forward average precision inside the fold's training cutoffs.

    `make` and `space` default to the ladder's own learner and search space of that name.
    Returns ({}, empty) when the 24-month gap leaves no inner fold; the defaults are then used."""
    inner = walk_forward(fold.train_cutoffs, horizon)
    if not inner:
        return {}, pd.DataFrame()
    make, space = make or MAKERS[name], space or SEARCH_SPACE[name]
    scores = []
    for combo in product(*space.values()):
        params = dict(zip(space, combo, strict=True))
        ap = []
        for f in inner:
            tr, va = rows(data, f.train_cutoffs), rows(data, [f.test_cutoff])
            m = make(numeric, categorical, **params).fit(tr[[*numeric, *categorical]], tr["y"])
            ap.append(average_precision_score(va["y"], m.predict_proba(va[[*numeric, *categorical]])[:, 1]))
        scores.append({**params, "inner_ap": float(np.mean(ap))})
    table = pd.DataFrame(scores)
    best = table.loc[table["inner_ap"].idxmax(), list(space)].to_dict()
    ints = {k for k, v in space.items() if isinstance(v[0], int)}
    return {k: int(v) if k in ints else float(v) for k, v in best.items()}, table


def hazard_rows(tables: Tables, data: pd.DataFrame, cutoffs, horizon: int = HORIZON_MONTHS,
                step: int = HAZARD_STEP_MONTHS) -> pd.DataFrame:
    """One row per company, cutoff and 6-month interval until the event, closure or the horizon.

    Only whole label windows are used, as for every other model, so no interval of a training cutoff
    reaches past the test cutoff."""
    events = pd.concat([tables.rounds, tables.acquisitions, tables.ipos])[["company_id", "date"]]
    closed = tables.companies[["company_id", "closed_at"]].dropna()
    parts = []
    for t in map(pd.Timestamp, cutoffs):
        block = rows(data, [t])
        ids = pd.Index(block["company_id"])
        inside = events[(events["date"] >= t) & (events["date"] < window_end(t, horizon))]
        event = inside.groupby("company_id")["date"].min().reindex(ids)
        shut = closed[(closed["closed_at"] >= t)].set_index("company_id")["closed_at"].reindex(ids)
        for k in range(horizon // step):
            lo, hi = window_end(t, k * step), window_end(t, (k + 1) * step)
            alive = ~(event < lo).to_numpy() & ~(shut < lo).to_numpy()
            hit = ((event >= lo) & (event < hi)).to_numpy().astype(int)
            parts.append(block[alive].assign(interval=f"i{k}", event=hit[alive]))
    return pd.concat(parts, ignore_index=True)


def hazard_predictions(tables: Tables, data: pd.DataFrame, fold: Fold, numeric, categorical, C: float,
                       horizon: int = HORIZON_MONTHS) -> np.ndarray:
    """P(event within the horizon) = 1 - product of (1 - hazard) over the intervals."""
    train = hazard_rows(tables, data, fold.train_cutoffs, horizon)
    test = rows(data, [fold.test_cutoff])
    cats = [*categorical, "interval"]
    model = logistic(numeric, cats, C=C).fit(train[[*numeric, *cats]], train["event"])
    survive = np.ones(len(test))
    for k in range(horizon // HAZARD_STEP_MONTHS):
        X = test.assign(interval=f"i{k}")[[*numeric, *cats]]
        survive *= 1 - model.predict_proba(X)[:, 1]
    return 1 - survive


def ladder_predictions(tables: Tables, data: pd.DataFrame, folds: list[Fold], *,
                       numeric=NUMERIC_FEATURES, categorical=CATEGORICAL_FEATURES,
                       rungs=tuple(RUNGS), horizon: int = HORIZON_MONTHS):
    """Out-of-time predictions, one column per rung, and the parameters chosen in each fold."""
    numeric, categorical = list(numeric), list(categorical)
    feats = [*numeric, *categorical]
    preds, chosen = [], []
    for fold in folds:
        train, test = rows(data, fold.train_cutoffs), rows(data, [fold.test_cutoff])
        out = test[["company_id", "cutoff", "y"]].copy()
        best: dict[str, dict] = {}
        for name in ("logistic", "boosting"):
            if name in rungs or (name == "logistic" and "hazard" in rungs):
                best[name], table = tune(data, fold, name, numeric, categorical, horizon)
                chosen.append({"test_cutoff": fold.test_cutoff, "model": name,
                               "tuned": not table.empty, "params": best[name] or "defaults"})
        if "base_rate" in rungs:
            out["base_rate"] = BaseRate().fit(train, train["y"]).predict_proba(test)[:, 1]
        for name in ("logistic", "boosting"):
            if name in rungs:
                m = MAKERS[name](numeric, categorical, **best[name]).fit(train[feats], train["y"])
                out[name] = m.predict_proba(test[feats])[:, 1]
        if "hazard" in rungs:
            C = best["logistic"].get("C", 1.0)
            out["hazard"] = hazard_predictions(tables, data, fold, numeric, categorical, C, horizon)
        preds.append(out)
    return pd.concat(preds, ignore_index=True), pd.DataFrame(chosen)


def compare(preds: pd.DataFrame, rungs=tuple(RUNGS), n_boot: int = N_BOOT) -> dict:
    """Every metric with intervals, and each rung against the one below it on average precision."""
    reps = replicate(preds, list(rungs), n_boot=n_boot)
    steps = [{"model": b, "than": a, **difference(reps, b, a)}
             for a, b in zip(rungs[:-1], rungs[1:], strict=True)]
    if "hazard" in rungs and "logistic" in rungs:
        steps.append({"model": "hazard", "than": "logistic", **difference(reps, "hazard", "logistic")})
    out = {"metrics": intervals(reps), "steps": pd.DataFrame(steps), "n_boot": n_boot}
    if {"boosting", "logistic"} <= set(rungs):
        out["boosting_minus_logistic"] = differences_by_fold(reps, "boosting", "logistic")
    return out


def differences_by_fold(reps: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Paired difference in each test year and on average, for both ranking metrics."""
    return pd.DataFrame([{"fold": "Mean" if f == "mean" else str(pd.Timestamp(f).year), "metric": metric,
                          **difference(reps, a, b, metric, f)}
                         for metric in ("average_precision", "roc_auc") for f in reps["fold"].unique()])


def choose(preds: pd.DataFrame, rungs=("logistic", "boosting", "hazard"), n_boot: int = N_BOOT) -> str:
    """The rule fixed in the plan: move up only when the interval of the difference is above zero."""
    reps = replicate(preds, list(rungs), n_boot=n_boot)
    best = rungs[0]
    for r in rungs[1:]:
        if difference(reps, r, best)["lo"] > 0:
            best = r
    return best


def feature_trials(data: pd.DataFrame, folds: list[Fold], n_boot: int = N_BOOT) -> pd.DataFrame:
    """Each candidate group added on its own to the base features, for both learners.

    Default settings throughout, so the only thing that changes is the features. The paired
    difference in mean average precision decides; `keep` means its interval is above zero."""
    out = []
    for name, make in MAKERS.items():
        frame = rows(data, [f.test_cutoff for f in folds])[["company_id", "cutoff", "y"]].copy()
        sets = {"base": ([], [])} | CANDIDATES
        for group, (num, cat) in sets.items():
            numeric, categorical = [*NUMERIC_FEATURES, *num], [*CATEGORICAL_FEATURES, *cat]
            for f in folds:
                tr, te = rows(data, f.train_cutoffs), rows(data, [f.test_cutoff])
                m = make(numeric, categorical).fit(tr[[*numeric, *categorical]], tr["y"])
                frame.loc[te.index, group] = m.predict_proba(te[[*numeric, *categorical]])[:, 1]
        reps = replicate(frame, list(sets), n_boot=n_boot)
        for group in CANDIDATES:
            d = difference(reps, group, "base")
            out.append({"model": name, "group": group, **d, "keep": d["lo"] > 0})
    return pd.DataFrame(out)
