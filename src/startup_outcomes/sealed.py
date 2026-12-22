"""The sealed test: the 31 December 2010 cutoff, scored once with everything already frozen.

This is the only module that may pass `unseal=True`. On real data it refuses to run a second time: the
result file is the record. A re-run needs a written bug-fix reason, which is stored in the result.
"""

from __future__ import annotations

import pandas as pd

from .analysis import record_group, subgroup_scores
from .bootstrap import N_BOOT, difference, intervals, precision_at_prevalence, replicate
from .calibrate import calibrated_predictions, reliability_table
from .decompose import LEARNERS
from .evaluate import panel
from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from .final import FINAL_CATEGORICAL, FINAL_MODEL, FINAL_NUMERIC
from .ingest import Tables
from .labels import HORIZON_MONTHS, usable_cutoffs
from .ladder import RUNGS, ladder_predictions, rows
from .provenance import RESULTS, save_result, stamp
from .registry import load_dataset
from .splits import Fold, SealedError, seal, walk_forward, yearly_cutoffs

RESULT = "sealed_test"
MARKET_BASE_RATE = 0.019  # VCBench (arXiv 2509.14448), for its own, much rarer, definition of success


def sealed_fold(tables: Tables) -> Fold:
    fold = seal(walk_forward(usable_cutoffs(tables, yearly_cutoffs(2005, 2011))))[1]
    if fold is None:
        raise SealedError("This dataset has no usable cutoff on the sealed date.")
    return fold


def score(tables: Tables, n_boot: int = N_BOOT) -> dict:
    """Fit on the training cutoffs, score the sealed cutoff. Call through `run_once`."""
    fold = sealed_fold(tables)
    data = panel(tables, [*fold.train_cutoffs, fold.test_cutoff], HORIZON_MONTHS, extras=True, unseal=True)
    preds, chosen = ladder_predictions(tables, data, [fold], numeric=FINAL_NUMERIC,
                                       categorical=FINAL_CATEGORICAL)
    cal = calibrated_predictions(data, [fold], FINAL_MODEL, FINAL_NUMERIC, FINAL_CATEGORICAL)
    preds["calibrated"] = cal["calibrated"].to_numpy()
    # The decomposition's own models (default settings, base features), for the last bars of that figure.
    feats = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
    train, test = rows(data, fold.train_cutoffs), rows(data, [fold.test_cutoff])
    default = {f"default_{name}": make for name, make in LEARNERS.items()}
    for name, make in default.items():
        m = make(NUMERIC_FEATURES, CATEGORICAL_FEATURES).fit(train[feats], train["y"])
        preds[name] = m.predict_proba(test[feats])[:, 1]

    models = [*RUNGS, "calibrated", *default]
    reps = replicate(preds, models, n_boot=n_boot)
    ci = intervals(reps)
    flags = record_group(tables, preds)
    return {
        "final_model": FINAL_MODEL, "features": [*FINAL_NUMERIC, *FINAL_CATEGORICAL],
        "test_cutoff": fold.test_cutoff, "train_cutoffs": [str(c.date()) for c in fold.train_cutoffs],
        "n": len(preds), "positives": int(preds["y"].sum()), "n_train": len(train),
        "metrics": ci[ci["fold"] == "mean"].drop(columns="fold"),
        "steps": pd.DataFrame([{"model": a, "than": b, **difference(reps, a, b)} for a, b in
                               [("logistic", "base_rate"), ("boosting", "logistic"),
                                ("hazard", "logistic"),
                                ("default_boosting", "default_logistic")]]),
        "chosen": chosen.assign(params=chosen["params"].astype(str)),
        "reliability_raw": reliability_table(preds["y"], preds[FINAL_MODEL]),
        "reliability_calibrated": reliability_table(preds["y"], preds["calibrated"]),
        "record_groups": subgroup_scores(preds, FINAL_MODEL, {c: flags[c] for c in flags}, n_boot),
        "at_market_base_rate": precision_at_prevalence(preds["y"], preds[FINAL_MODEL], MARKET_BASE_RATE),
        "n_boot": n_boot,
    }


def default_scores(result: dict) -> dict[str, tuple[float, float, float]]:
    """ROC AUC (estimate, low, high) of the decomposition's two default models on the sealed test."""
    m = pd.DataFrame(result["metrics"]).query("metric == 'roc_auc'").set_index("model")
    return {k: tuple(m.loc[f"default_{k}", ["estimate", "lo", "hi"]].astype(float)) for k in LEARNERS}


def run_once(dataset_id: str, n_boot: int = N_BOOT, *, bugfix: str | None = None) -> dict:
    """Score the sealed test if it has never been scored; otherwise return the recorded result."""
    from .provenance import load_result

    s = stamp(dataset_id)
    done = (RESULTS / f"{RESULT}.json").exists()
    if done and not s["synthetic"] and not bugfix:
        return load_result(RESULT, dataset_id)
    if not s["synthetic"] and "uncommitted" in s["commit"]:
        raise SealedError("Commit the code first: the sealed result must name the commit it was run on.")
    result = score(load_dataset(dataset_id), n_boot)
    save_result(RESULT, {**result, "bugfix_rerun": bugfix}, dataset_id,
                source="notebooks/07_sealed_test.ipynb")
    return load_result(RESULT, dataset_id)
