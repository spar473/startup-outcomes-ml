"""The sealed test: the 31 December 2010 cutoff, scored once with everything already frozen.

This is the only module that may pass `unseal=True`. On real data it refuses to run a second time: the
result file is the record. Predictions are written to the git-ignored outputs folder before any metric is
computed, and their hash is stored in the result, so that every metric can be traced to one set of
predictions. A re-run needs a written bug-fix reason and never replaces the first result.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from .analysis import gap_to_everyone, record_group, subgroup_scores
from .bootstrap import N_BOOT, difference, intervals, precision_at_prevalence, replicate
from .calibrate import calibrated_predictions, reliability_table
from .decompose import LEARNERS
from .evaluate import panel
from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from .final import FINAL_CATEGORICAL, FINAL_MODEL, FINAL_NUMERIC
from .ingest import Tables
from .labels import HORIZON_MONTHS, usable_cutoffs
from .ladder import RUNGS, ladder_predictions, rows
from .provenance import RESULTS, SCRATCH, load_result, save_result, stamp
from .registry import REPO, load_dataset
from .splits import Fold, SealedError, seal, walk_forward, yearly_cutoffs

RESULT = "sealed_test"
GROUPS = ["added_later", "on_file", "all_on_file"]
DEFAULTS = [f"default_{name}" for name in LEARNERS]
MODELS = [*RUNGS, "calibrated", *DEFAULTS]
MARKET_BASE_RATE = 0.019  # VCBench (arXiv 2509.14448), for its own, much rarer, definition of success


def sealed_fold(tables: Tables) -> Fold:
    fold = seal(walk_forward(usable_cutoffs(tables, yearly_cutoffs(2005, 2011))))[1]
    if fold is None:
        raise SealedError("This dataset has no usable cutoff on the sealed date.")
    return fold


def predict(tables: Tables, fold: Fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit every frozen model on the fold's training cutoffs. Returns (predictions, chosen settings).

    A development fold can be passed to rehearse the whole path without touching the sealed year."""
    data = panel(tables, [*fold.train_cutoffs, fold.test_cutoff], HORIZON_MONTHS, extras=True, unseal=True)
    preds, chosen = ladder_predictions(tables, data, [fold], numeric=FINAL_NUMERIC,
                                       categorical=FINAL_CATEGORICAL)
    cal = calibrated_predictions(data, [fold], FINAL_MODEL, FINAL_NUMERIC, FINAL_CATEGORICAL)
    preds["calibrated"] = cal["calibrated"].to_numpy()
    # The decomposition's own models (default settings, base features), for the last bars of that figure.
    feats = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
    train, test = rows(data, fold.train_cutoffs), rows(data, [fold.test_cutoff])
    for name, make in LEARNERS.items():
        m = make(NUMERIC_FEATURES, CATEGORICAL_FEATURES).fit(train[feats], train["y"])
        preds[f"default_{name}"] = m.predict_proba(test[feats])[:, 1]
    return preds.join(record_group(tables, preds)[GROUPS]), chosen


def summarise(preds: pd.DataFrame, chosen: pd.DataFrame, fold: Fold, n_boot: int = N_BOOT) -> dict:
    """Every reported number, from the predictions alone."""
    reps = replicate(preds, MODELS, n_boot=n_boot)
    ci = intervals(reps)
    pairs = [("logistic", "base_rate", ["average_precision", "brier"]),
             ("boosting", "logistic", ["average_precision", "roc_auc"]),
             ("hazard", "logistic", ["average_precision", "roc_auc"]),
             ("default_boosting", "default_logistic", ["average_precision", "roc_auc"]),
             ("calibrated", "logistic", ["brier", "average_precision", "roc_auc"])]
    masks = {g: preds[g] for g in GROUPS}
    enough = {g: m for g, m in masks.items() if 0 < preds.loc[m, "y"].sum() < m.sum()}
    curve = []
    for name in ("logistic", "boosting"):
        precision, recall, _ = precision_recall_curve(preds["y"], preds[name])
        depths = (0.05, 0.1, 0.25, 0.5, 0.75, 1.0)
        at = {r: float(np.interp(r, recall[::-1], precision[::-1])) for r in depths}
        curve += [{"model": name, "recall": r, "precision": v} for r, v in at.items()]
    return {
        "final_model": FINAL_MODEL, "features": [*FINAL_NUMERIC, *FINAL_CATEGORICAL],
        "test_cutoff": fold.test_cutoff, "train_cutoffs": [str(c.date()) for c in fold.train_cutoffs],
        "n": len(preds), "positives": int(preds["y"].sum()),
        "metrics": ci[ci["fold"] == "mean"].drop(columns="fold"),
        "steps": pd.DataFrame([{"model": a, "than": b, "metric": k, **difference(reps, a, b, k)}
                               for a, b, ks in pairs for k in ks]),
        "chosen": chosen.assign(params=chosen["params"].astype(str)),
        "mean_predicted": {k: float(preds[k].mean()) for k in (FINAL_MODEL, "calibrated")},
        "reliability_raw": reliability_table(preds["y"], preds[FINAL_MODEL]),
        "reliability_calibrated": reliability_table(preds["y"], preds["calibrated"]),
        "precision_at_recall": pd.DataFrame(curve),
        "record_groups": subgroup_scores(preds, FINAL_MODEL, masks, n_boot, show_small=True),
        "record_gaps": gap_to_everyone(preds, FINAL_MODEL, enough, n_boot=n_boot).query("year == 'Mean'"),
        "at_market_base_rate": precision_at_prevalence(preds["y"], preds[FINAL_MODEL], MARKET_BASE_RATE),
        "n_boot": n_boot,
    }


def score(tables: Tables, n_boot: int = N_BOOT) -> dict:
    """Predict and summarise the sealed cutoff. On real data call `run_once` instead."""
    fold = sealed_fold(tables)
    return summarise(*predict(tables, fold), fold, n_boot)


def default_scores(result: dict) -> dict[str, tuple[float, float, float]]:
    """ROC AUC (estimate, low, high) of the decomposition's two default models on the sealed test."""
    m = pd.DataFrame(result["metrics"]).query("metric == 'roc_auc'").set_index("model")
    return {k: tuple(m.loc[f"default_{k}", ["estimate", "lo", "hi"]].astype(float)) for k in LEARNERS}


def calibration_title(result: dict) -> str:
    """States what happened, whichever way it went."""
    gap = result["mean_predicted"][result["final_model"]] - result["positives"] / result["n"]
    cal = result["mean_predicted"]["calibrated"] - result["positives"] / result["n"]
    word = "about right" if abs(gap) < 0.01 else "too optimistic" if gap > 0 else "too pessimistic"
    return (f"Sealed test: raw scores are {word} ({100 * gap:+.0f} points on average), "
            f"calibrated ones {100 * cal:+.0f}")


def _uncommitted() -> str:
    """What differs from the last commit anywhere in the repository; an error if git cannot say."""
    done = subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True)
    return "git is not available" if done.returncode else done.stdout.strip()


def _keep(preds: pd.DataFrame, name: str, folder: Path) -> str:
    """Write the predictions outside version control and return their SHA-256."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}_predictions.csv"
    preds.to_csv(path, index=False, lineterminator="\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def saved_predictions(dataset_id: str) -> pd.DataFrame:
    """The predictions of the recorded sealed run, checked against the hash in the result."""
    result = load_result(RESULT, dataset_id)
    folder = "synthetic-results" if result["provenance"]["synthetic"] else "sealed"
    path = SCRATCH / folder / f"{RESULT}_predictions.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != result["predictions_sha256"]:
        raise SealedError(f"{path.name} is not the file that the sealed result was computed from.")
    return pd.read_csv(path)


def run_once(dataset_id: str, n_boot: int = N_BOOT, *, bugfix: str | None = None) -> dict:
    """Score the sealed test if it has never been scored; otherwise return the recorded result."""
    s = stamp(dataset_id)
    folder, name = SCRATCH / "sealed", RESULT
    if s["synthetic"]:
        folder, name = SCRATCH / "synthetic-results", RESULT
    else:
        earlier = len(list(RESULTS.glob(f"{RESULT}*.json")))
        if earlier and not bugfix:
            return load_result(RESULT, dataset_id)
        if (folder / "started.json").exists() and not bugfix:
            raise SealedError("A sealed run was started but left no result. Find out why, then pass "
                              "`bugfix`.")
        if s["commit"] == "unknown" or (left := _uncommitted()):
            raise SealedError("Commit everything first: the sealed result must name the exact commit it was "
                              f"run on. Not committed: {'unknown' if s['commit'] == 'unknown' else left}")
        if earlier:
            name = f"{RESULT}_rerun{earlier}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "started.json").write_text(json.dumps(s | {"bugfix": bugfix}), encoding="utf-8")
    tables = load_dataset(dataset_id)
    fold = sealed_fold(tables)
    preds, chosen = predict(tables, fold)
    digest = _keep(preds, name, folder)
    result = summarise(preds, chosen, fold, n_boot)
    save_result(name, {**result, "predictions_sha256": digest, "bugfix_rerun": bugfix}, dataset_id,
                source="notebooks/07_sealed_test.ipynb")
    return load_result(name, dataset_id)
