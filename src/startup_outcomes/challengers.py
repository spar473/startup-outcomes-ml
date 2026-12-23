"""Two newer models on the development folds: CatBoost and the tabular foundation model TabICLv2.

They were added after the sealed test, so they are judged on 2007 to 2009 only and choose nothing. Both need
the optional `challengers` extra. TabICLv2 also downloads its weights (Hugging Face, `jingang/TabICL`) on
first use; the data stays on this machine.
"""

from __future__ import annotations

import hashlib
import warnings
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .bootstrap import N_BOOT, difference, intervals, replicate
from .ladder import rows, tune
from .models import SEED
from .registry import SYNTHETIC
from .splits import Fold

CHECKPOINT = "tabicl-classifier-v2-20260212.ckpt"
REFERENCES = ("logistic", "boosting")
SEEDS = tuple(SEED + i for i in range(5))


def catboost(numeric, categorical, seed: int = SEED, **params):
    """Library defaults unless tuned. Categories are passed as they are, without one-hot columns."""
    from catboost import CatBoostClassifier

    return CatBoostClassifier(cat_features=list(categorical), random_seed=seed, verbose=False,
                              allow_writing_files=False, **params)


def tabicl(numeric, categorical, seed: int = SEED):
    """Pretrained: `fit` stores the training rows, and `predict` reads them as context.

    On its defaults a missing number becomes the training mean, without the flag that logistic
    regression gets."""
    # Said once here instead of on every call: sector and country reach the model as plain numbers, one per
    # name. TabICL warns that columns with more than 40 names may do better with another encoding.
    warnings.filterwarnings("ignore", message=".*cardinality above 40.*")
    warnings.filterwarnings("ignore", message="IProgress not found.*")
    from tabicl import TabICLClassifier

    return TabICLClassifier(checkpoint_version=CHECKPOINT, random_state=seed)


MAKERS = {"catboost": catboost, "tabicl": tabicl}
SEARCH_SPACE = {"catboost": {"depth": [4, 6], "iterations": [300, 1000]}}  # TabICLv2 is not tuned
# Synthetic runs only check that the code works, so they grow a few small trees once.
QUICK = {"seeds": SEEDS[:1], "space": {"catboost": {"depth": [2, 3], "iterations": [20]}},
         "defaults": {"catboost": {"iterations": 20}}}


def available(dataset_id: str) -> list[str]:
    """Both models on real data, or an error. Synthetic runs only check the code, so they take CatBoost if it
    is installed and never download weights."""
    if dataset_id == SYNTHETIC:
        return ["catboost"] if find_spec("catboost") else []
    if missing := [m for m in MAKERS if not find_spec(m)]:
        raise ImportError(f"{', '.join(missing)} not installed: python -m pip install -e \".[challengers]\"")
    return list(MAKERS)


def predictions(data: pd.DataFrame, folds: list[Fold], numeric, categorical, names, *, seeds=SEEDS,
                makers=None, space=None, defaults=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Out-of-time predictions with the first seed, the settings, and mean average precision per seed."""
    makers, space, defaults = makers or MAKERS, space or SEARCH_SPACE, defaults or {}
    feats, preds, chosen, spread = [*numeric, *categorical], [], [], []
    for fold in folds:
        train, test = rows(data, fold.train_cutoffs), rows(data, [fold.test_cutoff])
        out = test[["company_id", "cutoff", "y"]].copy()
        for name in names:
            params, table = {}, pd.DataFrame()
            if name in space:
                params, table = tune(data, fold, name, numeric, categorical, make=makers[name],
                                     space=space[name])
            params = params or defaults.get(name, {})
            chosen.append({"test_cutoff": fold.test_cutoff, "model": name, "training_rows": len(train),
                           "tuned": not table.empty, "params": str(params or "defaults")})
            for i, seed in enumerate(seeds):
                m = makers[name](numeric, categorical, seed=seed, **params).fit(train[feats], train["y"])
                p = np.asarray(m.predict_proba(test[feats]), dtype=float)[:, 1]
                spread.append({"model": name, "seed": seed, "ap": average_precision_score(test["y"], p)})
                if i == 0:
                    out[name] = p
        preds.append(out)
    per_seed = pd.DataFrame(spread, columns=["model", "seed", "ap"]).groupby(["model", "seed"])["ap"].mean()
    return pd.concat(preds, ignore_index=True), pd.DataFrame(chosen), per_seed.reset_index()


def compare(preds: pd.DataFrame, names, n_boot: int = N_BOOT) -> dict:
    """Metrics of every model, and each new one minus each reference: per year and on average."""
    models = [*REFERENCES, *names]
    reps = replicate(preds, models, n_boot=n_boot)
    leads = [{"model": a, "than": b, "fold": "Mean" if f == "mean" else str(pd.Timestamp(f).year),
              "metric": metric, **difference(reps, a, b, metric, f)}
             for a in ("boosting", *names) for b in REFERENCES if a != b
             for metric in ("average_precision", "roc_auc", "brier") for f in reps["fold"].unique()]
    return {"metrics": intervals(reps), "leads": pd.DataFrame(leads), "n_boot": n_boot}


def clearly_better(result: dict, model: str, than: str = "logistic") -> bool:
    """The rule in the plan: the interval of the mean difference in average precision is above zero."""
    d = pd.DataFrame(result["leads"])
    d = d[(d["model"] == model) & (d["than"] == than) & (d["fold"] == "Mean")
          & (d["metric"] == "average_precision")]
    if len(d) != 1:
        raise KeyError(f"No single comparison of {model} with {than}")
    return bool(d["lo"].iloc[0] > 0)


def used(names) -> dict[str, str]:
    """Versions, and the hash of the TabICLv2 weights that were read."""
    out = {p: metadata.version(p) for p in names}
    if "tabicl" in names:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download("jingang/TabICL", CHECKPOINT, local_files_only=True))
        out |= {"torch": metadata.version("torch"), "tabicl_checkpoint": CHECKPOINT,
                "tabicl_checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return out
