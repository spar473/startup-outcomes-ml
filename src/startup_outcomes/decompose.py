"""How much of the naive score survives each fix?

All steps after the replication are scored on the same rows (companies at risk at the development
test cutoffs) with the same learner, so a change in the score comes from the fix and not from a
different test set. This module reads leaky columns on purpose; its leaky cells are explanations,
never results. The sealed cutoff is never touched here.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from .bootstrap import N_BOOT, intervals, replicate
from .evaluate import panel
from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, features_from_view, view_before
from .ingest import Tables
from .labels import HORIZON_MONTHS, usable_cutoffs
from .models import SEED, boosting
from .naive import NAIVE_FEATURES, naive_frame, naive_predictions
from .splits import Fold, seal, walk_forward, yearly_cutoffs

FEATURE_SETS = {
    "snapshot": (NAIVE_FEATURES, []),
    "same_at_snapshot": ([f"end_{c}" for c in NUMERIC_FEATURES], [f"end_{c}" for c in CATEGORICAL_FEATURES]),
    "as_of_cutoff": (NUMERIC_FEATURES, CATEGORICAL_FEATURES),
}
LABELS = {"final_status": "y_final", "window": "y"}
SPLITS = ("random_rows", "by_company", "walk_forward")
# A control, not a step: other companies from any year, but only as many training rows as walk-forward
# has. It separates "trained on the past" from "trained on less".
SIZE_CONTROL = "by_company_same_size"


@dataclass(frozen=True)
class Cell:
    features: str
    label: str
    split: str

    @property
    def key(self) -> str:
        return f"{self.features}|{self.label}|{self.split}"


PATH = [
    ("Leaky features, final-status label, random split", Cell("snapshot", "final_status", "random_rows")),
    ("+ features as of the cutoff", Cell("as_of_cutoff", "final_status", "random_rows")),
    ("+ 24-month outcome label", Cell("as_of_cutoff", "window", "random_rows")),
    ("+ no company in both train and test", Cell("as_of_cutoff", "window", "by_company")),
    ("+ walk-forward in time", Cell("as_of_cutoff", "window", "walk_forward")),
]


def development_folds(tables: Tables, first=2005, last=2011, horizon=HORIZON_MONTHS) -> list[Fold]:
    return seal(walk_forward(usable_cutoffs(tables, yearly_cutoffs(first, last), horizon), horizon))[0]


def leaky_panel(tables: Tables, folds: list[Fold], horizon: int = HORIZON_MONTHS) -> pd.DataFrame:
    """The honest development panel, with the leaky columns alongside."""
    cutoffs = sorted({c for f in folds for c in (*f.train_cutoffs, f.test_cutoff)})
    data = panel(tables, cutoffs, horizon)
    data = data.merge(naive_frame(tables)[["company_id", "y", *NAIVE_FEATURES]]
                      .rename(columns={"y": "y_final"}), on="company_id", how="left")
    ids = pd.Index(data["company_id"].unique(), name="company_id")
    end = features_from_view(view_before(tables, tables.data_end + pd.Timedelta(days=1)), ids)
    return data.merge(end.add_prefix("end_").reset_index(), on="company_id", how="left")


def cell_predictions(data: pd.DataFrame, folds: list[Fold], cell: Cell) -> pd.Series:
    """Out-of-sample predictions on the development test rows for one combination of choices."""
    numeric, categorical = FEATURE_SETS[cell.features]
    X, y = data[[*numeric, *categorical]], data[LABELS[cell.label]]
    if cell.split == "walk_forward":
        pairs = [(np.flatnonzero(data["cutoff"].isin(f.train_cutoffs)),
                  np.flatnonzero(data["cutoff"] == f.test_cutoff)) for f in folds]
    elif cell.split == SIZE_CONTROL:
        rng = np.random.default_rng(SEED)
        groups = list(GroupKFold(5, shuffle=True, random_state=SEED).split(X, groups=data["company_id"]))
        pairs = []
        for f in folds:
            here = np.flatnonzero(data["cutoff"] == f.test_cutoff)
            size = int(data["cutoff"].isin(f.train_cutoffs).sum())
            for train, test in groups:
                pairs.append((rng.choice(train, min(size, len(train)), replace=False),
                              np.intersect1d(test, here)))
    elif cell.split == "random_rows":
        pairs = list(KFold(5, shuffle=True, random_state=SEED).split(X))
    else:
        pairs = list(GroupKFold(5, shuffle=True, random_state=SEED).split(X, groups=data["company_id"]))
    p = pd.Series(np.nan, index=data.index)
    for train, test in pairs:
        model = boosting(numeric, categorical).fit(X.iloc[train], y.iloc[train])
        p.iloc[test] = model.predict_proba(X.iloc[test])[:, 1]
    return p


def shapley(value: dict[frozenset, np.ndarray], factors: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Average drop from fixing each factor, over every order of fixing them."""
    orders = list(permutations(factors))
    out = {f: 0.0 for f in factors}
    for order in orders:
        fixed = frozenset()
        for f in order:
            out[f] = out[f] + (value[fixed] - value[fixed | {f}]) / len(orders)
            fixed = fixed | {f}
    return out


def decompose(tables: Tables, *, first=2005, last=2011, n_boot: int = N_BOOT) -> dict:
    """Run the whole grid. Returns the path, the full grid, Shapley shares and sample sizes."""
    folds = development_folds(tables, first, last)
    data = leaky_panel(tables, folds)
    cells = [Cell(f, y, s) for f in FEATURE_SETS for y in LABELS for s in SPLITS]
    cells.append(Cell("as_of_cutoff", "window", SIZE_CONTROL))
    for c in cells:
        data[c.key] = cell_predictions(data, folds, c)
    test = data[data["cutoff"].isin([f.test_cutoff for f in folds])]
    reps = replicate(test, [c.key for c in cells], y={c.key: LABELS[c.label] for c in cells},
                     n_boot=n_boot)
    ci = intervals(reps)
    grid = ci[(ci["fold"] == "mean") & ci["metric"].isin(["roc_auc", "average_precision", "base_rate"])]
    grid = grid.drop(columns="fold").rename(columns={"model": "cell"}).reset_index(drop=True)
    grid[["features", "label", "split"]] = grid["cell"].str.split("|", expand=True)

    notebook_reps = replicate(naive_predictions(tables), ["boosting"], n_boot=n_boot)
    notebook = intervals(notebook_reps)
    notebook = notebook[(notebook["fold"] == "mean")].assign(step="Public-notebook replication", order=0)
    steps = [notebook[notebook["metric"].isin(["roc_auc", "average_precision", "base_rate"])]]
    for i, (name, c) in enumerate(PATH, start=1):
        steps.append(grid[grid["cell"] == c.key].assign(step=name, order=i))
    path = pd.concat(steps)[["order", "step", "metric", "estimate", "lo", "hi"]].reset_index(drop=True)

    auc = reps[(reps["fold"] == "mean") & (reps["metric"] == "roc_auc")]
    auc = auc.pivot(index="replicate", columns="model", values="value")
    value = {}
    for f in (0, 1):
        for y in (0, 1):
            for s in (0, 1):
                fixed = frozenset(n for n, on in (("features", f), ("label", y), ("split", s)) if on)
                c = Cell("as_of_cutoff" if f else "snapshot", "window" if y else "final_status",
                         "walk_forward" if s else "random_rows")
                value[fixed] = auc[c.key]
    shares = []
    for name, d in shapley(value, ("features", "label", "split")).items():
        lo, hi = np.quantile(d[d.index >= 0], [0.025, 0.975])
        shares.append({"fix": name, "auc_drop": float(d.loc[-1]), "lo": float(lo), "hi": float(hi)})
    # The two scores come from different test sets, so their draws are independent.
    n = notebook_reps[(notebook_reps["fold"] == "mean") & (notebook_reps["metric"] == "roc_auc")]
    n = n.set_index("replicate")["value"]
    lost = (n - auc[PATH[-1][1].key]) / (n - 0.5)
    lo, hi = np.quantile(lost[lost.index >= 0], [0.025, 0.975])
    share = {"estimate": float(lost.loc[-1]), "lo": float(lo), "hi": float(hi)}
    return {"path": path, "leaked_share": share, "grid": grid, "shapley": pd.DataFrame(shares),
            "test_cutoffs": [f.test_cutoff for f in folds], "n_test_rows": len(test),
            "n_test_companies": int(test["company_id"].nunique()), "n_boot": n_boot}


def path_table(result: dict) -> pd.DataFrame:
    """The headline table: one row per step, estimate and 95% interval as text."""
    p = result["path"]
    text = p.assign(text=[f"{e:.3f} ({a:.3f} to {b:.3f})" for e, a, b in zip(p["estimate"], p["lo"], p["hi"],
                                                                         strict=True)])
    wide = text.pivot(index=["order", "step"], columns="metric", values="text").reset_index()
    names = {"step": "Step", "roc_auc": "ROC AUC", "average_precision": "Average precision",
             "base_rate": "Base rate"}
    return wide.rename(columns=names)[list(names.values())].rename_axis(columns=None)
