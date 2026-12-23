"""How much of the naive score survives each fix?

All steps after the replication are scored on the same rows (companies at risk at the development
test cutoffs) with the same learner, so a change in the score comes from the fix and not from a
different test set. This module reads leaky columns on purpose; its leaky cells are explanations,
never results. The sealed cutoff is never touched here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import permutations, product

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

from .bootstrap import N_BOOT, intervals, replicate
from .evaluate import panel
from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, features_from_view, view_before
from .ingest import Tables
from .labels import HORIZON_MONTHS, usable_cutoffs
from .ladder import differences_by_fold
from .models import SEED, boosting, logistic
from .naive import NAIVE_FEATURES, naive_frame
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
SAME_SIZE = "by_company_same_size"
# And a check: walk-forward by company folds, so no company is ever scored by a model that saw it in an
# earlier year. (Simply dropping the test year's companies from training would leave only companies that
# had already exited or closed, which is survivorship bias in reverse.)
NEW_COMPANIES = "walk_forward_new_companies"
CONTROLS = (SAME_SIZE, NEW_COMPANIES)
LEARNERS = {"boosting": boosting, "logistic": logistic}


@dataclass(frozen=True)
class Cell:
    features: str
    label: str
    split: str
    learner: str = "boosting"

    @property
    def key(self) -> str:
        return f"{self.features}|{self.label}|{self.split}|{self.learner}"


PATH = [
    ("Leaky features, final-status label, random split", Cell("snapshot", "final_status", "random_rows")),
    ("+ features as of the cutoff", Cell("as_of_cutoff", "final_status", "random_rows")),
    ("+ 24-month outcome label", Cell("as_of_cutoff", "window", "random_rows")),
    ("+ no company in both train and test", Cell("as_of_cutoff", "window", "by_company")),
    ("Walk-forward in time instead", Cell("as_of_cutoff", "window", "walk_forward")),
]

# The path above also changes the question, which hides part of the loss: the 24-month label is easier to
# rank. This one asks the study's own question throughout. (Added after the third review.)
SAME_QUESTION = [
    ("Features from the end of the data, random split", Cell("snapshot", "window", "random_rows")),
    ("+ features as of the cutoff", Cell("as_of_cutoff", "window", "random_rows")),
    *PATH[3:],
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
    elif cell.split == NEW_COMPANIES:
        groups = list(GroupKFold(5, shuffle=True, random_state=SEED).split(X, groups=data["company_id"]))
        pairs = [(np.intersect1d(train, np.flatnonzero(data["cutoff"].isin(f.train_cutoffs))),
                  np.intersect1d(test, np.flatnonzero(data["cutoff"] == f.test_cutoff)))
                 for f in folds for train, test in groups]
    elif cell.split == SAME_SIZE:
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
        model = LEARNERS[cell.learner](numeric, categorical).fit(X.iloc[train], y.iloc[train])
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


def replication(tables: Tables) -> pd.DataFrame:
    """The public-notebook recipe with the decomposition's own learners: snapshot features, final status,
    one row per company, random folds. Five folds instead of one 80/20 split, so that every company is
    scored once and the result does not hang on one lucky split."""
    df = naive_frame(tables).reset_index(drop=True)
    out = df[["company_id", "y"]].assign(cutoff="random folds")
    for name, make in LEARNERS.items():
        for train, test in StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, df["y"]):
            m = make(NAIVE_FEATURES, []).fit(df[NAIVE_FEATURES].iloc[train], df["y"].iloc[train])
            out.loc[test, name] = m.predict_proba(df[NAIVE_FEATURES].iloc[test])[:, 1]
    return out


def _summary(d: pd.Series) -> dict[str, float]:
    lo, hi = np.quantile(d[d.index >= 0], [0.025, 0.975])
    return {"estimate": float(d.loc[-1]), "lo": float(lo), "hi": float(hi)}


def decompose(tables: Tables, *, first=2005, last=2011, n_boot: int = N_BOOT) -> dict:
    """Run the whole grid for both learners. Returns the path, the grid, controls and shares lost."""
    folds = development_folds(tables, first, last)
    data = leaky_panel(tables, folds)
    cells = [Cell(f, y, s, m) for m in LEARNERS for f in FEATURE_SETS for y in LABELS for s in SPLITS]
    cells += [Cell("as_of_cutoff", "window", s, m) for m in LEARNERS for s in CONTROLS]
    scores = pd.DataFrame({c.key: cell_predictions(data, folds, c) for c in cells})
    data = pd.concat([data, scores], axis=1)
    test = data[data["cutoff"].isin([f.test_cutoff for f in folds])]
    reps = replicate(test, [c.key for c in cells], y={c.key: LABELS[c.label] for c in cells},
                     n_boot=n_boot)
    kept = ["roc_auc", "average_precision", "base_rate"]
    ci = intervals(reps)
    grid = ci[(ci["fold"] == "mean") & ci["metric"].isin(kept)]
    grid = grid.drop(columns="fold").rename(columns={"model": "cell"}).reset_index(drop=True)
    grid[["features", "label", "split", "learner"]] = grid["cell"].str.split("|", expand=True)

    naive = replication(tables)
    naive_reps = replicate(naive, list(LEARNERS), n_boot=n_boot)
    ci = intervals(naive_reps)
    ci = ci[(ci["fold"] == "mean") & ci["metric"].isin(kept)]
    steps = [ci.rename(columns={"model": "learner"}).assign(step="Public-notebook replication", order=0)]
    for i, (name, c) in enumerate(PATH, start=1):
        for m in LEARNERS:
            key = replace(c, learner=m).key
            steps.append(grid[grid["cell"] == key].assign(step=name, order=i))
    path = pd.concat(steps)[["order", "step", "learner", "metric", "estimate", "lo", "hi"]]

    def wide(r):
        r = r[(r["fold"] == "mean") & (r["metric"] == "roc_auc")]
        return r.pivot(index="replicate", columns="model", values="value")

    auc, start = wide(reps), wide(naive_reps)
    shares, lost, controls = [], [], []
    for m in LEARNERS:
        value = {}
        for f, y, s in product((0, 1), repeat=3):
            fixed = frozenset(n for n, on in (("features", f), ("label", y), ("split", s)) if on)
            value[fixed] = auc[Cell("as_of_cutoff" if f else "snapshot", "window" if y else "final_status",
                                    "walk_forward" if s else "random_rows", m).key]
        for name, d in shapley(value, ("features", "label", "split")).items():
            shares.append({"learner": m, "fix": name, **_summary(d)})

        leaky, honest = auc[replace(PATH[0][1], learner=m).key], auc[replace(PATH[-1][1], learner=m).key]
        lost.append({"from": f"{m}, leaky, same rows", "to": f"{m}, honest",
                     **_summary((leaky - honest) / (leaky - 0.5))})
        # That share also changes the label on the way. This one keeps the recipe's own label at both ends.
        own = auc[Cell("as_of_cutoff", "final_status", "walk_forward", m).key]
        lost.append({"from": f"{m}, leaky, same rows and final-status label",
                     "to": f"{m}, honest, final-status label", **_summary((leaky - own) / (leaky - 0.5))})

        def col(features, label, split, learner=m):
            return auc[Cell(features, label, split, learner).key]

        by_company = col("as_of_cutoff", "window", "by_company")
        same_size = col("as_of_cutoff", "window", SAME_SIZE)
        rows = {
            "Same features, measured at the end instead of at the cutoff":
                col("same_at_snapshot", "final_status", "random_rows")
                - col("as_of_cutoff", "final_status", "random_rows"),
            "Walk-forward step, part due to fewer training rows": by_company - same_size,
            "Walk-forward step, part not explained by training size": same_size - honest,
            "Walk-forward, gain from having seen the same company earlier":
                honest - col("as_of_cutoff", "window", NEW_COMPANIES),
        }
        controls += [{"learner": m, "difference": k, **_summary(d)} for k, d in rows.items()]
        asked = auc[replace(SAME_QUESTION[0][1], learner=m).key]
        lost.append({"from": f"{m}, leaky, same rows and 24-month label", "to": f"{m}, honest",
                     **_summary((asked - honest) / (asked - 0.5))})
        fewer_rows = by_company - same_size
        lost.append({"from": f"{m}, leaky, same rows and 24-month label",
                     "to": f"{m}, honest, without the part due to fewer training rows",
                     **_summary((asked - honest - fewer_rows) / (asked - 0.5))})
    # Some companies are in both test sets, so treating the two sets of draws as independent is
    # approximate here. The same-rows shares above are properly paired.
    best_naive = max(LEARNERS, key=lambda m: start.loc[-1, m])
    def gap(frame, a, b):
        return _summary(frame[a] - frame[b])

    lead = [{"step": "Public-notebook replication", **gap(start, "boosting", "logistic")}]
    lead += [{"step": name, **gap(auc, *(replace(c, learner=m).key for m in ("boosting", "logistic")))}
             for name, c in PATH]
    control = Cell("as_of_cutoff", "window", SAME_SIZE)
    lead.append({"step": "Control: any year, but as few training rows as walk-forward",
                 **gap(auc, *(replace(control, learner=m).key for m in ("boosting", "logistic")))})
    by_year = differences_by_fold(reps, *(replace(PATH[-1][1], learner=m).key
                                          for m in ("boosting", "logistic")))
    finals = {m: auc[replace(PATH[-1][1], learner=m).key] for m in LEARNERS}
    best_honest = max(LEARNERS, key=lambda m: finals[m].loc[-1])
    a, b = start[best_naive], finals[best_honest]
    lost.append({"from": f"best replication ({best_naive})", "to": f"best honest ({best_honest})",
                 **_summary((a - b) / (a - 0.5))})
    same = pd.concat([grid[grid["cell"] == replace(c, learner=m).key].assign(step=name, order=i)
                      for i, (name, c) in enumerate(SAME_QUESTION) for m in LEARNERS])
    return {"path": path.reset_index(drop=True),
            "same_question": same[["order", "step", "learner", "metric", "estimate", "lo", "hi"]],
            "skill_lost": pd.DataFrame(lost), "grid": grid,
            "shapley": pd.DataFrame(shares), "controls": pd.DataFrame(controls),
            "boosting_lead": pd.DataFrame(lead), "boosting_lead_by_year": by_year,
            "test_cutoffs": [f.test_cutoff for f in folds], "n_test_rows": len(test),
            "n_test_companies": int(test["company_id"].nunique()), "n_replication": len(naive),
            "n_boot": n_boot}


def with_interval(df: pd.DataFrame, digits: int = 3, value: str = "estimate") -> pd.Series:
    """Estimate and 95% interval as text."""
    return pd.Series([f"{e:.{digits}f} ({a:.{digits}f} to {b:.{digits}f})" for e, a, b in
                      zip(df[value], df["lo"], df["hi"], strict=True)], index=df.index)


def path_table(result: dict, metric: str = "roc_auc", path: str = "path") -> pd.DataFrame:
    """One row per step, one column per learner, with intervals. `path` may be "same_question"."""
    p = pd.DataFrame(result[path]).query("metric == @metric")
    wide = p.assign(text=with_interval(p)).pivot(index=["order", "step"], columns="learner", values="text")
    return wide.reset_index("order", drop=True)[list(LEARNERS)].rename_axis(columns=None)
