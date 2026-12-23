"""Questions a reader will ask, answered on the development folds.

Added after the sealed test had been read, so nothing here changes the model, the plan or the sealed result.
`sealed_extras` describes the predictions that the sealed run saved. It fits and tunes nothing.
Does the model beat a one-column rule? What does it predict: the next round or the exit? Why did the ranking
of the two learners change from year to year?
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold

from .base_rates import STAGE_ORDER, STAGES, UNKNOWN_STAGE
from .bootstrap import N_BOOT, difference, intervals, replicate
from .decompose import FEATURE_SETS, LABELS, LEARNERS, SAME_QUESTION, _summary, cell_predictions, leaky_panel
from .features import features_as_of
from .ingest import Tables
from .labels import HORIZON_MONTHS, window_end
from .ladder import MAKERS, ladder_predictions, rows
from .models import SEED
from .splits import Fold, walk_forward

# Column and direction. Each rule sorts companies by one thing an analyst could look up.
RULES = {"Sort by total raised": ("log_total_raised", 1), "Sort by last round size": ("log_last_round", 1),
         "Sort by most recent round": ("months_since_last_round", -1),
         "Sort by number of investors": ("n_investors", 1), "Sort by stage": ("max_stage", 1)}
OUTCOMES = {"y": "Any event (the study's label)", "y_round": "New round", "y_exit": "Acquired or listed"}
SHOWN = ["average_precision", "roc_auc", "top_decile_lift", "base_rate"]


def add_rules(data: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """One score column per rule. A missing value ranks in the middle of its year, not at the bottom."""
    d = preds.merge(data[["company_id", "cutoff", *{c for c, _ in RULES.values()}]], how="left",
                    on=["company_id", "cutoff"], validate="one_to_one")
    for name, (column, sign) in RULES.items():
        score = sign * d[column]
        d[name] = score.fillna(score.groupby(d["cutoff"]).transform("median"))
    return d


def split_outcomes(tables: Tables, frame: pd.DataFrame, horizon: int = HORIZON_MONTHS) -> pd.DataFrame:
    """The two halves of the label, in the same window: a new round, and an acquisition or listing."""
    kinds = {"y_round": tables.rounds, "y_exit": pd.concat([tables.acquisitions, tables.ipos])}
    out = pd.DataFrame(0, index=frame.index, columns=list(kinds))
    for t, g in frame.groupby("cutoff"):
        for name, events in kinds.items():
            inside = events[(events["date"] >= t) & (events["date"] < window_end(t, horizon))]
            out.loc[g.index, name] = g["company_id"].isin(inside["company_id"]).astype(int)
    return out


def _mean(reps: pd.DataFrame) -> pd.DataFrame:
    ci = intervals(reps)
    return ci[(ci["fold"] == "mean") & ci["metric"].isin(SHOWN)].drop(columns="fold")


def against_rules(data: pd.DataFrame, preds: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    d = add_rules(data, preds)
    reps = replicate(d, ["logistic", "boosting", *RULES], n_boot=n_boot)
    lead = [{"than": r, "metric": m, **difference(reps, "logistic", r, m)}
            for r in RULES for m in ("average_precision", "roc_auc")]
    return {"scores": _mean(reps), "lead": pd.DataFrame(lead)}


def by_outcome(tables: Tables, data: pd.DataFrame, folds: list[Fold], preds: pd.DataFrame, numeric,
               categorical, n_boot: int = N_BOOT) -> dict:
    """The same scores judged on each half of the label, and logistic regression trained for exits alone."""
    d = add_rules(data, preds)
    d = d.join(split_outcomes(tables, d))
    exits = data.assign(y=split_outcomes(tables, data)["y_exit"])
    own, _ = ladder_predictions(tables, exits, folds, numeric=numeric, categorical=categorical,
                                rungs=("logistic",))
    d = d.merge(own[["company_id", "cutoff", "logistic"]].rename(columns={"logistic": "trained_on_exits"}),
                on=["company_id", "cutoff"], validate="one_to_one")
    models = ["logistic", "Sort by total raised"]
    parts, lead = [], []
    for y, name in OUTCOMES.items():
        shown = models + ["trained_on_exits"] * (y == "y_exit")
        reps = replicate(d, shown, y=y, n_boot=n_boot)
        parts.append(_mean(reps).assign(outcome=name))
        lead += [{"outcome": name, "model": m, "metric": k, **difference(reps, m, models[1], k)}
                 for m in shown if m != models[1] for k in ("average_precision", "roc_auc")]
    return {"scores": pd.concat(parts, ignore_index=True), "lead": pd.DataFrame(lead)}


def midyear(tables: Tables, day: str = "06-30", first: int = 2005, last: int = 2009,
            n_boot: int = N_BOOT) -> dict:
    """The fixed-question comparison again, asked on 30 June instead of 31 December.

    The first and the last step only. Test years stop in 2009. The last label window runs to 30 June 2011, so
    it overlaps the sealed one, which had been read before this was written; nothing is chosen here."""
    folds = walk_forward([pd.Timestamp(f"{y}-{day}") for y in range(first, last + 1)])
    data = leaky_panel(tables, folds)
    cells = {(m, end): replace(SAME_QUESTION[i][1], learner=m)
             for m in LEARNERS for end, i in (("leaky", 0), ("honest", -1))}
    for (m, end), cell in cells.items():
        data[f"{m}, {end}"] = cell_predictions(data, folds, cell)
    test = data[data["cutoff"].isin([f.test_cutoff for f in folds])]
    reps = replicate(test, [f"{m}, {end}" for m, end in cells], n_boot=n_boot)
    auc = reps[(reps["metric"] == "roc_auc") & (reps["fold"] == "mean")]
    auc = auc.pivot(index="replicate", columns="model", values="value")
    lost = []
    for m in LEARNERS:
        leaky, honest = auc[f"{m}, leaky"], auc[f"{m}, honest"]
        lost.append({"learner": m, **_summary((leaky - honest) / (leaky - 0.5))})
    return {"cutoffs": [str(f.test_cutoff.date()) for f in folds], "n": len(test), "scores": _mean(reps),
            "skill_lost": pd.DataFrame(lost)}


RECENCY = ["Last round under 12 months ago", "Last round 12 to 24 months ago",
           "Last round over 24 months ago"]


def groups_known_then(known: pd.DataFrame) -> pd.DataFrame:
    """Stage and time since the last round, both as of the cutoff."""
    stage = known["max_stage"].map(STAGES).fillna(UNKNOWN_STAGE)
    recency = pd.cut(known["months_since_last_round"], [-np.inf, 12, 24, np.inf], labels=RECENCY, right=False)
    return known[["company_id", "cutoff"]].assign(stage=stage, recency=recency.astype(object))


def within_groups(known: pd.DataFrame, preds: pd.DataFrame, n_boot: int = N_BOOT, min_events: int = 20,
                  scores=("logistic", "boosting", "Sort by most recent round", "Sort by total raised")):
    """The same predictions scored inside each group, and the model's paired lead over each rule there.

    A missing amount ranks in the middle of its group, not of everyone. Groups with too few events in a year
    (private equity) are left out."""
    d = preds.merge(groups_known_then(known), on=["company_id", "cutoff"], validate="one_to_one")
    parts, lead = [], []
    for column, order in (("stage", STAGE_ORDER), ("recency", RECENCY)):
        for name in order:
            g = d[d[column] == name]
            events = g.groupby("cutoff")["y"].agg(["sum", "size"])
            if len(events) < d["cutoff"].nunique() or events["sum"].min() < min_events:
                continue
            reps = replicate(add_rules(known, g), list(scores), n_boot=n_boot)
            parts.append(_mean(reps).assign(group=name, n=len(g)))
            lead += [{"group": name, "than": r, **difference(reps, "logistic", r, "roc_auc")}
                     for r in scores if r in RULES]
    return {"scores": pd.concat(parts, ignore_index=True), "lead": pd.DataFrame(lead)}


def refit_spread(data: pd.DataFrame, folds: list[Fold], repeats: int = 20, seed: int = SEED) -> pd.DataFrame:
    """How much the first and the last bar of the fixed-question path move when the models are fitted again.

    Honest: training companies drawn with replacement. Leaky: another random split. Mean ROC AUC of the test
    years; the test companies stay the same throughout."""
    rng, out = np.random.default_rng(seed), []
    tests = [np.flatnonzero(data["cutoff"] == f.test_cutoff) for f in folds]

    def score(cell, pairs) -> float:
        numeric, categorical = FEATURE_SETS[cell.features]
        X, y, p = data[[*numeric, *categorical]], data[LABELS[cell.label]], np.full(len(data), np.nan)
        for train, test in pairs:
            m = LEARNERS[cell.learner](numeric, categorical).fit(X.iloc[train], y.iloc[train])
            p[test] = m.predict_proba(X.iloc[test])[:, 1]
        return float(np.mean([roc_auc_score(y.iloc[t], p[t]) for t in tests]))

    for repeat in range(repeats):
        honest = []
        for f, test in zip(folds, tests, strict=True):
            train = np.flatnonzero(data["cutoff"].isin(f.train_cutoffs))
            rows_of = pd.Series(train).groupby(data["company_id"].to_numpy()[train]).agg(list)
            drawn = rows_of.iloc[rng.integers(0, len(rows_of), len(rows_of))]
            honest.append((np.concatenate(drawn.to_list()), test))
        leaky = list(KFold(5, shuffle=True, random_state=seed + 1 + repeat).split(data))
        for m in LEARNERS:
            out.append({"learner": m, "repeat": repeat,
                        "leaky": score(replace(SAME_QUESTION[0][1], learner=m), leaky),
                        "honest": score(replace(SAME_QUESTION[-1][1], learner=m), honest)})
    return pd.DataFrame(out)


def spread_summary(spread: pd.DataFrame) -> pd.DataFrame:
    s = spread.assign(lost=(spread["leaky"] - spread["honest"]) / (spread["leaky"] - 0.5))
    long = s.melt(["learner", "repeat"], ["leaky", "honest", "lost"], "what")
    g = long.groupby(["what", "learner"])["value"]
    return pd.DataFrame({"estimate": g.mean(), "lo": g.quantile(0.025), "hi": g.quantile(0.975),
                         "refits": g.size()}).reset_index()


def learning_curve(data: pd.DataFrame, fold: Fold, numeric, categorical, sizes=(1500, 3000, 6000),
                   repeats: int = 20) -> pd.DataFrame:
    """Both learners on one test year, trained on random sets of companies of growing size.

    Default settings, so only the number of rows changes. The last point uses all training rows."""
    feats = [*numeric, *categorical]
    train, test = rows(data, fold.train_cutoffs), rows(data, [fold.test_cutoff])
    ids, rng, out = train["company_id"].unique(), np.random.default_rng(SEED), []
    for repeat in range(repeats):
        place = train["company_id"].map(pd.Series(rng.permutation(len(ids)), index=ids))
        shuffled = train.assign(place=place).sort_values(["place", "cutoff"])
        sizes_now = [s for s in sizes if s < len(train)] + ([len(train)] if repeat == 0 else [])
        for size in sizes_now:
            part = shuffled.iloc[:size]
            for name, make in MAKERS.items():
                p = make(numeric, categorical).fit(part[feats], part["y"]).predict_proba(test[feats])[:, 1]
                out.append({"rows": size, "repeat": repeat, "model": name,
                            "average_precision": average_precision_score(test["y"], p),
                            "roc_auc": roc_auc_score(test["y"], p)})
    return pd.DataFrame(out)


def curve_summary(curve: pd.DataFrame, metric: str = "roc_auc") -> pd.DataFrame:
    """Mean and the middle 95% of draws, per size, for each learner and for boosting minus logistic."""
    wide = curve.pivot(index=["rows", "repeat"], columns="model", values=metric)
    wide["boosting minus logistic"] = wide["boosting"] - wide["logistic"]
    g = wide.melt(ignore_index=False, value_name="v").groupby(["rows", "model"])["v"]
    return pd.DataFrame({"estimate": g.mean(), "lo": g.quantile(0.025), "hi": g.quantile(0.975),
                         "draws": g.size()}).reset_index()


def sealed_extras(tables: Tables, saved: pd.DataFrame, n_boot: int = N_BOOT) -> pd.DataFrame:
    """The saved sealed predictions beside a one-column rule, and without companies whose sector or country is
    blank (a blank is probably hindsight). No model is fitted."""
    t = pd.Timestamp(saved["cutoff"].iloc[0])
    known = features_as_of(tables, t).reset_index().assign(cutoff=t)
    d = add_rules(known, saved.assign(cutoff=t)).merge(known[["company_id", "category", "country"]],
                                                       on="company_id", validate="one_to_one")
    blank = (d["category"] == "unknown") | (d["country"] == "unknown")
    parts = []
    for name, g in (("Everyone", d), ("Sector and country filled in", d[~blank]),
                    ("Sector or country blank", d[blank])):
        if g["y"].nunique() < 2:
            continue  # nothing to rank, for example no blanks in synthetic data
        scores = ["logistic", "boosting", *(RULES if name == "Everyone" else [])]
        parts.append(_mean(replicate(g, scores, n_boot=n_boot)).assign(companies=name, n=len(g)))
    return pd.concat(parts, ignore_index=True)
