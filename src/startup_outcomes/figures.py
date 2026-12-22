"""Every figure in the study. Each function takes aggregates and returns a matplotlib figure."""

from __future__ import annotations

import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve

from . import viz


def _bar_labels(ax, y, values, fmt="{:.0%}", pad=0.01) -> None:
    for yi, v in zip(y, values, strict=True):
        ax.text(v + pad, yi, fmt.format(v), va="center", fontsize=9, color=viz.INK)


def late_records(df: pd.DataFrame, dataset_id: str):
    """Share of the study population not yet in Crunchbase at each cutoff."""
    fig, ax = viz.subplots(8, 4)
    x = df["cutoff"].astype(str)
    ax.bar(x, df["company_added_later"], color=viz.LEAKY, width=0.6)
    for i, r in enumerate(df.itertuples()):
        ax.text(i, r.company_added_later + 0.015, f"{r.company_added_later:.0%}", ha="center", fontsize=9.5)
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel("Cutoff (31 December)")
    ax.set_ylabel("Share of at-risk companies")
    ax.grid(axis="x", visible=False)
    worst = df.iloc[0]
    viz.titled(fig, "Most companies in the early years were added to Crunchbase after the fact",
               dataset_id, f"Companies whose record was created on or after the cutoff; "
               f"n = {int(worst.at_risk):,} ({worst.cutoff:.0f}) to {int(df.iloc[-1].at_risk):,} "
               f"({df.iloc[-1].cutoff:.0f}).")
    return fig


def missing_fields(df: pd.DataFrame, dataset_id: str, n_companies: int, n_rounds: int):
    fig, ax = viz.subplots(8, 3.6)
    d = df.sort_values("missing_share")
    y = range(len(d))
    ax.barh(y, d["missing_share"], color=viz.HONEST, height=0.6)
    ax.set_yticks(list(y), d["field"])
    _bar_labels(ax, y, d["missing_share"], pad=0.006)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlim(0, max(0.05, d["missing_share"].max() * 1.15))
    ax.set_xlabel("Share missing or uninformative")
    ax.grid(axis="y", visible=False)
    viz.titled(fig, "Investors and round stage are the biggest gaps", dataset_id,
               f"{n_companies:,} funded companies, {n_rounds:,} dated rounds.")
    return fig


def naive_choices(df: pd.DataFrame, dataset_id: str):
    """ROC AUC of the leaky models for two definitions of failure."""
    d = df[df["metric"] == "roc_auc"]
    fig, axes = viz.subplots(8.5, 3.6, ncols=2, sharex=True, sharey=True)
    names = {"logistic": "Logistic regression", "random_forest": "Random forest",
             "boosting": "Gradient boosting"}
    heads = {"all": "Acquired or IPO vs everyone else", "resolved": "Acquired or IPO vs closed only"}
    for ax, (variant, head) in zip(axes, heads.items(), strict=True):
        g = d[d["variant"] == variant].set_index("model").loc[list(names)]
        y = range(len(g))
        viz.whiskers(ax, list(y), g["estimate"], g["lo"], g["hi"], viz.LEAKY, horizontal=True)
        for yi, r in zip(y, g.itertuples(), strict=True):
            ax.text(r.estimate, yi + 0.17, f"{r.estimate:.2f}", ha="center", fontsize=9)
        ax.set_yticks(list(y), list(names.values()))
        ax.set_ylim(-0.5, 2.6)
        ax.set_title(f"{head}\n(test n = {int(g['n_test'].iloc[0]):,})", fontsize=9.5, loc="left")
        ax.set_xlabel("ROC AUC (0.5 = chance)")
        ax.grid(axis="y", visible=False)
    axes[0].set_xlim(0.5, 1.0)
    top = d["estimate"].max()
    viz.titled(fig, f"Copying the usual shortcuts gives a ROC AUC of up to {top:.2f}", dataset_id,
               "Leaky replication, random 80/20 split. Dots are estimates, lines are 95% bootstrap "
               "intervals.")
    return fig


def survivorship(df: pd.DataFrame, dataset_id: str):
    d = df[df["metric"] == "precision"].set_index("population")
    base = df[df["metric"] == "base_rate"].set_index("population")["estimate"]
    names = {"success923": "The 923-company file\n(acquired or closed only)",
             "resolved": "Other companies\nwith a known ending",
             "all_funded": "All other funded\ncompanies"}
    fig, ax = viz.subplots(8, 4.2)
    for x, key in enumerate(names):
        r = d.loc[key]
        colour = viz.GREY if key == "all_funded" else viz.LEAKY
        ax.bar(x, r["estimate"], color=colour, width=0.55)
        ax.vlines(x, r["lo"], r["hi"], color=viz.INK, linewidth=1.5)
        ax.hlines(base[key], x - 0.275, x + 0.7, color=viz.INK, linestyle=(0, (3, 2)), linewidth=1.5)
        ax.text(x, r["hi"] + 0.02, f"{r['estimate']:.0%}", ha="center", fontsize=11, fontweight="bold")
        ax.text(x + 0.49, base[key] - 0.02, f"base rate {base[key]:.0%}", va="top", ha="center",
                fontsize=8.5, color=viz.MUTED)
    ax.set_xticks(range(3), [f"{v}\nn = {int(d.loc[k, 'n']):,}" for k, v in names.items()])
    ax.set_xlim(-0.5, 2.85)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylabel("Precision of 'success' calls")
    ax.grid(axis="x", visible=False)
    a, b = d.loc["success923", "estimate"], d.loc["all_funded", "estimate"]
    viz.titled(fig, f"Leaving out operating companies turns {b:.0%} precision into {a:.0%}", dataset_id,
               "One model trained on the 923-company file. Bars: precision at a 0.5 cut-off, 95% intervals.")
    return fig


def decomposition(path: pd.DataFrame, dataset_id: str, n_rows: int, n_companies: int,
                  sealed: dict | None = None, share: dict | None = None):
    """The headline: ROC AUC after each fix, drawn as skill above chance."""
    d = path[path["metric"] == "roc_auc"].sort_values("order")
    rows = [(r.step, r.estimate, r.lo, r.hi) for r in d.itertuples()]
    if sealed:
        rows.append(("Sealed test: 2010 cutoff, scored once", sealed["estimate"], sealed["lo"], sealed["hi"]))
    honest_from = 5
    fig, ax = viz.subplots(9.5, 0.55 * len(rows) + 1.9)
    for i, (_, est, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, est - 0.5, left=0.5, height=0.62, color=viz.HONEST if i >= honest_from else viz.LEAKY)
        ax.hlines(y, lo, hi, color=viz.INK, linewidth=1.5)
        ax.text(hi + 0.006, y, f"{est:.2f}", va="center", fontsize=10.5, fontweight="bold")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], color=viz.INK)
    ax.set_xlim(0.5, max(r[3] for r in rows) + 0.05)
    ax.set_xlabel("ROC AUC (0.5 = chance)")
    ax.grid(axis="y", visible=False)
    naive, honest = rows[0][1], rows[honest_from][1]
    keys = [Patch(color=viz.LEAKY, label="Still leaking"), Patch(color=viz.HONEST, label="Honest")]
    ax.legend(handles=keys, loc="lower right", bbox_to_anchor=(1, 1), ncols=2, fontsize=9)
    detail = f" ({share['lo']:.0%} to {share['hi']:.0%})" if share else ""
    lost = share["estimate"] if share else (naive - honest) / (naive - 0.5)
    viz.titled(fig, f"{lost:.0%} of the naive skill does not survive an honest test",
               dataset_id, f"Same gradient boosting throughout. After the first bar, all steps score "
               f"the same {n_rows:,} rows ({n_companies:,} companies). Black lines: 95% intervals. Skill is "
               f"ROC AUC above 0.5; share lost {lost:.0%}{detail}.")
    return fig


def label_and_features(grid: pd.DataFrame, dataset_id: str, n_rows: int):
    """Same split (walk-forward), every combination of features and label."""
    d = grid[(grid["metric"] == "roc_auc") & (grid["split"] == "random_rows")
             & grid["features"].isin(["snapshot", "as_of_cutoff"])]
    fig, ax = viz.subplots(8, 3.4)
    labels = {"window": "Raises, is acquired or\ngoes public in 24 months",
              "final_status": "Acquired or IPO by\nthe end of the data"}
    for y, (label, _) in enumerate(labels.items()):
        g = d[d["label"] == label].set_index("features")["estimate"]
        ax.plot([g["as_of_cutoff"], g["snapshot"]], [y, y], color=viz.GRID, linewidth=5, zorder=1)
        for key, colour in (("as_of_cutoff", viz.HONEST), ("snapshot", viz.LEAKY)):
            r = d[(d["label"] == label) & (d["features"] == key)].iloc[0]
            viz.whiskers(ax, y, r["estimate"], r["lo"], r["hi"], colour, horizontal=True,
                         label={"as_of_cutoff": "Features as of the cutoff",
                                "snapshot": "Features from the final snapshot"}[key] if y == 0 else None)
            ax.text(r["estimate"], y + 0.17, f"{r['estimate']:.2f}", ha="center", fontsize=9.5)
    ax.set_yticks([0, 1], list(labels.values()), color=viz.INK)
    ax.set_ylim(-0.5, 1.6)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("ROC AUC (0.5 = chance)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, fontsize=9)
    viz.titled(fig, "Leaky features help most when the label is 'raises again'", dataset_id,
               f"Gradient boosting, random row split, {n_rows:,} test rows. Lines: 95% intervals.")
    return fig


def fold_scores(ci: pd.DataFrame, dataset_id: str, title: str, n_rows: int,
                rungs=("base_rate", "logistic", "boosting", "hazard")):
    """Average precision by test year for each rung, with the mean of the years on the right."""
    d = ci[ci["metric"] == "average_precision"]
    folds = [f for f in d["fold"].unique() if f != "mean"]
    ticks = [*[str(pd.Timestamp(f).year) for f in folds], "Mean"]
    fig, ax = viz.subplots(8.5, 4.4)
    for j, rung in enumerate(rungs):
        x = [i + (j - (len(rungs) - 1) / 2) * 0.16 for i in range(len(folds) + 1)]
        g = d[d["model"] == rung].set_index("fold").loc[[*folds, "mean"]]
        viz.whiskers(ax, x, g["estimate"], g["lo"], g["hi"], viz.MODEL_COLOURS[rung],
                     label=viz.MODEL_NAMES[rung], marker=viz.MODEL_MARKERS[rung])
    ax.axvline(len(folds) - 0.5, color="#BDBDBD", linewidth=1)
    ax.set_xticks(range(len(ticks)), ticks)
    ax.set_xlabel("Test cutoff (31 December)")
    ax.set_ylabel("Average precision (higher is better)")
    ax.set_ylim(0.2, max(0.65, d["hi"].max() + 0.03))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=4, fontsize=9, handletextpad=0.2)
    viz.titled(fig, title, dataset_id,
               f"Development folds, {n_rows:,} test rows. Lines: 95% bootstrap intervals over companies.")
    return fig


def precision_recall(preds: pd.DataFrame, dataset_id: str, title: str, rungs=("logistic", "boosting")):
    """Precision-recall curves by test year, with the base rate."""
    years = sorted(preds["cutoff"].unique())
    fig, axes = viz.subplots(9.5, 3.9, ncols=len(years), sharey=True, squeeze=False)
    for ax, t in zip(axes[0], years, strict=True):
        g = preds[preds["cutoff"] == t]
        for rung in rungs:
            p, r, _ = precision_recall_curve(g["y"], g[rung])
            keep = r > 0.01  # the first few companies make the left edge jump
            ax.plot(r[keep], p[keep], color=viz.MODEL_COLOURS[rung], label=viz.MODEL_NAMES[rung])
        base = g["y"].mean()
        ax.axhline(base, color=viz.GREY, linestyle=(0, (4, 3)), linewidth=1.5)
        ax.text(0.02, base - 0.02, f"base rate {base:.0%}", va="top", fontsize=8.5, color=viz.MUTED)
        ax.set_title(f"{pd.Timestamp(t).year} (n = {len(g):,})", fontsize=10, loc="left")
        ax.set_xlabel("Recall")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0][0].set_ylabel("Precision")
    axes[0][-1].legend(loc="upper right", fontsize=8.5)
    viz.titled(fig, title, dataset_id, "Development folds, one panel per test cutoff.")
    return fig


def feature_trials(df: pd.DataFrame, dataset_id: str, title: str, n_rows: int):
    names = {"investor_track_record": "Investor track record", "round_velocity": "Round velocity",
             "region": "Region", "market_group": "Grouped market", "first_round": "First round type, size"}
    fig, ax = viz.subplots(8.5, 3.9)
    order = list(names)[::-1]
    for j, rung in enumerate(("boosting", "logistic")):
        g = df[df["model"] == rung].set_index("group").loc[order]
        viz.whiskers(ax, [i + (j - 0.5) * 0.24 for i in range(len(order))], g["estimate"], g["lo"], g["hi"],
                     viz.MODEL_COLOURS[rung], horizontal=True, label=viz.MODEL_NAMES[rung],
                     marker=viz.MODEL_MARKERS[rung])
    ax.axvline(0, color=viz.INK, linewidth=1)
    ax.set_yticks(range(len(order)), [names[g] for g in order], color=viz.INK)
    ax.set_xlabel("Change in mean average precision when the group is added")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, fontsize=9)
    viz.titled(fig, title, dataset_id, f"Each group added alone to the base features, {n_rows:,} test rows. "
               "Lines: 95% intervals of the paired difference.")
    return fig


def reliability(tables: dict[str, dict[str, pd.DataFrame]], dataset_id: str, title: str, n_rows: int):
    """Reliability curves per test year, before and after isotonic calibration."""
    fig, axes = viz.subplots(9.8, 4.3, ncols=len(tables), sharey=True, sharex=True, squeeze=False)
    for ax, (year, pair) in zip(axes[0], tables.items(), strict=True):
        ax.plot([0, 1], [0, 1], color=viz.INK, linewidth=1, linestyle=(0, (4, 3)))
        for key, colour, label in (("raw", viz.GREY, "As fitted"),
                                   ("calibrated", viz.HONEST, "After isotonic calibration")):
            t = pair[key]
            ax.vlines(t["predicted"], t["lo"], t["hi"], color=colour, linewidth=1.5)
            ax.plot(t["predicted"], t["observed"], color=colour, marker="o", markersize=5, linewidth=1.5,
                    label=label)
        ax.set_title(f"{year} (n = {int(pair['raw']['n'].sum()):,})", fontsize=10, loc="left")
        ax.set_xlabel("Predicted probability")
        ax.set_xlim(0, 0.95)
        ax.set_ylim(0, 0.95)
        ax.set_aspect("equal")
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0][0].set_ylabel("Observed share with an event")
    axes[0][0].text(0.93, 0.80, "perfect", rotation=45, fontsize=8.5, color=viz.MUTED, ha="right", va="top")
    axes[0][-1].legend(loc="upper left", fontsize=8.5)
    viz.titled(fig, title, dataset_id, f"Equal-count bins, {n_rows:,} rows. Below the diagonal means the "
               "model is too optimistic. Lines: 95% Wilson intervals.")
    return fig


FEATURE_NAMES = {
    "log_total_raised": "Total raised so far", "log_last_round": "Size of last round",
    "category": "Category", "amount_missing_share": "Share of rounds with no amount",
    "age_months": "Company age", "country": "Country", "investor_max_companies": "Best investor: companies",
    "investor_max_exits": "Best investor: exits seen", "n_rounds": "Number of rounds",
    "months_since_first_round": "Time since first round", "max_stage": "Highest stage",
    "n_investors": "Number of investors", "months_since_last_round": "Time since last round",
}


def importance(df: pd.DataFrame, dataset_id: str, title: str, n_rows: int):
    d = df.iloc[::-1]
    y = list(range(len(d)))
    fig, ax = viz.subplots(8.5, 0.32 * len(d) + 1.6)
    ax.barh(y, d["drop"], color=viz.HONEST, height=0.62)
    ax.hlines(y, d["lo"], d["hi"], color=viz.INK, linewidth=1.3)
    ax.set_yticks(y, [FEATURE_NAMES.get(f, f) for f in d["feature"]], color=viz.INK)
    ax.set_xlabel("Drop in average precision when the feature is shuffled")
    ax.grid(axis="y", visible=False)
    viz.titled(fig, title, dataset_id, f"Permutation importance, development folds, {n_rows:,} test rows. "
               "Lines: range over 20 shuffles.")
    return fig


def group_scores(blocks: dict[str, pd.DataFrame], dataset_id: str, title: str, detail: str,
                 reference: float | None = None, metric: str = "roc_auc", labels: dict | None = None,
                 colour: str = viz.HONEST):
    """Dot and interval per subgroup, in named blocks, with n and the event rate beside each."""
    items = [(block, r) for block, df in blocks.items() for r in df[df["metric"] == metric].itertuples()]
    base = {(b, r.group): r.estimate for b, df in blocks.items()
            for r in df[df["metric"] == "base_rate"].itertuples()}
    many = len(blocks) > 1
    fig, ax = viz.subplots(9, 0.3 * (len(items) + (len(blocks) if many else 0)) + 1.9)
    y, ticks, names = 0, [], []
    for i, (block, r) in enumerate(items):
        if many and (i == 0 or items[i - 1][0] != block):
            ticks.append(y)
            names.append(block.upper())
            y -= 1
        viz.whiskers(ax, y, r.estimate, r.lo, r.hi, colour, horizontal=True)
        rate = base[(block, r.group)]
        ax.text(1.01, y, f"n = {r.n:,}, event rate {rate:.0%}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8.5, color=viz.MUTED)
        ticks.append(y)
        names.append((labels or {}).get(r.group, r.group))
        y -= 1
    if reference is not None:
        ax.axvline(reference, color=viz.INK, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(reference, 0.85, f" everyone {reference:.2f}", fontsize=8.5, color=viz.MUTED, va="center")
    ax.set_yticks(ticks, names, color=viz.INK)
    ax.set_ylim(y + 0.4, 1.3)
    ax.set_xlabel({"roc_auc": "ROC AUC (0.5 = chance)"}.get(metric, metric))
    ax.grid(axis="y", visible=False)
    viz.titled(fig, title, dataset_id, detail)
    return fig
