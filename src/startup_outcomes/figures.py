"""Every figure in the study. Each function takes aggregates and returns a matplotlib figure."""

from __future__ import annotations

import pandas as pd
from matplotlib.lines import Line2D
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
    ax.set_yticks(list(y), d["field"], color=viz.INK)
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
    fig, ax = viz.subplots(8, 4.7)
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
    ax.set_ylabel("'Success' calls that had exited")
    ax.grid(axis="x", visible=False)
    a, b = d.loc["resolved", "estimate"], d.loc["all_funded", "estimate"]
    viz.titled(fig, f"Leave out operating companies and {a:.0%} of 'success' calls come true; "
               f"count them and it is {b:.0%}", dataset_id,
               "One model trained on the 923-company file; first bar cross-validated there. Bars: share of "
               "calls that had been acquired or listed by December 2013, with 95% intervals. "
               "Operating companies count as not successful yet.")
    return fig


def decomposition(result: dict, dataset_id: str, sealed: dict | None = None, n_sealed: int = 0):
    """The headline: ROC AUC after each fix, for a flexible and a simple learner side by side."""
    path = pd.DataFrame(result["path"]).query("metric == 'roc_auc'")
    heads = {"boosting": "Gradient boosting", "logistic": "Logistic regression"}
    steps = list(path.sort_values("order")["step"].drop_duplicates())
    names = steps + (["Sealed test (2010), scored once"] if sealed else [])
    fig, axes = viz.subplots(10.5, 0.5 * len(names) + 2.7, ncols=2, sharey=True, sharex=True)
    right = max(0.87, path["hi"].max() + 0.07)
    for ax, (learner, head) in zip(axes, heads.items(), strict=True):
        g = path[path["learner"] == learner].set_index("step").loc[steps]
        values = [*zip(g["estimate"], g["lo"], g["hi"], strict=True)] + ([sealed[learner]] if sealed else [])
        for i, (est, lo, hi) in enumerate(values):
            y = len(names) - 1 - i
            ax.barh(y, est - 0.5, left=0.5, height=0.64,
                    color=viz.HONEST if i >= len(steps) - 1 else viz.LEAKY)
            ax.hlines(y, lo, hi, color=viz.INK, linewidth=1.4)
            ax.text(hi + 0.006, y, f"{est:.3f}", va="center", fontsize=9.5, fontweight="bold")
        ax.set_yticks(range(len(names)), names[::-1], color=viz.INK)
        ax.set_xlim(0.5, right)
        ax.set_title(head, fontsize=10.5, loc="left")
        ax.set_xlabel("ROC AUC (0.5 = chance)")
        ax.grid(axis="y", visible=False)
    keys = [Patch(color=viz.LEAKY, label="Still leaking"),
            Patch(color=viz.HONEST, label="Honest about dates")]
    auc = path.set_index(["learner", "order"])["estimate"]
    learner = max(heads, key=lambda m: auc[m][0])
    honest = [auc[learner][path["order"].max()]] + ([sealed[learner][0]] if sealed else [])
    # The bars change the question on the way, so the title names the two scores and claims no leak size.
    title = (f"Removing leaks one at a time: the leaky recipe scores {auc[learner][0]:.2f}, the honest test "
             + " to ".join(f"{x:.2f}" for x in sorted(honest)))
    end = f" Sealed test: the {n_sealed:,} companies at risk in 2010." if sealed else ""
    viz.titled(fig, title, dataset_id, f"First bar: {result['n_replication']:,} companies, one row each. "
               f"Steps 2 to 6 score the same {result['n_test_rows']:,} rows ({result['n_test_companies']:,} "
               f"companies, 2007 to 2009).{end} Lines: 95% intervals from resampling test companies. Even "
               "the honest bars include companies that Crunchbase added after the cutoff.",
               legend={"handles": keys})
    return fig


def same_question(result: dict, dataset_id: str):
    """ROC AUC on the study's own question, from fully leaky to honest, on the same companies."""
    d = pd.DataFrame(result["same_question"]).query("metric == 'roc_auc'")
    lost = pd.DataFrame(result["skill_lost"]).drop_duplicates("from").set_index("from")["estimate"]
    steps = list(d.sort_values("order")["step"].drop_duplicates())
    fig, axes = viz.subplots(10.5, 4.1, ncols=2, sharey=True, sharex=True)
    heads = {"boosting": "Gradient boosting", "logistic": "Logistic regression"}
    for ax, (learner, head) in zip(axes, heads.items(), strict=True):
        g = d[d["learner"] == learner].set_index("step").loc[steps]
        for i, r in enumerate(g.itertuples()):
            y = len(steps) - 1 - i
            ax.barh(y, r.estimate - 0.5, left=0.5, height=0.62,
                    color=viz.HONEST if i == len(steps) - 1 else viz.LEAKY)
            ax.hlines(y, r.lo, r.hi, color=viz.INK, linewidth=1.4)
            ax.text(r.hi + 0.006, y, f"{r.estimate:.3f}", va="center", fontsize=9.5, fontweight="bold")
        ax.set_yticks(range(len(steps)), steps[::-1], color=viz.INK)
        ax.set_xlim(0.5, 0.95)
        ax.set_title(head, fontsize=10.5, loc="left")
        ax.set_xlabel("ROC AUC (0.5 = chance)")
        ax.grid(axis="y", visible=False)
    a, b = (lost[f"{m}, leaky, same rows and 24-month label"] for m in heads)
    keys = [Patch(color=viz.LEAKY, label="Still leaking"),
            Patch(color=viz.HONEST, label="Honest about dates")]
    title = f"Asked about 24 months, honesty costs boosting {a:.0%} of its skill, logistic {b:.0%}"
    viz.titled(fig, title, dataset_id, "Question: a new round, acquisition or listing within 24 months. "
               f"Every bar scores the same {result['n_test_rows']:,} rows, 2007 to 2009. Skill = ROC AUC "
               "above 0.5. The first bar is extreme: features read at the end of the data already "
               "include the rounds being predicted. Lines: 95% intervals over companies.",
               legend={"handles": keys})
    return fig


def label_and_features(grid: pd.DataFrame, dataset_id: str, n_rows: int):
    """Same split (random rows), every combination of features and label."""
    d = grid[(grid["metric"] == "roc_auc") & (grid["split"] == "random_rows")
             & (grid["learner"] == "boosting") & grid["features"].isin(["snapshot", "as_of_cutoff"])]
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
    viz.titled(fig, "Leaky features help most when the label includes the next round", dataset_id,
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


def by_year(d: pd.DataFrame, dataset_id: str):
    """ROC AUC of both tuned learners in each test year, the sealed one last."""
    years = list(d["year"].drop_duplicates())
    fig, ax = viz.subplots(8, 4.2)
    for j, m in enumerate(("logistic", "boosting")):
        g = d[d["model"] == m].set_index("year").loc[years]
        x = [i + (j - 0.5) * 0.18 for i in range(len(years))]
        viz.whiskers(ax, x, g["estimate"], g["lo"], g["hi"], viz.MODEL_COLOURS[m], label=viz.MODEL_NAMES[m],
                     marker=viz.MODEL_MARKERS[m])
        for xi, v in zip(x, g["estimate"], strict=True):
            ax.text(xi + (0.05 if j else -0.05), v, f"{v:.3f}", va="center", ha="left" if j else "right",
                    fontsize=9)
    ax.axvline(len(years) - 1.5, color="#BDBDBD", linewidth=1)
    ax.set_xticks(range(len(years)), [*years[:-1], f"{years[-1]}\n(sealed)"])
    ax.set_xlim(-0.5, len(years) - 0.5)
    ax.set_xlabel("Test cutoff (31 December)")
    ax.set_ylabel("ROC AUC (0.5 = chance)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, fontsize=9, handletextpad=0.2)
    b = d[d["model"] == "boosting"]["estimate"]
    title = f"Boosting scores {b.min():.2f} to {b.max():.2f}, depending on the test year"
    viz.titled(fig, title, dataset_id, "Tuned models with the investors' history. Later years also have more "
               "training rows. Lines: 95% intervals over companies; they do not cover the choice of year.")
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
    viz.titled(fig, title, dataset_id, "Development folds, one panel per test cutoff. An event is a new "
               "round, an acquisition or a listing within 24 months.")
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
    width = 9.8 if len(tables) > 1 else 6.4
    fig, axes = viz.subplots(width, 4.9, ncols=len(tables), sharey=True, sharex=True, squeeze=False)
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
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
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


def base_rates(df: pd.DataFrame, dataset_id: str, title: str, detail: str, reference: float):
    """Rate of a new round within 24 months, by stage."""
    d = df[df["outcome"] == "new_round"].dropna(subset="rate").iloc[::-1]
    y = list(range(len(d)))
    fig, ax = viz.subplots(8.5, 0.42 * len(d) + 1.9)
    viz.whiskers(ax, y, d["rate"], d["lo"], d["hi"], viz.HONEST, horizontal=True)
    for i, r in zip(y, d.itertuples(), strict=True):
        ax.text(1.01, i, f"n = {r.rows:,}", transform=ax.get_yaxis_transform(), va="center",
                fontsize=8.5, color=viz.MUTED)
        ax.text(r.rate, i + 0.2, f"{r.rate:.0%}", ha="center", fontsize=9, color=viz.INK)
    ax.axvline(reference, color=viz.INK, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(reference, len(d) - 0.35, f" all stages {reference:.0%}", fontsize=8.5, color=viz.MUTED)
    ax.set_yticks(y, d["stage"].astype(str), color=viz.INK)
    ax.set_ylim(-0.5, len(d))
    ax.set_xlim(0, max(0.6, d["hi"].max() + 0.03))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Share with a new round within 24 months of the cutoff")
    ax.grid(axis="y", visible=False)
    viz.titled(fig, title, dataset_id, detail)
    return fig


def development_and_sealed(dev: pd.DataFrame, sealed: pd.DataFrame, dataset_id: str, n_sealed: int,
                           rungs=("base_rate", "logistic", "boosting", "hazard")):
    """Average precision and ROC AUC: mean of the development folds beside the sealed test."""
    fig, axes = viz.subplots(9.5, 4.3, ncols=2)
    dev = dev[dev["fold"] == "mean"]
    names = {"average_precision": "Average precision", "roc_auc": "ROC AUC (0.5 = chance)"}
    for ax, (metric, label) in zip(axes, names.items(), strict=True):
        shown = [r for r in rungs if not (metric == "roc_auc" and r == "base_rate")]
        for j, rung in enumerate(shown):
            r = [d[(d["metric"] == metric) & (d["model"] == rung)].iloc[0] for d in (dev, sealed)]
            x = [i + (j - (len(shown) - 1) / 2) * 0.15 for i in range(2)]
            viz.whiskers(ax, x, [q["estimate"] for q in r], [q["lo"] for q in r], [q["hi"] for q in r],
                         viz.MODEL_COLOURS[rung], label=viz.MODEL_NAMES[rung], marker=viz.MODEL_MARKERS[rung])
        ax.set_xticks([0, 1], ["Development\n(mean of 2007 to 2009)", "Sealed test\n(2010)"], color=viz.INK)
        ax.set_xlim(-0.5, 1.5)
        ax.set_title(label, fontsize=10.5, loc="left")
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    value = sealed.set_index(["model", "metric"])["estimate"]
    was = dev.set_index(["model", "metric"])["estimate"]
    now = value["logistic", "roc_auc"]
    title = (f"The chosen model scores a ROC AUC of {now:.2f} on the sealed year, against "
             f"{was['logistic', 'roc_auc']:.2f} before")
    if sealed.set_index(["model", "metric"])["lo"]["boosting", "roc_auc"] > now:
        title += f". Boosting, not chosen, does better ({value['boosting', 'roc_auc']:.2f})"
    viz.titled(fig, title, dataset_id,
               f"Sealed test: {n_sealed:,} companies, scored once. Lines: 95% bootstrap intervals over "
               "companies.", legend={"handles": handles, "labels": labels})
    return fig


def flat_check(naive: pd.DataFrame, honest: pd.DataFrame, leak: pd.DataFrame, blanks: pd.DataFrame,
               dataset_id: str):
    """ROC AUC on the flat file: the leaky recipe, the honest one for each reading of the labels, and the
    honest one with a single leaky column added, with blanks hidden and with nothing but the blanks."""
    rows = [("Leaky recipe\n(final status, random folds)", naive)]
    rows += [(f"No later rounds used, {name}", g) for name, g in honest.groupby("unknown", sort=False)]
    dropped = leak[leak["unknown"] == honest["unknown"].iloc[0]]
    rows.insert(2, ("The same, plus round types seen\nby 2014 (one leaky column)", dropped))
    rows += [(name.capitalize(), g) for name, g in blanks.groupby("version", sort=False)]
    fig, ax = viz.subplots(8.5, 5.6)
    for i, (_, g) in enumerate(rows):
        g = g[g["metric"] == "roc_auc"].set_index("model")
        for j, m in enumerate(("logistic", "boosting")):
            y = len(rows) - 1 - i + (0.12 if j == 0 else -0.12)
            colour = viz.LEAKY if i in (0, 2) else viz.GREY if i == len(rows) - 1 else viz.HONEST
            viz.whiskers(ax, y, g.loc[m, "estimate"], g.loc[m, "lo"], g.loc[m, "hi"], colour,
                         horizontal=True, marker=viz.MODEL_MARKERS[m])
            ax.text(g.loc[m, "hi"] + 0.006, y, f"{g.loc[m, 'estimate']:.2f}", va="center", fontsize=8.5)
    ax.set_yticks(range(len(rows)), [name for name, _ in rows][::-1], color=viz.INK)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("ROC AUC (0.5 = chance)")
    ax.grid(axis="y", visible=False)
    colours = [Patch(color=viz.LEAKY, label="Leaky"), Patch(color=viz.HONEST, label="No later rounds used"),
               Patch(color=viz.GREY, label="Blanks only")]
    marks = [Line2D([], [], color=viz.MUTED, linestyle="", marker=viz.MODEL_MARKERS[m],
                    label=viz.MODEL_NAMES[m]) for m in ("logistic", "boosting")]
    before, after = (g[(g["metric"] == "roc_auc") & (g["model"] == "logistic")]["estimate"].iloc[0]
                     for g in (honest, dropped))
    flags = blanks[(blanks["version"] == "only which fields are blank") & (blanks["metric"] == "roc_auc")]
    flags = flags.set_index("model")["estimate"]["logistic"]
    viz.titled(fig, f"One leaky column lifts {before:.2f} to {after:.2f}; blank fields alone "
               f"give {flags:.2f}",
               dataset_id, f"{int(naive['n'].iloc[0]):,} companies in the leaky row; "
               f"{int(honest['n'].min()):,} to {int(honest['n'].max()):,} in the others, on a different "
               "label. The last two leave out the unknown rows. Lines: 95% intervals.",
               legend={"handles": [*marks, *colours]})
    return fig


def then_and_now(gaps: dict[str, pd.DataFrame], dataset_id: str):
    """Share with a next round within 24 months of a round, by stage, for the two periods."""
    fig, ax = viz.subplots(8.5, 4.2)
    looks = {"2008-13": (viz.GREY, "s", "2008 to 2013, all sectors"),
             "2021-26": (viz.HONEST, "o", "2021 to 2026, AI companies in the news")}
    stages = list(next(iter(gaps.values()))["stage"])
    for j, (period, g) in enumerate(gaps.items()):
        colour, marker, label = looks[period]
        y = [len(stages) - 1 - i + (0.13 if j == 0 else -0.13) for i in range(len(stages))]
        viz.whiskers(ax, y, g["rate"], g["lo"], g["hi"], colour, horizontal=True, label=label, marker=marker)
        for yi, r in zip(y, g.itertuples(), strict=True):
            ax.text(r.hi + 0.008, yi, f"{r.rate:.0%} (n = {r.rounds:,})", va="center", fontsize=8.5)
    ax.set_yticks(range(len(stages)), stages[::-1], color=viz.INK)
    ax.set_xlim(0, max(0.7, max(g["hi"].max() for g in gaps.values()) + 0.15))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Share with a next round within 24 months of this one")
    ax.grid(axis="y", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    viz.titled(fig, "Follow-on rounds look rarer in the recent AI sample, but the sources differ", dataset_id,
               "Kaplan-Meier estimates; n = rounds. Lines: 95% intervals over companies. The new "
               "file misses rounds that made no news: descriptive only.",
               legend={"handles": handles, "labels": labels})
    return fig


def learning_curve(summary: pd.DataFrame, dataset_id: str, year: int):
    """ROC AUC on one test year as the number of training rows grows."""
    fig, ax = viz.subplots(8, 4.4)
    for j, name in enumerate(("logistic", "boosting")):
        g = summary[summary["model"] == name].sort_values("rows")
        x = g["rows"] * (1.02 if j else 0.98)
        ax.plot(x, g["estimate"], color=viz.MODEL_COLOURS[name], marker=viz.MODEL_MARKERS[name],
                label=viz.MODEL_NAMES[name])
        ax.vlines(x, g["lo"], g["hi"], color=viz.MODEL_COLOURS[name], linewidth=1.6)
    sizes = sorted(summary["rows"].unique())
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{s:,}" for s in sizes])
    ax.minorticks_off()
    ax.set_xlabel("Training rows (log scale)")
    ax.set_ylabel(f"ROC AUC on {year}")
    handles, labels = ax.get_legend_handles_labels()
    lead = summary[summary["model"] == "boosting minus logistic"].set_index("rows")["estimate"]
    title = (f"Boosting needs more data: {abs(lead.iloc[0]):.3f} behind with {sizes[0]:,} rows, "
             f"{abs(lead.iloc[-1]):.3f} with {sizes[-1]:,}"
             if lead.iloc[0] < lead.iloc[-1] < 0 else "Score of both learners by training size")
    draws = int(summary["draws"].max())
    viz.titled(fig, title, dataset_id, f"Test year {year}, default settings. Lines: the middle 95% of "
               f"{draws} random sets of training companies. The last point uses all rows.",
               legend={"handles": handles, "labels": labels})
    return fig


def rules_and_outcomes(scores: pd.DataFrame, halves: pd.DataFrame, dataset_id: str, n_rows: int):
    """Left: the model against one-column rules. Right: the same scores on each half of the label."""
    fig, (left, right) = viz.subplots(10.5, 4.6, ncols=2, width_ratios=[1.15, 1])
    names = viz.MODEL_NAMES | {"trained_on_exits": "Logistic, trained on exits"}
    s = scores[scores["metric"] == "roc_auc"].sort_values("estimate")
    colour = [viz.HONEST if m in viz.MODEL_NAMES else viz.GREY for m in s["model"]]
    for y, (r, c) in enumerate(zip(s.itertuples(), colour, strict=True)):
        viz.whiskers(left, y, r.estimate, r.lo, r.hi, c, horizontal=True)
        left.text(r.hi + 0.006, y, f"{r.estimate:.2f}", va="center", fontsize=9)
    left.set_yticks(range(len(s)), [names.get(m, m) for m in s["model"]], color=viz.INK)
    left.set_title("Any event", fontsize=10.5, loc="left")
    h = halves[(halves["metric"] == "roc_auc") & (halves["outcome"] != "Any event (the study's label)")]
    h = h.iloc[::-1].reset_index(drop=True)
    for r in h.itertuples():
        c = viz.GREY if r.model.startswith("Sort") else viz.HONEST
        viz.whiskers(right, r.Index, r.estimate, r.lo, r.hi, c, horizontal=True)
        right.text(r.hi + 0.006, r.Index, f"{r.estimate:.2f}", va="center", fontsize=9)
    right.set_yticks(range(len(h)), [f"{r.outcome}:\n{names.get(r.model, r.model)}" for r in h.itertuples()],
                     color=viz.INK, fontsize=9)
    right.set_title("Each half of the label", fontsize=10.5, loc="left")
    for ax in (left, right):
        ax.set_xlim(0.5, 0.85)
        ax.set_xlabel("ROC AUC (0.5 = chance)")
        ax.grid(axis="y", visible=False)
    viz.titled(fig, "The model beats sorting by one column, but is much weaker on exits", dataset_id,
               f"{n_rows:,} company rows, test cutoffs 2007 to 2009. Blue: models. Grey: one-column rules. "
               "Lines: 95% intervals over companies.")
    return fig


def within_groups(dev: dict, sealed: dict, dataset_id: str):
    """ROC AUC inside each stage and recency group: the model next to two one-column rules."""
    looks = {"logistic": (viz.HONEST, "o", "Logistic regression"),
             "Sort by most recent round": (viz.INK, "D", "Sort by most recent round"),
             "Sort by total raised": (viz.GREY, "s", "Sort by total raised")}
    tables = [pd.DataFrame(d["scores"]).query("metric == 'roc_auc'") for d in (dev, sealed)]
    groups = [g for g in tables[0]["group"].drop_duplicates() if g in set(tables[1]["group"])][::-1]
    fig, axes = viz.subplots(10.5, 6.2, ncols=2, sharey=True, sharex=True)
    for ax, d, head in zip(axes, tables, ("2007 to 2009", "Sealed year 2010"), strict=True):
        for k, (m, (colour, marker, _)) in enumerate(looks.items()):
            g = d[d["model"] == m].set_index("group").loc[groups]
            y = [i + 0.26 * (1 - k) for i in range(len(groups))]
            viz.whiskers(ax, y, g["estimate"], g["lo"], g["hi"], colour, horizontal=True, marker=marker)
            for yi, r in zip(y, g.itertuples(), strict=True):
                ax.text(r.hi + 0.006, yi, f"{r.estimate:.2f}", va="center", fontsize=8)
        ax.set_title(head, fontsize=10.5, loc="left")
        ax.set_xlabel("ROC AUC inside the group (0.5 = chance)")
        ax.set_xlim(0.45, 0.82)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(groups)), groups, color=viz.INK)
    low = min(d.loc[d["model"].eq("logistic") & d["group"].isin(groups), "estimate"].min() for d in tables)
    lead = [pd.DataFrame(d["lead"]).query("than == 'Sort by most recent round'") for d in (dev, sealed)]
    ties = [g for g in groups[::-1] if any((x.set_index("group").loc[g, "lo"] <= 0) for x in lead)]
    ahead = "not always clearly ahead of" if ties else "ahead of"
    title = f"Inside a stage the model ranks at {low:.2f} or better, {ahead} the last round's date"
    handles = [Line2D([], [], color=c, marker=m, linestyle="", label=text) for c, m, text in looks.values()]
    viz.titled(fig, title, dataset_id, "Companies are compared only with others of the same stage, or with a "
               "round equally long ago. Lines: 95% intervals over companies.", legend={"handles": handles})
    return fig


def challengers(result: dict, dataset_id: str, title: str, n_rows: int):
    """Lead over logistic regression in average precision, by test year and on average."""
    d = pd.DataFrame(result["leads"])
    d = d[(d["than"] == "logistic") & (d["metric"] == "average_precision")]
    ticks, names = list(dict.fromkeys(d["fold"])), list(dict.fromkeys(d["model"]))
    fig, ax = viz.subplots(8.5, 4.4)
    for j, m in enumerate(names):
        g = d[d["model"] == m].set_index("fold").loc[ticks]
        x = [i + (j - (len(names) - 1) / 2) * 0.2 for i in range(len(ticks))]
        viz.whiskers(ax, x, g["estimate"], g["lo"], g["hi"], viz.MODEL_COLOURS[m], label=viz.MODEL_NAMES[m],
                     marker=viz.MODEL_MARKERS[m])
    ax.axhline(0, color=viz.MODEL_COLOURS["logistic"], linewidth=1.5)
    ax.axvline(len(ticks) - 1.5, color="#BDBDBD", linewidth=1)
    ax.set_xticks(range(len(ticks)), ticks)
    ax.set_xlabel("Test cutoff (31 December)")
    ax.set_ylabel("Average precision minus\nlogistic regression")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.2f}" if abs(v) > 1e-9 else "0")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=3, fontsize=9, handletextpad=0.2)
    viz.titled(fig, title, dataset_id, f"Development folds, {n_rows:,} test rows. Green line: logistic "
               "regression. Lines: 95% intervals of the paired difference, over companies. "
               "New models: the first of five seeds.")
    return fig
