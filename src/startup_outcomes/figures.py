"""Every figure in the study. Each function takes aggregates and returns a matplotlib figure."""

from __future__ import annotations

import pandas as pd
from matplotlib.ticker import PercentFormatter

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
