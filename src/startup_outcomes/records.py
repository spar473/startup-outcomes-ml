"""Was the company on file at the time? The three record groups of the evaluation plan, for both learners.

"Dated before the cutoff" is not "known before the cutoff": many companies and rounds were typed in later.
Written after the sealed test, following a further review. It scores predictions that already exist, inside
each group. It fits, tunes and chooses nothing.
"""

from __future__ import annotations

import pandas as pd

from .analysis import GROUP_NAMES, gap_to_everyone
from .bootstrap import N_BOOT, intervals, replicate

LEARNERS = ("logistic", "boosting")
SHOWN = ["average_precision", "roc_auc", "top_decile_lift", "base_rate"]


def record_scores(preds: pd.DataFrame, n_boot: int = N_BOOT) -> dict[str, pd.DataFrame]:
    """Scores of both learners inside each record group, mean of the test years, and each group's ROC AUC
    minus that of everyone on the same draws of companies.

    `preds` holds one column per learner and one yes/no column per group (`analysis.record_group`)."""
    masks = {g: preds[g].astype(bool) for g in GROUP_NAMES}
    scores, gaps = [], []
    for name, mask in ({"everyone": pd.Series(True, index=preds.index)} | masks).items():
        g = preds[mask.to_numpy()]
        ci = intervals(replicate(g, list(LEARNERS), n_boot=n_boot))
        ci = ci[(ci["fold"] == "mean") & ci["metric"].isin(SHOWN)].drop(columns="fold")
        scores.append(ci.assign(group=name, n=len(g), positives=int(g["y"].sum())))
    for m in LEARNERS:
        gap = gap_to_everyone(preds, m, masks, n_boot=n_boot)
        gaps.append(gap[gap["year"] == "Mean"].drop(columns="year").assign(model=m))
    return {"scores": pd.concat(scores, ignore_index=True), "gaps": pd.concat(gaps, ignore_index=True)}


def scores_by_year(ladder: dict, sealed: dict, metric: str = "roc_auc") -> pd.DataFrame:
    """Both tuned learners in each test year, read from the two saved results. The sealed year is the last."""
    dev = pd.DataFrame(ladder["metrics"]).query("fold != 'mean'")
    dev = dev.assign(year=dev["fold"].str[:4], sealed=False)
    last = pd.DataFrame(sealed["metrics"]).assign(year=str(sealed["test_cutoff"])[:4], sealed=True)
    both = pd.concat([dev, last], ignore_index=True)
    both = both[(both["metric"] == metric) & both["model"].isin(LEARNERS)]
    return both[["year", "model", "estimate", "lo", "hi", "sealed"]].reset_index(drop=True)
