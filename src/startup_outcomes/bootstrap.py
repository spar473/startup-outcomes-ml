"""Bootstrap intervals by resampling companies.

One company can appear at several cutoffs, so its rows are not independent. Each replicate draws
companies with replacement and keeps all their rows, and every model is scored on the same draws, so
differences between models are paired. The intervals cover sampling of test companies. They do not
cover refitting the model or how one calendar year differs from the next.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

N_BOOT = 1000
SEED = 20261223
METRICS = ["average_precision", "roc_auc", "brier", "precision_at_k", "top_decile_lift"]


def weighted_metrics(y, p, W) -> dict[str, np.ndarray]:
    """All headline metrics for each row of weights in W (replicates x rows).

    Tied scores are treated as one step, and for the top-k metrics as if ties were broken at random,
    so a constant prediction scores its base rate rather than an artefact of row order.
    """
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    W = np.atleast_2d(np.asarray(W, dtype=float))
    order = np.argsort(-p, kind="stable")
    ys, ps, Ws = y[order], p[order], W[:, order]
    ends = np.flatnonzero(np.r_[ps[1:] != ps[:-1], True])
    tp = np.cumsum(Ws * ys, axis=1)[:, ends]
    total = np.cumsum(Ws, axis=1)[:, ends]
    fp = total - tp
    pos, n = tp[:, -1], total[:, -1]
    neg = n - pos
    zero = np.zeros((len(W), 1))
    tp0, fp0, total0 = np.hstack([zero, tp]), np.hstack([zero, fp]), np.hstack([zero, total])
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(total > 0, tp / total, 0.0)
        ap = (np.diff(tp0, axis=1) * precision).sum(axis=1) / pos
        auc = (np.diff(fp0, axis=1) * (tp0[:, 1:] + tp0[:, :-1]) / 2).sum(axis=1) / (pos * neg)
        brier = (W * (p - y) ** 2).sum(axis=1) / W.sum(axis=1)

        def hits(k):  # expected positives among the k highest-scored rows
            return np.array([np.interp(k[i], total0[i], tp0[i]) for i in range(len(W))])

        at_k = hits(pos) / pos
        decile = np.maximum(1.0, np.floor(n / 10))
        lift = hits(decile) / decile / (pos / n)
    out = {"average_precision": ap, "roc_auc": auc, "brier": brier, "precision_at_k": at_k,
           "top_decile_lift": lift, "base_rate": pos / n}
    bad = (pos == 0) | (neg == 0)
    for k in ("average_precision", "roc_auc", "precision_at_k", "top_decile_lift"):
        out[k] = np.where(bad, np.nan, out[k])
    return out


def company_weights(codes: np.ndarray, n_companies: int, n_boot: int, rng) -> np.ndarray:
    """How often each row's company was drawn, for n_boot draws of companies with replacement."""
    counts = rng.multinomial(n_companies, np.full(n_companies, 1 / n_companies), size=n_boot)
    return counts[:, codes]


def replicate(frame: pd.DataFrame, scores: list[str], *, y="y", company="company_id", fold="cutoff",
              n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Point estimate (replicate -1) and bootstrap replicates of every metric.

    `frame` has one row per (company, fold) and one column of predictions per name in `scores`.
    Returns long rows: replicate, fold (each fold plus "mean"), model, metric, value.
    `y` may be a dict from score name to its label column, for scores judged on different labels.
    """
    codes, uniques = pd.factorize(frame[company])
    rng = np.random.default_rng(seed)
    label = y if isinstance(y, dict) else dict.fromkeys(scores, y)
    folds = sorted(frame[fold].unique())
    rows = {f: np.flatnonzero(frame[fold].to_numpy() == f) for f in folds}
    parts, done = [], -1
    while done < n_boot:
        size = 1 if done < 0 else min(200, n_boot - done)
        ids = np.arange(size) - 1 if done < 0 else np.arange(done, done + size)
        W = (np.ones((1, len(frame))) if done < 0
             else company_weights(codes, len(uniques), size, rng))
        for s in scores:
            per_fold = []
            for f in folds:
                i = rows[f]
                m = pd.DataFrame(weighted_metrics(frame[label[s]].to_numpy()[i],
                                                  frame[s].to_numpy()[i], W[:, i]))
                per_fold.append(m)
                parts.append(m.assign(replicate=ids, fold=f, model=s))
            mean = sum(per_fold) / len(per_fold)
            parts.append(mean.assign(replicate=ids, fold="mean", model=s))
        done = 0 if done < 0 else done + size
    wide = pd.concat(parts, ignore_index=True)
    return wide.melt(id_vars=["replicate", "fold", "model"], var_name="metric", value_name="value")


def _interval(g: pd.DataFrame) -> pd.Series:
    boot = g.loc[g["replicate"] >= 0, "value"].dropna()
    lo, hi = np.quantile(boot, [0.025, 0.975]) if len(boot) else (np.nan, np.nan)
    return pd.Series({"estimate": g.loc[g["replicate"] < 0, "value"].iloc[0], "lo": lo, "hi": hi})


def intervals(reps: pd.DataFrame) -> pd.DataFrame:
    """Estimate and 95% percentile interval per fold, model and metric."""
    return reps.groupby(["fold", "model", "metric"], sort=False)[["replicate", "value"]] \
        .apply(_interval).reset_index()


def difference(reps: pd.DataFrame, better: str, than: str, metric="average_precision",
               fold="mean") -> dict[str, float]:
    """Paired difference between two models, with its interval and whether it excludes zero."""
    r = reps[(reps["fold"] == fold) & (reps["metric"] == metric)]
    a = r[r["model"] == better].set_index("replicate")["value"]
    b = r[r["model"] == than].set_index("replicate")["value"]
    d = _interval((a - b).rename("value").reset_index())
    return {"estimate": float(d["estimate"]), "lo": float(d["lo"]), "hi": float(d["hi"]),
            "clear": bool(d["lo"] > 0 or d["hi"] < 0)}


def rate_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson 95% interval for a proportion."""
    if n == 0:
        return float("nan"), float("nan")
    p, z2 = successes / n, z * z
    mid = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return float(max(0.0, mid - half)), float(min(1.0, mid + half))


def precision_at_prevalence(y, p, prevalence: float = 0.019, share: float = 0.10) -> dict[str, float]:
    """Precision of the top `share` of scores, restated for a population with another base rate.

    Assumes the true and false positive rates at that cut-off carry over, which is a strong
    assumption: it moves the base rate, not the definition of success.
    """
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    order = np.argsort(-p, kind="stable")
    ends = np.flatnonzero(np.r_[p[order][1:] != p[order][:-1], True])
    k = max(1, int(len(y) * share))
    # Ties at the cut-off count as if broken at random, never by row order.
    hits = float(np.interp(k, np.r_[0, ends + 1], np.r_[0, np.cumsum(y[order])[ends]]))
    tpr, fpr = hits / y.sum(), (k - hits) / (1 - y).sum()
    flagged = tpr * prevalence + fpr * (1 - prevalence)
    return {"tpr": float(tpr), "fpr": float(fpr), "observed_precision": hits / k,
            "restated_precision": float(tpr * prevalence / flagged) if flagged else float("nan")}
