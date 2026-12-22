"""Command line: `startup-outcomes synth OUT` and `startup-outcomes run DATA OUT`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import synthetic
from .evaluate import run_walk_forward
from .ingest import load
from .labels import HORIZON_MONTHS, usable_cutoffs
from .naive import run_naive
from .splits import walk_forward, yearly_cutoffs


def run(data_dir: str, out_dir: str, first_year: int, last_year: int, horizon: int) -> dict:
    tables = load(data_dir)
    cutoffs = usable_cutoffs(tables, yearly_cutoffs(first_year, last_year), horizon)
    folds = walk_forward(cutoffs, horizon)
    honest, preds = run_walk_forward(tables, folds, horizon)
    naive = run_naive(tables)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    honest.to_csv(out / "walk_forward_metrics.csv", index=False)
    if not preds.empty:
        preds.to_csv(out / "test_predictions.csv", index=False)
    mean = (
        honest.groupby("model")[["roc_auc", "average_precision", "brier", "base_rate"]]
        .mean()
        .round(4)
        .to_dict(orient="index")
    )
    summary = {
        "data_end": tables.data_end.date().isoformat(),
        "horizon_months": horizon,
        "cutoffs": [c.date().isoformat() for c in cutoffs],
        "folds": len(folds),
        "naive_replication": {k: (round(v, 4) if isinstance(v, float) else v)
                              for k, v in naive.items()},
        "walk_forward_mean": mean,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="startup-outcomes")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth", help="write a synthetic dataset in the Crunchbase 2013 layout")
    s.add_argument("out")
    s.add_argument("--companies", type=int, default=2500)
    s.add_argument("--seed", type=int, default=7)
    r = sub.add_parser("run", help="naive replication + walk-forward model ladder")
    r.add_argument("data")
    r.add_argument("out")
    r.add_argument("--first-year", type=int, default=2005)
    r.add_argument("--last-year", type=int, default=2011)
    r.add_argument("--horizon", type=int, default=HORIZON_MONTHS)
    a = p.parse_args(argv)
    if a.cmd == "synth":
        print(synthetic.write(a.out, n_companies=a.companies, seed=a.seed))
    else:
        print(json.dumps(run(a.data, a.out, a.first_year, a.last_year, a.horizon), indent=2))


if __name__ == "__main__":
    main()
