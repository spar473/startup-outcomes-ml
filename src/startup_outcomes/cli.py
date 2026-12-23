"""Command line: `startup-outcomes synth | run | decompose | base-rates | report | html | registry`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import synthetic
from .base_rates import LABEL, export
from .bootstrap import N_BOOT
from .decompose import decompose, path_table
from .evaluate import run_walk_forward
from .ingest import Tables, load
from .labels import HORIZON_MONTHS, usable_cutoffs
from .naive import run_naive
from .provenance import save_result
from .registry import (
    SYNTHETIC,
    RegistryError,
    build_registry,
    data_root,
    load_dataset,
    read_registry,
    update_datasets_doc,
    write_registry,
)
from .splits import seal, walk_forward, yearly_cutoffs


def open_data(data: str) -> Tables:
    """A registered dataset id (hash-checked), or a folder in the same layout (synthetic demos)."""
    if data == SYNTHETIC or data in read_registry()["datasets"]:
        return load_dataset(data)
    if Path(data).resolve() == data_root().resolve():
        raise RegistryError("Load real data by its id (for example crunchbase2013), so its hash is checked.")
    return load(data)


def run(data_dir: str, out_dir: str, first_year: int, last_year: int, horizon: int) -> dict:
    tables = open_data(data_dir)
    cutoffs = usable_cutoffs(tables, yearly_cutoffs(first_year, last_year), horizon)
    folds, sealed = seal(walk_forward(cutoffs, horizon))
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
        "data": str(data_dir),
        "data_end": tables.data_end.date().isoformat(),
        "horizon_months": horizon,
        "cutoffs": [c.date().isoformat() for c in cutoffs],
        "folds": len(folds),
        "sealed_test_cutoff_not_scored": sealed.test_cutoff.date().isoformat() if sealed else None,
        "naive_replication": {k: (round(v, 4) if isinstance(v, float) else v)
                              for k, v in naive.items()},
        "walk_forward_mean": mean,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def run_decompose(dataset_id: str) -> str:
    """Write docs/results/decomposition.json (outputs/ for synthetic data) and return the table."""
    tables = load_dataset(dataset_id)
    result = decompose(tables, n_boot=60 if dataset_id == SYNTHETIC else N_BOOT)
    save_result("decomposition", result, dataset_id, source=f"startup-outcomes decompose {dataset_id}")
    return path_table(result).to_string()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="startup-outcomes")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth", help="write a synthetic dataset in the Crunchbase 2013 layout")
    s.add_argument("out")
    s.add_argument("--companies", type=int, default=2500)
    s.add_argument("--seed", type=int, default=7)
    r = sub.add_parser("run", help="naive replication + walk-forward model ladder")
    r.add_argument("data", help="registered dataset id, or a folder in the 2013 layout")
    r.add_argument("out")
    r.add_argument("--first-year", type=int, default=2005)
    r.add_argument("--last-year", type=int, default=2011)
    r.add_argument("--horizon", type=int, default=HORIZON_MONTHS)
    d = sub.add_parser("decompose", help="how much of the naive score survives each leakage fix")
    d.add_argument("data", help="registered dataset id, or `synthetic`")
    b = sub.add_parser("base-rates", help="24-month next-round rates by stage and market group (CSV)")
    b.add_argument("data", help="registered dataset id, or `synthetic`")
    b.add_argument("out", nargs="?", default="outputs/base_rates.csv")
    g = sub.add_parser("registry", help="rebuild data_registry.yaml from the data root")
    g.add_argument("--root", default=None)
    sub.add_parser("report", help="rebuild docs/RESULTS.md from docs/results/*.json")
    sub.add_parser("html", help="build docs/report.html, one page to share, from RESULT.md and the notebooks")
    a = p.parse_args(argv)
    if a.cmd == "registry":
        doc = build_registry(a.root or data_root())
        print(write_registry(doc))
        print(update_datasets_doc(doc))
    elif a.cmd == "report":
        from .report import write  # needs matplotlib, which only the notebooks extra installs

        print(write())
    elif a.cmd == "html":
        from .html_report import write  # needs mistune, installed with nbconvert

        print(write())
    elif a.cmd == "decompose":
        print(run_decompose(a.data))
    elif a.cmd == "base-rates":
        df = export(load_dataset(a.data), a.data, a.out)
        print(f"{len(df)} rows written to {a.out}. {LABEL if a.data != SYNTHETIC else 'SYNTHETIC data'}.")
    elif a.cmd == "synth":
        print(synthetic.write(a.out, n_companies=a.companies, seed=a.seed))
    else:
        print(json.dumps(run(a.data, a.out, a.first_year, a.last_year, a.horizon), indent=2))


if __name__ == "__main__":
    main()
