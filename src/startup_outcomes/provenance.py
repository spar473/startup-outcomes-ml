"""Where a number came from: dataset id, registry hash, commit and date, on every output."""

from __future__ import annotations

import datetime as dt
import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from .bootstrap import N_BOOT
from .registry import REPO, SYNTHETIC, fingerprint, main_dataset_id

RESULTS = REPO / "docs" / "results"
SCRATCH = REPO / "outputs"  # git-ignored


def commit() -> str:
    """Short hash of HEAD, marked if tracked source files differ from it."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()

    head = git("rev-parse", "--short", "HEAD")
    if not head:
        return "unknown"
    return head + ("+uncommitted code" if git("status", "--porcelain", "--", "src") else "")


def versions() -> dict[str, str]:
    """The libraries that can move a number."""
    return {"python": platform.python_version()} | {p: metadata.version(p)
                                                    for p in ("numpy", "pandas", "scikit-learn")}


def stamp(*dataset_ids: str) -> dict:
    ids = dataset_ids or (main_dataset_id(),)
    return {"datasets": {i: fingerprint(i) for i in ids}, "commit": commit(),
            "date": dt.date.today().isoformat(), "synthetic": SYNTHETIC in ids, "versions": versions()}


def n_boot() -> int:
    """1,000 resamples for real results; fewer when notebooks only have to run on synthetic data."""
    return 60 if main_dataset_id() == SYNTHETIC else N_BOOT


def notebook_header(*dataset_ids: str) -> pd.DataFrame:
    """First cell of every notebook."""
    s = stamp(*dataset_ids)
    rows = [("Dataset", f"{i} (registry {h})") for i, h in s["datasets"].items()]
    rows += [("Code commit", s["commit"]), ("Date", s["date"])]
    if s["synthetic"]:
        rows.append(("Warning", "SYNTHETIC data: these numbers say nothing about real companies"))
    return pd.DataFrame(rows, columns=["", "value"]).set_index("")


def _plain(o):
    if isinstance(o, pd.DataFrame):
        return json.loads(o.to_json(orient="records", date_format="iso"))
    if isinstance(o, pd.Timestamp):
        return o.date().isoformat()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def save_result(name: str, payload: dict, *dataset_ids: str, source: str) -> Path:
    """Write aggregates with their provenance. Synthetic runs go to the ignored outputs folder."""
    s = stamp(*dataset_ids)
    folder = SCRATCH / "synthetic-results" if s["synthetic"] else RESULTS
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    text = json.dumps({"provenance": s | {"source": source}, **payload}, indent=1, default=_plain)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return Path(folder.name, path.name)  # a notebook shows this, so it must not name anyone's folders


def load_result(name: str, *dataset_ids: str) -> dict:
    s = SYNTHETIC in (dataset_ids or (main_dataset_id(),))
    folder = SCRATCH / "synthetic-results" if s else RESULTS
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
