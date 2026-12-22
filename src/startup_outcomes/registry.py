"""Dataset registry: every source file is traceable, and nothing is read by a hard-coded path.

`data_registry.yaml` (repo root) records the size, SHA-256, shape, columns, encoding and date
ranges of each source file, and which published dataset it belongs to. `load_dataset(id)` checks
the hash of every file it is about to read and refuses to continue if one has changed.

The registry holds metadata only, never rows.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

from . import synthetic
from .ingest import REQUIRED_COLUMNS, Tables
from .ingest import load as load_tables

REPO = Path(__file__).resolve().parents[2]
REGISTRY_PATH = REPO / "data_registry.yaml"
MAIN_DATASET = "crunchbase2013"
SYNTHETIC = "synthetic"


class RegistryError(RuntimeError):
    """A dataset is unknown, off limits, missing, or not the file that was registered."""


# What each source is. Licences are recorded only as far as they were actually checked.
SOURCES: dict[str, dict] = {
    "crunchbase2013": {
        "name": "Crunchbase 2013 Snapshot (multi-table)",
        "source": "https://www.kaggle.com/datasets/justinas/startup-investments, a copy of "
                  "https://data.crunchbase.com/docs/2013-snapshot",
        "licence": "CC BY 4.0",
        "licence_status": "confirmed: read from the Kaggle page, and the owner named this copy (2026-12-23). "
                          "Crunchbase's policy before 12 December 2013 was also CC-BY. The official "
                          "snapshot page returned 404 that day.",
        "citation": "Crunchbase 2013 Snapshot \u00a9 2013. https://data.crunchbase.com/docs/2013-snapshot",
        "use": "Main dataset: every honest result, the decomposition and the sealed test.",
    },
    "crunchbase_flat": {
        "name": "Startup Investments (Crunchbase), flat file",
        "source": "https://www.kaggle.com/datasets/arindam235/startup-investments-crunchbase "
                  "(file name and size match; other copies exist)",
        "licence": "CC0: Public Domain, as the Kaggle page states",
        "licence_status": "unconfirmed: read from the Kaggle page on 2026-12-23, owner to confirm. The "
                          "uploader may not hold the rights to Crunchbase data.",
        "citation": "Startup Investments (Crunchbase), investments_VC.csv, Kaggle. Data to Dec 2014.",
        "use": "Secondary: an outside check on a different Crunchbase export. Never mixed with "
               "crunchbase2013.",
    },
    "success923": {
        "name": "Startup Success Prediction (923 companies)",
        "source": "https://www.kaggle.com/datasets/manishkc06/startup-success-prediction "
                  "(the copy the owner named on 2026-12-23)",
        "licence": "CC0: Public Domain, as the Kaggle page states",
        "licence_status": "unconfirmed: the copy is confirmed, the licence is not. The uploader may not "
                          "hold the rights to Crunchbase data.",
        "citation": "Startup Success Prediction, Kaggle (manishkc06/startup-success-prediction).",
        "use": "Survivorship demonstration only.",
    },
    "ai_rounds_2021_2026": {
        "name": "AI Startup Funding Rounds 2021-2026 (sample)",
        "source": "Mendeley Data, DOI 10.17632/p53tv2j78f.1",
        "licence": "CC BY-NC 4.0",
        "licence_status": "confirmed: shipped README and Mendeley page agree (read 2026-12-23)",
        "citation": "Fliar BI (2026). AI Startup Funding Rounds 2021-2026, version 1. Mendeley Data. "
                    "https://doi.org/10.17632/p53tv2j78f.1. CC BY-NC 4.0.",
        "use": "Stretch item only: a descriptive check of round gaps and stage mix.",
    },
}
OFF_LIMITS = {"vcbench": "its terms have not been read, so it is not loaded even if present"}

# Files the owner named for each source, and tables of the same dump that were not named.
_NAMED = {
    "crunchbase2013": set(REQUIRED_COLUMNS),
    "crunchbase_flat": {"investments_VC.csv"},
}
_DUMP_TABLES = {
    "milestones.csv": {"id", "object_id", "milestone_at", "milestone_code"},
    "relationships.csv": {"relationship_id", "person_object_id", "relationship_object_id"},
    "people.csv": {"id", "object_id", "first_name", "last_name"},
    "degrees.csv": {"id", "object_id", "degree_type", "institution"},
    "offices.csv": {"id", "object_id", "office_id", "country_code"},
    "funds.csv": {"id", "fund_id", "object_id", "funded_at"},
}
_FLAT_COLUMNS = {"permalink", "first_funding_at", "last_funding_at", "funding_rounds"}
_SUCCESS_COLUMNS = {"labels", "is_top500", "has_VC", "avg_participants", "status"}

_DATE_NAME = re.compile(r"(_at|_date|^date|published|_on)$", re.IGNORECASE)


# --- building -----------------------------------------------------------------------------------

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def detect_encoding(path: Path) -> str:
    """UTF-8 if the whole file decodes as UTF-8, otherwise Latin-1 (which never fails)."""
    try:
        with path.open(encoding="utf-8") as fh:
            while fh.read(1 << 20):
                pass
    except UnicodeDecodeError:
        return "latin-1"
    return "utf-8"


def _date_ranges(df: pd.DataFrame) -> dict[str, dict]:
    """Range of each date-like column, compared as ISO text so junk years survive."""
    out = {}
    for col in df.columns:
        if not _DATE_NAME.search(col.strip()):
            continue
        raw = df[col].dropna().astype(str).str.strip()
        s = raw.str.extract(r"^(\d{4}-\d{2}-\d{2})", expand=False)
        if s.notna().sum() == 0:  # the 923-row file writes m/d/yyyy
            parsed = pd.to_datetime(raw, format="%m/%d/%Y", errors="coerce")
            s = parsed.dt.strftime("%Y-%m-%d").where(parsed.notna())
        ok = s.dropna()
        if ok.empty:
            continue
        out[col] = {"min": ok.min(), "max": ok.max(), "valid": int(len(ok)),
                    "missing": int(df[col].isna().sum()), "unparsed": int(len(raw) - len(ok)),
                    "before_1900": int((ok < "1900").sum())}
    return out


def match_source(rel: str, columns: list[str] | None) -> tuple[str, str, str]:
    """(dataset id, match, evidence) for one file."""
    name = Path(rel).name
    cols = set(columns or [])
    if "vcbench" in rel.lower():
        return "vcbench", "confirmed", "name contains 'vcbench'"
    if "ai startup funding rounds" in rel.lower():
        return "ai_rounds_2021_2026", "confirmed", "folder name matches"
    if name in _NAMED["crunchbase2013"] and set(REQUIRED_COLUMNS[name]) <= cols:
        return "crunchbase2013", "confirmed", "file named by the owner; expected columns present"
    if name in _NAMED["crunchbase_flat"] and _FLAT_COLUMNS <= {c.strip() for c in cols}:
        return "crunchbase_flat", "confirmed", "file named by the owner; expected columns present"
    if name in _DUMP_TABLES and _DUMP_TABLES[name] <= cols:
        return "crunchbase2013", "inferred", "table name and columns match the 2013 dump"
    if _SUCCESS_COLUMNS <= cols:
        return "success923", "confirmed", "dataset named by the owner; expected columns present"
    return "unknown", "unknown", "no known source matches"


def describe_file(path: Path, root: Path) -> tuple[str, dict]:
    rel = path.relative_to(root).as_posix()
    entry = {"path": rel, "bytes": path.stat().st_size, "sha256": sha256(path)}
    columns = None
    if path.suffix.lower() == ".csv":
        enc = detect_encoding(path)
        df = pd.read_csv(path, encoding=enc, dtype=str)
        columns = list(df.columns)
        entry |= {"encoding": enc, "rows": len(df), "n_columns": len(columns), "columns": columns,
                  "date_ranges": _date_ranges(df)}
    dataset, match, evidence = match_source(rel, columns)
    return dataset, entry | {"match": match, "evidence": evidence}


def build_registry(root: str | Path) -> dict:
    root = Path(root)
    datasets: dict[str, dict] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        dataset, entry = describe_file(path, root)
        meta = SOURCES.get(dataset, {"name": dataset, "licence": "unknown"})
        datasets.setdefault(dataset, {**meta, "files": []})["files"].append(entry)
    return {"version": 1, "note": "Metadata only, never rows. Paths are relative to the data root.",
            "datasets": datasets}


def write_registry(doc: dict, path: str | Path = REGISTRY_PATH) -> Path:
    path = Path(path)
    path.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=100),
                    encoding="utf-8", newline="\n")
    return path


def datasets_markdown(doc: dict) -> str:
    """The generated part of docs/DATASETS.md: one block per dataset, one row per file."""
    lines = []
    for key, d in doc["datasets"].items():
        lines += [f"### `{key}`: {d['name']}", "", f"- **Source:** {d.get('source', 'unknown')}",
                  f"- **Licence:** {d['licence']}. *{d.get('licence_status', 'unknown')}*",
                  f"- **Used for:** {d.get('use', 'nothing')}",
                  f"- **Cite as:** {d.get('citation', 'unknown')}",
                  f"- **Registry fingerprint:** `{_fingerprint(d)}`", "",
                  "| File | Match | Rows | Columns | Encoding | Size (bytes) | SHA-256 (first 12) |",
                  "| --- | --- | ---: | ---: | --- | ---: | --- |"]
        for f in d["files"]:
            rows = f"{f['rows']:,}" if "rows" in f else "n/a"
            lines.append(f"| {f['path']} | {f['match']} ({f['evidence']}) | {rows} | "
                         f"{f.get('n_columns', 'n/a')} | {f.get('encoding', 'n/a')} | {f['bytes']:,} | "
                         f"`{f['sha256'][:12]}` |")
        ranges = [(f["path"], c, r) for f in d["files"] for c, r in f.get("date_ranges", {}).items()
                  if c not in ("created_at", "updated_at")]
        if ranges:
            lines += ["", "| File | Date column | First | Last | Valid | Missing | Before 1900 |",
                      "| --- | --- | --- | --- | ---: | ---: | ---: |"]
            lines += [f"| {p} | {c} | {r['min']} | {r['max']} | {r['valid']:,} | {r['missing']:,} | "
                      f"{r['before_1900']:,} |" for p, c, r in ranges]
        lines.append("")
    return "\n".join(lines)


def update_datasets_doc(doc: dict, path: str | Path = REPO / "docs" / "DATASETS.md") -> Path:
    """Rewrite the block between the registry markers, leaving the hand-written text alone."""
    path = Path(path)
    start, end = "<!-- registry:start -->", "<!-- registry:end -->"
    text = path.read_text(encoding="utf-8")
    head, rest = text.split(start, 1)
    tail = rest.split(end, 1)[1]
    path.write_text(f"{head}{start}\n\n{datasets_markdown(doc)}\n{end}{tail}", encoding="utf-8",
                    newline="\n")
    return path


# --- loading ------------------------------------------------------------------------------------

def read_registry(path: str | Path | None = None) -> dict:
    path = Path(path or REGISTRY_PATH)
    if not path.exists():
        raise RegistryError(f"No dataset registry at {path}. Run `startup-outcomes registry`.")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def data_root() -> Path:
    """$STARTUP_DATA if set, otherwise a git-ignored `startup-data` folder, otherwise /startup-data."""
    if env := os.environ.get("STARTUP_DATA"):
        return Path(env)
    local = REPO / "startup-data"
    return local if local.exists() else Path("/startup-data")


def main_dataset_id() -> str:
    """The dataset notebooks run on. CI sets STARTUP_OUTCOMES_DATASET=synthetic."""
    return os.environ.get("STARTUP_OUTCOMES_DATASET", MAIN_DATASET)


@lru_cache(maxsize=256)
def _hash_cached(path: str, size: int, mtime_ns: int) -> str:
    return sha256(Path(path))


def verified_files(dataset_id: str, names: list[str] | None = None, *, root=None,
                   registry_path=None) -> dict[str, tuple[Path, dict]]:
    """Paths of a dataset's files after checking each hash. `names` limits the check to files read."""
    if dataset_id in OFF_LIMITS:
        raise RegistryError(f"{dataset_id}: not usable, {OFF_LIMITS[dataset_id]} (see its terms).")
    doc = read_registry(registry_path)
    if dataset_id not in doc["datasets"]:
        raise RegistryError(f"Unknown dataset id {dataset_id!r}; known: {sorted(doc['datasets'])}")
    root = Path(root) if root else data_root()
    out, problems = {}, []
    for entry in doc["datasets"][dataset_id]["files"]:
        name = Path(entry["path"]).name
        if names is not None and name not in names:
            continue
        path = root / entry["path"]
        if not path.exists():
            problems.append(f"{entry['path']}: file not found under {root}")
            continue
        st = path.stat()
        if st.st_size != entry["bytes"] or \
                _hash_cached(str(path), st.st_size, st.st_mtime_ns) != entry["sha256"]:
            problems.append(f"{entry['path']}: file has changed since it was registered")
            continue
        out[name] = (path, entry)
    for name in set(names or []) - set(out):
        if not any(name in p for p in problems):
            problems.append(f"{name}: not registered for {dataset_id}")
    if problems:
        raise RegistryError(f"Dataset {dataset_id} failed its registry check:\n  " + "\n  ".join(problems))
    return out


@lru_cache(maxsize=2)
def _synthetic_tables(n_companies: int, seed: int) -> Tables:
    with tempfile.TemporaryDirectory() as tmp:
        return load_tables(synthetic.write(tmp, n_companies=n_companies, seed=seed))


def load_dataset(dataset_id: str, *, root=None, registry_path=None):
    """Load a dataset by id. `crunchbase2013` and `synthetic` give `Tables`; others a DataFrame."""
    if dataset_id == SYNTHETIC:
        return _synthetic_tables(1500, 7)
    if dataset_id == "crunchbase2013":
        files = verified_files(dataset_id, list(REQUIRED_COLUMNS), root=root, registry_path=registry_path)
        return load_tables(files["objects.csv"][0].parent)
    files = verified_files(dataset_id, root=root, registry_path=registry_path)
    csvs = [(p, e) for p, e in files.values() if p.suffix.lower() == ".csv"]
    if len(csvs) != 1:
        raise RegistryError(f"{dataset_id}: expected one CSV, found {len(csvs)}")
    path, entry = csvs[0]
    return pd.read_csv(path, encoding=entry["encoding"], low_memory=False)


def load_table(dataset_id: str, file_name: str, columns: list[str], *, root=None,
               registry_path=None) -> pd.DataFrame:
    """One registered table with only the named columns, for audits that need more than `Tables`."""
    path, entry = verified_files(dataset_id, [file_name], root=root, registry_path=registry_path)[file_name]
    return pd.read_csv(path, usecols=columns, encoding=entry["encoding"], low_memory=False)


def fingerprint(dataset_id: str, registry_path=None) -> str:
    """Short hash over the registered hashes of a dataset, for captions and logs."""
    if dataset_id == SYNTHETIC:
        return "synthetic"
    return _fingerprint(read_registry(registry_path)["datasets"][dataset_id])


def _fingerprint(dataset: dict) -> str:
    joined = "".join(f"{f['path']}:{f['sha256']}"
                     for f in sorted(dataset["files"], key=lambda f: f["path"]))
    return hashlib.sha256(joined.encode()).hexdigest()[:12]
