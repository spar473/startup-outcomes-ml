"""The registry is tested on synthetic files only, so it runs in CI without the real data."""

import pandas as pd
import pytest
import yaml

from startup_outcomes import registry as reg
from startup_outcomes import synthetic


@pytest.fixture()
def root(tmp_path):
    """A data root that mimics the real layout: loose 2013 tables, a flat file, a stray file."""
    r = tmp_path / "root"
    synthetic.write(r, n_companies=60, seed=3)
    flat = pd.DataFrame({
        "permalink": ["/organization/a", "/organization/b"], "name": ["Caf\xe9", "B"],
        " market ": ["Games", None], " funding_total_usd ": ["1,000", "-"],
        "first_funding_at": ["2010-01-01", "0001-05-14"], "last_funding_at": ["2011-01-01", "2012-01-01"],
        "funding_rounds": [2, 1],
    })
    flat.to_csv(r / "investments_VC.csv", index=False, encoding="latin-1")
    (r / "mystery.csv").write_text("a,b\n1,2\n")
    return r


@pytest.fixture()
def registry_file(root, tmp_path):
    path = tmp_path / "data_registry.yaml"
    reg.write_registry(reg.build_registry(root), path)
    return path


def _files(doc, dataset_id):
    return {f["path"]: f for f in doc["datasets"][dataset_id]["files"]}


def test_every_file_is_recorded_once_with_its_facts(root, registry_file):
    doc = yaml.safe_load(registry_file.read_text(encoding="utf-8"))
    recorded = [f["path"] for d in doc["datasets"].values() for f in d["files"]]
    on_disk = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    assert sorted(recorded) == on_disk
    rounds = _files(doc, "crunchbase2013")["funding_rounds.csv"]
    df = pd.read_csv(root / "funding_rounds.csv")
    assert rounds["rows"] == len(df)
    assert rounds["columns"] == list(df.columns)
    assert len(rounds["sha256"]) == 64
    assert rounds["date_ranges"]["funded_at"]["max"] == df["funded_at"].max()


def test_matching_rules(registry_file):
    doc = yaml.safe_load(registry_file.read_text(encoding="utf-8"))
    assert _files(doc, "crunchbase2013")["objects.csv"]["match"] == "confirmed"
    flat = _files(doc, "crunchbase_flat")["investments_VC.csv"]
    assert flat["encoding"] == "latin-1"
    assert " market " in flat["columns"]  # stray spaces are recorded as they are
    assert _files(doc, "unknown")["mystery.csv"]["match"] == "unknown"


def test_junk_dates_are_counted_not_hidden(registry_file):
    doc = yaml.safe_load(registry_file.read_text(encoding="utf-8"))
    r = _files(doc, "crunchbase_flat")["investments_VC.csv"]["date_ranges"]["first_funding_at"]
    assert r["min"] == "0001-05-14"  # kept as text: pandas timestamps would lose or reject it
    assert r["before_1900"] == 1


def test_registry_holds_no_rows(registry_file):
    text = registry_file.read_text(encoding="utf-8")
    assert "Synthetic 1" not in text and "Caf" not in text


def test_verified_load(root, registry_file):
    tables = reg.load_dataset("crunchbase2013", root=root, registry_path=registry_file)
    assert len(tables.companies) == 60
    flat = reg.load_dataset("crunchbase_flat", root=root, registry_path=registry_file)
    assert len(flat) == 2


def test_changed_file_fails_loudly(root, registry_file):
    with (root / "ipos.csv").open("a") as fh:
        fh.write("999,c:1,2012-01-01\n")
    with pytest.raises(reg.RegistryError, match="ipos.csv"):
        reg.load_dataset("crunchbase2013", root=root, registry_path=registry_file)


def test_same_size_change_is_caught(root, registry_file):
    p = root / "investments_VC.csv"
    b = bytearray(p.read_bytes())
    b[-2] = ord("9")
    p.write_bytes(bytes(b))
    with pytest.raises(reg.RegistryError, match="changed"):
        reg.load_dataset("crunchbase_flat", root=root, registry_path=registry_file)


def test_missing_file_and_unknown_id_fail(root, registry_file):
    (root / "ipos.csv").unlink()
    with pytest.raises(reg.RegistryError, match="ipos.csv"):
        reg.load_dataset("crunchbase2013", root=root, registry_path=registry_file)
    with pytest.raises(reg.RegistryError, match="nope"):
        reg.load_dataset("nope", root=root, registry_path=registry_file)


def test_vcbench_is_never_loaded(root, registry_file):
    with pytest.raises(reg.RegistryError, match="terms"):
        reg.load_dataset("vcbench", root=root, registry_path=registry_file)


def test_synthetic_dataset_needs_no_files(monkeypatch):
    monkeypatch.setenv("STARTUP_OUTCOMES_DATASET", "synthetic")
    assert reg.main_dataset_id() == "synthetic"
    assert len(reg.load_dataset("synthetic").companies) > 500


def test_committed_registry_is_metadata_for_known_sources():
    doc = reg.read_registry()
    assert {"crunchbase2013", "crunchbase_flat", "success923", "ai_rounds_2021_2026"} <= set(doc["datasets"])
    for d in doc["datasets"].values():
        for f in d["files"]:
            assert f["match"] in {"confirmed", "inferred", "unknown"}
            assert set(f) <= {"path", "bytes", "sha256", "match", "evidence", "encoding", "rows",
                              "n_columns", "columns", "date_ranges", "note"}
