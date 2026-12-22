import json

import numpy as np
import pandas as pd
import pytest

from startup_outcomes.cli import run
from startup_outcomes.evaluate import metrics
from startup_outcomes.ingest import SchemaError, load
from startup_outcomes.registry import RegistryError


def test_schema_error_names_missing_columns(synth_dir, tmp_path):
    for f in synth_dir.iterdir():
        (tmp_path / f.name).write_bytes(f.read_bytes())
    df = pd.read_csv(tmp_path / "ipos.csv").drop(columns=["public_at"])
    df.to_csv(tmp_path / "ipos.csv", index=False)
    with pytest.raises(SchemaError, match="public_at"):
        load(tmp_path)


def test_loader_keeps_companies_only(tables):
    assert tables.companies["company_id"].str.startswith("c:").all()


def test_metrics_on_perfect_and_constant_scores():
    y = np.array([0, 0, 1, 1])
    assert metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))["roc_auc"] == 1.0
    assert metrics(y, np.full(4, 0.5))["roc_auc"] == 0.5


def test_real_data_folder_must_be_loaded_by_id(synth_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("STARTUP_DATA", str(synth_dir))
    with pytest.raises(RegistryError, match="by its id"):
        run(str(synth_dir), str(tmp_path), 2005, 2011, 24)


def test_end_to_end_on_synthetic(synth_dir, tmp_path):
    summary = run(str(synth_dir), str(tmp_path), 2005, 2011, 24)
    assert summary["folds"] >= 2
    # `run` is a development command: it names the sealed cutoff but must not score it.
    scored = pd.read_csv(tmp_path / "walk_forward_metrics.csv")["test_cutoff"]
    assert scored.max() < summary["sealed_test_cutoff_not_scored"]
    assert set(summary["walk_forward_mean"]) == {"base_rate", "logistic", "boosting"}
    assert (tmp_path / "walk_forward_metrics.csv").exists()
    assert json.loads((tmp_path / "summary.json").read_text())["horizon_months"] == 24
    # The synthetic snapshot is leaky by construction, so the naive replication
    # must look better than the honest ladder. This checks the demo still shows
    # the gap; it says nothing about real data.
    best_honest = max(v["roc_auc"] for v in summary["walk_forward_mean"].values())
    assert summary["naive_replication"]["roc_auc"] > best_honest
