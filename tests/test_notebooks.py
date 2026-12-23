"""Run every notebook top to bottom on synthetic data. This checks that they work, not what they say."""

import re
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")

FOLDER = Path(__file__).resolve().parents[1] / "notebooks"
NOTEBOOKS = sorted(FOLDER.glob("*.ipynb"))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_runs_on_synthetic_data(path, monkeypatch):
    monkeypatch.setenv("STARTUP_OUTCOMES_DATASET", "synthetic")
    monkeypatch.setenv("STARTUP_DATA", "no-real-data-here")
    nb = nbformat.read(path, as_version=4)
    nbclient.NotebookClient(nb, timeout=600, kernel_name="python3",
                            resources={"metadata": {"path": str(FOLDER)}}).execute()


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_shows_provenance_first_and_no_rows(path):
    nb = nbformat.read(path, as_version=4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert "notebook_header" in code[0].source
    source = "\n".join(c.source for c in code)
    for banned in (".head(", ".sample(", ".tail(", '["name"]', "read_csv"):
        assert banned not in source, f"{path.name} uses {banned}"
    errors = [o for c in code for o in c.get("outputs", []) if o.output_type == "error"]
    assert not errors


def test_no_committed_page_names_a_local_folder():
    pages = [*NOTEBOOKS, *FOLDER.parent.glob("docs/*.md"), *FOLDER.parent.glob("docs/*.html"),
             *FOLDER.parent.glob("docs/results/*.json"), FOLDER.parent / "README.md"]
    local = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]|/home/\w+/")
    assert [p.name for p in pages if local.search(p.read_text(encoding="utf-8"))] == []
