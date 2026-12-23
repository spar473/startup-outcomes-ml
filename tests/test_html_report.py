"""The shared page must hold the results, no code, and nothing loaded from elsewhere."""

import json
import re

import pytest

pytest.importorskip("mistune")
from startup_outcomes import html_report  # noqa: E402
from startup_outcomes.registry import REPO  # noqa: E402

PNG = "iVBORw0KGgo="


def test_page_is_self_contained_and_shows_no_code(tmp_path):
    (tmp_path / "a.png").write_bytes(b"x")
    (tmp_path / "RESULT.md").write_text("# T\n\n![alt](a.png)\n\n[plan](PLAN.md) [out](https://x.org)\n")
    cells = [{"cell_type": "markdown", "source": ["# 1. First\n", "text"]},
             {"cell_type": "code", "source": ["secret_code()"], "outputs": [
                 {"data": {"image/png": PNG, "text/plain": ["<Figure>"]}},
                 {"data": {"text/html": ["<style scoped>x</style><table></table>"]}},
                 {"output_type": "stream", "text": ["a < b"]}]}]
    (tmp_path / "01.ipynb").write_text(json.dumps({"cells": cells}))
    page = html_report.build(tmp_path / "RESULT.md", tmp_path)
    assert "secret_code" not in page
    assert "a &lt; b" in page
    assert "PLAN.md" not in page
    assert 'href="https://x.org"' in page
    assert re.findall(r'src="(?!data:)', page) == []
    assert "First</a>" in page


def test_committed_page_is_current_and_loads_nothing_from_the_network():
    path = REPO / "docs" / "report.html"
    if not path.exists():
        pytest.skip("the page has not been built")
    page = path.read_text(encoding="utf-8")
    assert html_report.source_hash() in page, "run `startup-outcomes html`"
    assert not re.search(r'<(script|link|iframe)|src="(?!data:)', page)
