import json

import pytest

from startup_outcomes import report
from startup_outcomes.registry import REPO

RESULTS = REPO / "docs" / "results"


def test_committed_results_page_matches_the_saved_results():
    assert report.RESULTS_DOC.read_text(encoding="utf-8") == report.build(RESULTS)


@pytest.mark.parametrize("path", sorted(RESULTS.glob("*.json")), ids=lambda p: p.stem)
def test_saved_results_are_real_aggregates_from_committed_code(path):
    r = json.loads(path.read_text(encoding="utf-8"))
    p = r["provenance"]
    assert not p["synthetic"]
    assert "uncommitted" not in p["commit"]
    assert "company_id" not in path.read_text(encoding="utf-8")


def test_sections_without_a_result_are_left_out(tmp_path):
    text = report.build(tmp_path)
    assert "Sealed test" not in text
    assert text.startswith("# Results")
