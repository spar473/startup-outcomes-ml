import json
import re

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


HAND_WRITTEN = ["README.md", "docs/RESULT.md", "docs/MODEL_CARD.md", "docs/MODEL_INFO_SHEET.md",
                "docs/RELATED_WORK.md", "docs/DATA_CARD.md"]


@pytest.mark.parametrize("page", HAND_WRITTEN)
def test_scores_quoted_by_hand_are_in_the_generated_tables(page):
    tables = report.RESULTS_DOC.read_text(encoding="utf-8")
    generated = set(re.findall(r"\d\.\d{3}", tables))
    # Paired differences are printed with four decimals there and quoted with three.
    generated |= {f"{abs(float(x)):.3f}" for x in re.findall(r"\d\.\d{4}", tables)}
    quoted = set(re.findall(r"(?<![\d.])0\.\d{3}(?!\d)", (REPO / page).read_text(encoding="utf-8")))
    assert quoted <= generated, sorted(quoted - generated)


@pytest.mark.parametrize("page", ["README.md", *(f"docs/{p.name}" for p in (REPO / "docs").glob("*.md"))])
def test_links_between_pages_work(page):
    path = REPO / page
    links = re.findall(r"\]\((?!https?:|#)([^)#\s]+)", path.read_text(encoding="utf-8"))
    assert [x for x in links if not (path.parent / x).exists()] == []
