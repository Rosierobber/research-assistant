"""Scores on the three arXiv papers, using their LaTeX source as the answer key.

Skipped unless the papers are in eval_data/ (python -m eval.arxiv_eval --download).
Thresholds unchanged since step 1. A paper with no LaTeX key gets the reader checks only.
"""
from pathlib import Path

import pytest

from eval.arxiv_eval import DATA, PAPERS, SPEC_PAPERS, evaluate_paper

pytestmark = pytest.mark.arxiv


def _rate(s: str) -> float:
    found, total = s.split(" ")[0].split("/")
    return int(found) / int(total)


@pytest.mark.parametrize("aid", list(PAPERS))
def test_arxiv_paper(aid):
    if not (DATA / aid / "paper.pdf").exists():
        if aid in SPEC_PAPERS:
            pytest.skip(f"{PAPERS[aid]} not downloaded (run: python -m eval.arxiv_eval --download)")
        pytest.skip(f"{PAPERS[aid]} not downloaded (extra paper)")
    rep = evaluate_paper(aid)
    print(rep)
    assert rep["status"] == "ok"
    assert rep["chunks_still_containing_arxiv_stamp"] == 0
    assert rep["mixed_column_text"] == 0, rep["mixed_column_examples"]
    if rep["key_problem"]:
        # no LaTeX answer key (e.g. 1412.6980): only reader checks are possible
        # no LaTeX answer key (e.g. 1412.6980): the reader checks above and below are the whole test
        assert len(rep["headings_found"]) > 0 and rep["front_matter_chunks"] < rep["chunks"]
        assert _rate(rep["page_mapping_accuracy"]) >= 0.98
        return
    assert _rate(rep["heading_recall"]) >= 0.9
    assert _rate(rep["paragraph_coverage"]) >= 0.8
    assert _rate(rep["reading_order_adjacent"]) >= 0.95
    assert _rate(rep["page_mapping_accuracy"]) >= 0.98
    if rep["hyphen_repair_accuracy"] != "n/a (0 cases)":
        assert _rate(rep["hyphen_repair_accuracy"]) >= 0.9
