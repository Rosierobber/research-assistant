"""The page itself, run without a browser."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from pdf_factory import make_simple_pdf
from research_assistant import history
from research_assistant.answer import Answer
from research_assistant.ingest import ingest_file
from research_assistant.store import Store

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def folder(tmp_path):
    shutil.copy(ROOT / "app.py", tmp_path)
    (tmp_path / "config.yaml").write_text("database: data/library.sqlite\nvector_search: {enabled: false}\n")
    (tmp_path / "data").mkdir()
    status(tmp_path)
    return tmp_path


def status(folder, restore="ready", model="ready", text=""):
    (folder / "data" / "status.json").write_text(json.dumps(
        {"restore": {"state": restore, "text": text}, "model": {"state": model, "text": text}}))


def open_app(folder, page=None):
    at = AppTest.from_file(str(folder / "app.py"), default_timeout=30).run()
    if page:
        at.sidebar.radio[0].set_value(page).run()
    assert not at.exception
    return at


def words(at):
    return " ".join(str(e.value) for kind in ("markdown", "error", "warning", "info", "caption", "text", "success")
                    for e in getattr(at, kind))


def test_first_visit(folder):
    assert "Go to Library and add your PDFs." in words(open_app(folder))
    assert "No papers yet" in words(open_app(folder, "Library"))
    assert "Your Library is empty" in words(open_app(folder, "Questions"))


def test_library_and_answer_with_page(folder):
    pdf = folder / "data" / "papers" / "one.pdf"
    pdf.parent.mkdir()
    make_simple_pdf(pdf, "We use a weight decay of 0.0001.")
    with Store(folder / "data" / "library.sqlite") as s:
        r = ingest_file(s, pdf)
        history.add(s, Answer("Which weight decay?", "answered", "It is 0.0001.", "We use a weight decay of 0.0001.",
                              "one.pdf", "", r.doc_id, 1, "p. 1"))
    assert "1 paper(s)" in words(open_app(folder))
    at = open_app(folder, "Questions")
    assert "It is 0.0001." in words(at) and "p. 1" in words(at)
    at.checkbox[0].check().run()
    assert not at.exception


def test_problems_are_shown_not_hidden(folder):
    status(folder, model="problem", text="Ollama is not installed. Rebuild the codespace.")
    (folder / "data" / "last_save.json").write_text(json.dumps({"saved_at": "", "problem": "The repo is PUBLIC."}))
    text = words(open_app(folder))
    assert "Rebuild the codespace" in text and "The repo is PUBLIC." in text


def test_save_without_a_repo_says_so(folder):
    Store(folder / "data" / "library.sqlite").close()
    at = open_app(folder)
    at.sidebar.button[0].click().run()
    assert "No private repo is set" in words(at)


def test_search_page_shows_kept_results_and_retractions(folder):
    from research_assistant import paper_search as ps
    with Store(folder / "data" / "library.sqlite") as s:
        ps.prepare(s)
        ps.remember(s, "trees", ps.Found([
            ps.Record("Good Trees", ["A B"], 2020, doi="10.1/a", url="https://doi.org/10.1/a", found_in=["Crossref"], retraction=ps.CLEAR),
            ps.Record("Bad Trees", ["C D"], 2021, doi="10.1/b", url="https://doi.org/10.1/b", retraction=ps.RETRACTED)],
            ["arXiv was left out: it is busy."], 1))
    text = words(open_app(folder, "Search"))
    assert "Good Trees" in text and "RETRACTED" in text and "arXiv was left out" in text and "1 record(s) are not shown" in text


def test_literature_page(folder):
    from research_assistant import insights, literature
    pdf = folder / "data" / "papers" / "one.pdf"
    pdf.parent.mkdir()
    make_simple_pdf(pdf, "We propose TreeNet for tables.")
    assert "Your Library is empty" in words(open_app(folder, "Literature"))
    with Store(folder / "data" / "library.sqlite") as s:
        d = ingest_file(s, pdf).doc_id
        insights.prepare(s)
        literature.save_cell(s, literature.Cell(d, "method", "found", [
            literature.Point("TreeNet", "We propose TreeNet for tables.", 1, "p. 1")]))
        literature.save_cell(s, literature.Cell(d, "dataset", "not_found"))
    at = open_app(folder, "Literature")
    text = words(at)
    assert "TreeNet" in text and "p. 1" in text and "3 cell(s) are empty" in text and "in these 1 papers" in text
    next(c for c in at.checkbox if c.label == "Show the page").check().run()
    assert not at.exception


def test_topic_is_kept(folder):
    at = open_app(folder)
    at.text_input[0].set_value("Small models")
    at.main.button[0].click().run()
    assert not at.exception and "Small models" in words(at)
