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
