"""LAPTOP_TEST.bat's Python part (eval/laptop_test.py), with a stand-in model and stand-in downloads.
The .bat file itself can only be run on Windows; here its text is checked."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from eval import laptop_test as lt
from pdf_factory import make_simple_pdf
from research_assistant.llm import LLMUnavailable
from research_assistant.retrieval import KeywordRetriever
from research_assistant.store import Store
from test_questions import FakeLLM, add_doc

ROOT = Path(__file__).resolve().parent.parent


def fake_fetch_factory(tmp_path, calls):
    src = tmp_path / "src.pdf"
    make_simple_pdf(src, text="A tiny stand-in paper about residual networks. " * 40)
    blob = src.read_bytes()

    def fetch(url):
        calls.append(url)
        return blob
    return fetch


def test_papers_are_downloaded_once_and_resumed(tmp_path):
    calls: list = []
    data = tmp_path / "laptop_test_data"
    fetch = fake_fetch_factory(tmp_path, calls)
    lt.download_papers(data, fetch)
    assert len(calls) == 8 and sorted(p.name for p in (data / "papers").iterdir()) == sorted(lt.PAPERS.values())
    assert all(u.startswith("https://arxiv.org/pdf/") for u in calls)
    lt.download_papers(data, fetch)
    assert len(calls) == 8                                   # nothing fetched again
    (data / "papers" / "gan.pdf").unlink()                   # one missing, one half-finished
    (data / "papers" / "gan.pdf.part").write_bytes(b"%PDF-1.7 cut off")
    lt.download_papers(data, fetch)
    assert len(calls) == 9 and not (data / "papers" / "gan.pdf.part").exists()


def test_a_page_that_is_not_a_pdf_stops_the_download(tmp_path):
    with pytest.raises(RuntimeError, match="did not send a PDF"):
        lt.download_papers(tmp_path / "d", lambda url: b"<html>busy</html>")


QS = [lt.Question("A1", "What weight decay does ResNet use?", "0.0001", "resnet.pdf"),
      lt.Question("A2", "What momentum does ResNet use?", "0.9", "resnet.pdf"),
      lt.Question("N1", "How many layers does GPT-3 have?")]


@pytest.fixture
def lib(tmp_path):
    st = Store(tmp_path / "laptop_test_data" / "library.sqlite")
    add_doc(st, "a" * 64, "resnet.pdf", {6: ["We use a weight decay of 0.0001 and a momentum of 0.9."]})
    yield st
    st.close()


def test_questions_are_saved_one_by_one_and_resumed(lib, tmp_path):
    data = tmp_path / "laptop_test_data"
    down = FakeLLM(error=LLMUnavailable("Ollama is not running on this computer (start the Ollama app)."))
    rows, stopped = lt.run_questions(KeywordRetriever(lib), down, data, QS, memory=lambda: 2100.0)
    assert rows == [] and "Ollama is not running" in stopped           # nothing saved without a real answer
    llm = FakeLLM("The weight decay is 0.0001 [P1].")
    rows, stopped = lt.run_questions(KeywordRetriever(lib), llm, data, QS[:1], memory=lambda: 2100.0)
    assert stopped == "" and [r["qid"] for r in rows] == ["A1"] and len(llm.calls) == 1
    with open(data / "answers.jsonl", "a", encoding="utf-8") as fh:  # the window was closed mid-write
        fh.write('{"qid": "A2", "quest')
    llm2 = FakeLLM("The momentum is 0.9 [P1].")
    rows, stopped = lt.run_questions(KeywordRetriever(lib), llm2, data, QS, memory=lambda: 2100.0)
    assert [r["qid"] for r in rows] == ["A1", "A2", "N1"]
    assert len(llm2.calls) == 1                                        # A1 kept, A2 asked again, N1 needs no model
    by = {r["qid"]: r for r in rows}
    assert by["A1"]["result"] == "right" and by["A2"]["result"] == "right" and by["N1"]["result"] == "right"
    assert by["A1"]["sources"] == ["[resnet.pdf, p. 6]"] and by["A1"]["model_memory_mb"] == 2100
    assert by["A1"]["seconds"] >= 0 and by["A1"]["app_memory_mb"] > 0


def test_judge():
    from research_assistant.questions import Answer
    from research_assistant.retrieval import Passage
    p = Passage("d", "resnet.pdf", 6, ["s"], "We use a weight decay of 0.0001.", label="[resnet.pdf, p. 6]")
    q = QS[0]
    assert lt.judge(q, Answer(q.text, "answered", "x", passages=[p])) == "right"
    assert lt.judge(q, Answer(q.text, "not_found", "Not found")).startswith("wrong (said Not found")
    other = Passage("d", "bert.pdf", 2, ["s"], "Unrelated.", label="[bert.pdf, p. 2]")
    assert lt.judge(q, Answer(q.text, "answered", "x", passages=[other])).startswith("wrong (answer")
    assert lt.judge(QS[2], Answer(QS[2].text, "not_found", "Not found")) == "right"
    assert lt.judge(QS[2], Answer(QS[2].text, "answered", "x", passages=[p])).startswith("wrong (answered")


def test_result_file_holds_everything_asked_for(lib, tmp_path):
    data = tmp_path / "laptop_test_data"
    rows, _ = lt.run_questions(KeywordRetriever(lib), FakeLLM("The weight decay is 0.0001 [P1]."), data,
                               QS, memory=lambda: None)
    out = tmp_path / "laptop_test_result.txt"
    lt.write_result(rows, out, questions=QS)
    text = out.read_text(encoding="utf-8")
    for q in QS:
        assert q.text in text
    assert "Answered so far: 3 of 3 questions" in text
    assert "Answer in the papers: 2 right" in text and "Answer NOT in the papers: 1 right Not found" in text
    assert "Source pages: [resnet.pdf, p. 6]" in text and "Full answer:" in text
    assert re.search(r"Time: [\d.]+ s   App memory: \d+ MB   Model memory: not reported", text)
    lt.write_result(rows[:1], out, note="Ollama is not running", questions=QS)
    assert "STOPPED: Ollama is not running" in out.read_text(encoding="utf-8")


def test_everything_stays_inside_its_folder(tmp_path):
    """Download, read and index write only into laptop_test_data (keyword index; meaning index below)."""
    work = tmp_path / "folder"
    work.mkdir()
    (work / "my_notes.txt").write_text("keep me")
    data = work / "laptop_test_data"
    lt.download_papers(data, fake_fetch_factory(tmp_path, []))
    store, _ = lt.build_library(data, vector=False)
    store.close()
    outside = {p for p in work.rglob("*") if data not in p.parents and p != data}
    assert outside == {work / "my_notes.txt"} and (work / "my_notes.txt").read_text() == "keep me"


def test_meaning_index_keeps_its_model_inside_the_folder(tmp_path):
    pytest.importorskip("chromadb")
    cached = Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2"
    if not (cached / "onnx" / "model.onnx").exists():
        pytest.skip("ChromaDB's small model is not on this machine")
    data = tmp_path / "laptop_test_data"
    shutil.copytree(cached, data / "embedding_model" / "all-MiniLM-L6-v2")   # stand-in for its download
    lt.download_papers(data, fake_fetch_factory(tmp_path, []))
    store, retriever = lt.build_library(data, vector=True)
    found = retriever.search("residual networks", 3)
    store.close()
    assert found and (data / "chroma").exists()


def test_check_ollama_messages(monkeypatch):
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    assert "Ollama is not running" in lt.check_ollama(f"http://127.0.0.1:{port}")


def test_check_ollama_with_and_without_the_model():
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    tags = {"models": []}

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            data = json.dumps(tags).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    host = f"http://127.0.0.1:{srv.server_port}"
    assert "not downloaded yet" in lt.check_ollama(host)
    tags["models"] = [{"name": "qwen2.5:3b"}]
    assert lt.check_ollama(host) == ""
    srv.shutdown()


def test_twenty_questions_ten_and_ten():
    assert len(lt.QUESTIONS) == 20
    assert sum(q.key is not None for q in lt.QUESTIONS) == 10
    assert {q.file for q in lt.QUESTIONS if q.file} <= set(lt.PAPERS.values())


# ----------------------------------------------------------------------------- the .bat file (text only)
BAT = (ROOT / "LAPTOP_TEST.bat").read_bytes().decode("ascii")


def test_bat_uses_windows_line_ends_and_only_official_links():
    assert "\r\n" in BAT and "\n" not in BAT.replace("\r\n", "")
    links = set(re.findall(r"https?://\S+", BAT))
    assert links == {"https://www.python.org/downloads/release/python-3119/",
                     "https://git-scm.com/downloads/win", "https://ollama.com/download/windows"}


def test_bat_asks_before_installing_and_states_sizes():
    ask = BAT.index("choice /C YN")
    assert ask < BAT.index("pip install") and ask < BAT.index("ollama pull") and ask < BAT.index("-m venv")
    assert "Total: about 2.2 GB to download" in BAT
    for item in ("225 MB", "83 MB", "1.9 GB", "11 MB"):
        assert item in BAT
    assert "if errorlevel 2 goto :said_no" in BAT


def test_bat_works_only_in_its_own_folder():
    assert 'cd /d "%~dp0"' in BAT
    assert "--no-cache-dir" in BAT                     # pip leaves no cache in the user's folders
    assert not re.search(r"\b(del|rmdir|rd|erase|move|xcopy|robocopy)\b", BAT, re.I)
