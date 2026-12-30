"""Saving to the private repo and restoring in a new codespace. A local bare git repo stands in for GitHub."""
from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

from pdf_factory import make_simple_pdf
from research_assistant import backup as bk
from research_assistant.backup import Backup, repo_is_private
from research_assistant.ingest import ingest_file
from research_assistant.retrieval import KeywordRetriever
from research_assistant.store import Store


@pytest.fixture
def github(tmp_path):
    remote = tmp_path / "private.git"
    subprocess.run(["git", "init", "--quiet", "--bare", "-b", "main", str(remote)], check=True)
    return remote


class Codespace:
    def __init__(self, folder, remote, private=True):
        self.data = folder / "data"
        self.db = self.data / "library.sqlite"
        self.backup = Backup(str(remote), self.db, self.data / "papers", self.data / "backup",
                             usage=self.data / "usage", name=folder.name, is_private=lambda: private)

    def add_paper(self, name, text):
        pdf = self.data / "papers" / name
        pdf.parent.mkdir(parents=True, exist_ok=True)
        make_simple_pdf(pdf, [text])
        with Store(self.db) as s:
            return ingest_file(s, pdf)

    def rows(self, sql):
        with Store(self.db) as s:
            return [tuple(r) for r in s.conn.execute(sql)]


def everything(cs):
    conn = sqlite3.connect(cs.db)
    out = {t: sorted(map(repr, conn.execute(f'SELECT * FROM "{t}"'))) for t in bk._tables(conn)}
    conn.close()
    return out


def commits(remote):
    return int(subprocess.run(["git", "-C", str(remote), "rev-list", "--count", "main"],
                              capture_output=True, text=True).stdout or 0)


def test_deleted_codespace_loses_nothing(tmp_path, github):
    a = Codespace(tmp_path / "a", github)
    a.add_paper("one.pdf", "We use a weight decay of 0.0001. Accents: na\u00efve \u2028 caf\u00e9.")
    a.add_paper("two.pdf", "The model has 12 layers and a dropout of 0.1.")
    (a.data / "usage").mkdir()
    (a.data / "usage" / "a.json").write_text('{"months": {"2026-12": 90}}')
    before = everything(a)
    pdfs = {p.name: p.read_bytes() for p in (a.data / "papers").iterdir()}
    r = a.backup.save("test")
    assert r.status == "saved", r.message
    shutil.rmtree(a.data)

    b = Codespace(tmp_path / "b", github)
    r = b.backup.restore()
    assert r.status == "saved" and "2 paper(s)" in r.message
    assert everything(b) == before
    assert {p.name: p.read_bytes() for p in (b.data / "papers").iterdir()} == pdfs
    assert json.loads((b.data / "usage" / "a.json").read_text())["months"]["2026-12"] == 90
    with Store(b.db) as s:
        assert KeywordRetriever(s).search("weight decay", 3)[0].file_name == "one.pdf"
        with pytest.raises(sqlite3.IntegrityError):          # the locks on originals come back too
            s.conn.execute("UPDATE sentences SET original_text = 'x'")


def test_nothing_new_makes_no_new_save(tmp_path, github):
    a = Codespace(tmp_path / "a", github)
    a.add_paper("one.pdf", "Some text about layers.")
    assert a.backup.save().status == "saved"
    assert a.backup.save().status == "unchanged"
    assert commits(github) == 1


def test_public_or_unclear_repo_gets_nothing(tmp_path, github):
    for answer, word in ((False, "PUBLIC"), (None, "did not confirm")):
        a = Codespace(tmp_path / f"a{answer}", github, private=answer)
        a.add_paper("one.pdf", "Some text about layers.")
        r = a.backup.save()
        assert r.status == "error" and word in r.message
    assert commits(github) == 0


def test_two_codespaces_keep_both_sides(tmp_path, github):
    a, b = Codespace(tmp_path / "a", github), Codespace(tmp_path / "b", github)
    a.add_paper("one.pdf", "Paper one says ten layers.")
    b.add_paper("two.pdf", "Paper two says nine layers.")
    assert a.backup.save().status == "saved"
    assert b.backup.save().status == "saved"
    assert a.backup.restore().status == "saved"
    names = [("one.pdf",), ("two.pdf",)]
    assert a.rows("SELECT file_name FROM documents ORDER BY 1") == names
    assert b.rows("SELECT file_name FROM documents ORDER BY 1") == names


def test_same_file_name_with_other_content_keeps_both_pdfs(tmp_path, github):
    a, b = Codespace(tmp_path / "a", github), Codespace(tmp_path / "b", github)
    a.add_paper("paper.pdf", "First version.")
    b.add_paper("paper.pdf", "A different paper.")
    a.backup.save()
    assert b.backup.save().ok
    assert len(list((b.data / "papers").glob("*.pdf"))) == 2


def test_failed_restore_then_new_work_does_not_replace_the_saved_papers(tmp_path, github):
    a = Codespace(tmp_path / "a", github)
    for i in range(3):
        a.add_paper(f"p{i}.pdf", f"Saved paper number {i}.")
    a.backup.save()
    b = Codespace(tmp_path / "b", github)            # restore never ran here
    for i in range(4):
        b.add_paper(f"new{i}.pdf", f"New paper number {i}.")
    assert b.backup.save().status == "saved"
    assert b.rows("SELECT count(*) FROM documents") == [(7,)]


def test_numbered_rows_from_both_sides_are_kept(tmp_path, github):
    sql = "CREATE TABLE IF NOT EXISTS note (n INTEGER PRIMARY KEY AUTOINCREMENT, body TEXT)"
    spaces = [Codespace(tmp_path / x, github) for x in "ab"]
    for cs, text in zip(spaces, ("from a", "from b")):
        with Store(cs.db) as s:
            s.conn.execute(sql)
            s.conn.execute("INSERT INTO note(body) VALUES (?)", (text,))
            s.conn.commit()
        assert cs.backup.save().status == "saved"
    assert spaces[1].rows("SELECT body FROM note ORDER BY body") == [("from a",), ("from b",)]


def test_missing_work_is_brought_back_before_saving(tmp_path, github):
    a = Codespace(tmp_path / "a", github)
    a.add_paper("one.pdf", "Some text about layers.")
    a.backup.save()
    before = everything(a)
    a.db.unlink()
    (a.data / "papers" / "one.pdf").unlink()
    Store(a.db).close()
    assert a.backup.save().ok
    assert everything(a) == before and (a.data / "papers" / "one.pdf").exists()
    assert commits(github) == 1


def test_damaged_save_is_refused(tmp_path, github):
    a = Codespace(tmp_path / "a", github)
    a.add_paper("one.pdf", "Some text about layers.")
    a.backup.save()
    work = tmp_path / "w"
    subprocess.run(["git", "clone", "-q", str(github), str(work)], check=True)
    f = next((work / "database" / "sentences").glob("*.jsonl"))
    f.write_text(f.read_text().replace("layers", "lawyers"))
    subprocess.run("git -c user.name=x -c user.email=x commit -qam x && git push -q", shell=True, cwd=work, check=True)
    b = Codespace(tmp_path / "b", github)
    r = b.backup.restore()
    assert r.status == "error" and "damaged" in r.message and not b.db.exists()


def test_large_pdf_is_saved_in_parts(tmp_path, github, monkeypatch):
    monkeypatch.setattr(bk, "PART_BYTES", 300)
    a = Codespace(tmp_path / "a", github)
    a.add_paper("big.pdf", "Some text about layers.")
    original = (a.data / "papers" / "big.pdf").read_bytes()
    assert a.backup.save().ok
    b = Codespace(tmp_path / "b", github)
    assert b.backup.restore().ok
    assert (b.data / "papers" / "big.pdf").read_bytes() == original


def test_new_repo_with_a_readme_works(tmp_path, github):
    work = tmp_path / "w"
    subprocess.run(["git", "clone", "-q", str(github), str(work)], check=True, capture_output=True)
    (work / "README.md").write_text("# data")
    subprocess.run("git checkout -qb main; git add -A && git -c user.name=x -c user.email=x commit -qm x && "
                   "git push -q origin main", shell=True, cwd=work, check=True)
    a = Codespace(tmp_path / "a", github)
    assert a.backup.restore().ok
    a.add_paper("one.pdf", "Some text about layers.")
    assert a.backup.save().status == "saved"


def test_missing_repo_gives_a_next_step(tmp_path):
    a = Codespace(tmp_path / "a", tmp_path / "nowhere.git")
    a.add_paper("one.pdf", "Some text about layers.")
    r = a.backup.save()
    assert r.status == "error" and "Authorize" in r.message


class _Api(BaseHTTPRequestHandler):
    def do_GET(self):
        signed = self.headers.get("Authorization") == "Bearer good"
        private = self.path.endswith("/secret")
        code = 500 if self.path.endswith("/down") else 200 if signed or not private else 404
        self.send_response(code)
        self.end_headers()
        self.wfile.write(json.dumps({"private": private}).encode())

    def log_message(self, *a):
        pass


def test_privacy_check():
    srv = HTTPServer(("127.0.0.1", 0), _Api)
    Thread(target=srv.serve_forever, daemon=True).start()
    api = f"http://127.0.0.1:{srv.server_port}"
    assert repo_is_private("me/secret", "good", api) is True
    assert repo_is_private("me/secret", None, api) is True
    assert repo_is_private("me/open", "good", api) is False
    assert repo_is_private("me/open", None, api) is False
    assert repo_is_private("me/down", None, api) is None
    srv.shutdown()
