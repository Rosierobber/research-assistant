"""Step 2: GitHub Sync, read only. Uses throwaway local repos; real GitHub sign-in is laptop-only."""
from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from research_assistant import gitsync
from research_assistant.gitsync import (RepoSettings, SyncError, check_source, diff_csv, layout_report,
                                        repos_from_config, sync_repo, value_forms_in_line)
from research_assistant.store import Store

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")

ENV = dict(os.environ, GIT_AUTHOR_NAME="Test", GIT_AUTHOR_EMAIL="t@example.invalid",
           GIT_COMMITTER_NAME="Test", GIT_COMMITTER_EMAIL="t@example.invalid")

CSV1 = "model,accuracy,f1\nVGG16,0.912,0.88\nResNet50,0.934,0.91\nCustomCNN,0.871,0.85\n"
CSV2 = "model,accuracy,f1\nVGG16,0.905,0.88\nResNet50,0.934,0.91\nCustomCNN,0.871,0.86\n"
TEX = r"""\section{Results}
VGG16 reaches 91.2\% accuracy on the test set.
ResNet50 is best with an accuracy of 0.934.
Figure~\ref{fig:acc} shows the accuracy of all models.
\begin{figure}\includegraphics[width=\linewidth]{figures/accuracy}
\caption{Accuracy per model.}\label{fig:acc}\end{figure}
The learning rate was 0.001 for all runs.
The loss curve is in Figure~\ref{fig:loss}.
"""


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, env=ENV, check=True, capture_output=True, text=True).stdout


def write(root: Path, rel: str, data: str | bytes) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data.encode() if isinstance(data, str) else data)


def commit(root: Path, msg: str) -> str:
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", msg)
    return git(root, "rev-parse", "HEAD").strip()


@pytest.fixture
def paper_repo(tmp_path):
    root = tmp_path / "paper-repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    write(root, "code/train.py", "print('train')\n")
    write(root, "results/accuracy.csv", CSV1)
    write(root, "figures/accuracy.png", b"\x89PNG fake")
    write(root, "figures/loss.png", b"\x89PNG fake")
    write(root, "paper/main.tex", TEX)
    c1 = commit(root, "first")
    return root, c1


def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
            st = p.stat()
            h.update(str(st.st_mtime_ns).encode())
    return h.hexdigest()


# ----------------------------------------------------------------------------- sign-in safety
@pytest.mark.parametrize("bad", [
    "https://ghp_abc123@github.com/u/r.git",
    "https://user:pass@github.com/u/r.git",
    "https://x-access-token:tok@github.com/u/r.git",
    "https://github.com/u/r.git?access_token=abc",
])
def test_address_with_a_token_is_refused(bad, tmp_path):
    with pytest.raises(SyncError, match="token"):
        check_source(bad)
    with Store(tmp_path / "l.sqlite") as st:
        rep = sync_repo(st, RepoSettings("r", bad), tmp_path / "cache")
        assert rep.status == "error"
        row = st.conn.execute("SELECT source, report_json FROM sync_runs").fetchone()
        assert "tok" not in row["source"] and "pass" not in row["source"] and "ghp_" not in row["source"]
        assert "ghp_abc123" not in row["report_json"] and "user:pass" not in row["report_json"]
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("ok", ["https://github.com/u/r.git", "git@github.com:u/r.git",
                                "ssh://git@github.com/u/r.git", "C:/Users/me/paper"])
def test_plain_addresses_are_accepted(ok):
    assert check_source(ok) == ok


def test_git_error_message_never_shows_a_sign_in(monkeypatch):
    class P:
        returncode = 128
        stdout = b""
        stderr = b"fatal: unable to access 'https://ghp_secret@github.com/u/r.git/': 403"
    monkeypatch.setattr(gitsync.subprocess, "run", lambda *a, **k: P())
    with pytest.raises(SyncError) as e:
        gitsync.run_git(["fetch"])
    assert "ghp_secret" not in str(e.value)


def test_git_not_installed(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(gitsync.subprocess, "run", boom)
    with pytest.raises(SyncError, match="Git is not installed"):
        gitsync.run_git(["status"])


# ----------------------------------------------------------------------------- GitHub-style repo (mirror)
def test_first_sync_records_the_commit(paper_repo, tmp_path):
    root, c1 = paper_repo
    with Store(tmp_path / "l.sqlite") as st:
        rep = sync_repo(st, RepoSettings("paper", root.as_uri()), tmp_path / "cache")
        assert rep.status == "first" and rep.commit_id == c1 and rep.branch == "main"
        assert len(rep.commit_id) == 40
        row = st.conn.execute("SELECT commit_id, status FROM sync_runs").fetchone()
        assert row["commit_id"] == c1
    mirror = tmp_path / "cache" / "paper.git"
    assert (mirror / "HEAD").exists() and not (mirror / "results").exists()   # bare: no working files
    assert git(mirror, "config", "remote.origin.pushurl").strip() == "PUSH-DISABLED-READ-ONLY"


def test_changed_csv_values_and_affected_paper_lines(paper_repo, tmp_path):
    root, c1 = paper_repo
    with Store(tmp_path / "l.sqlite") as st:
        repo = RepoSettings("paper", root.as_uri())
        sync_repo(st, repo, tmp_path / "cache")
        write(root, "results/accuracy.csv", CSV2)
        c2 = commit(root, "rerun")
        rep = sync_repo(st, repo, tmp_path / "cache")
        assert rep.status == "ok" and rep.commit_id == c2 and rep.previous_commit == c1
        [d] = rep.csv_changes
        cells = {(c.row, c.column): (c.old, c.new) for c in d.cells}
        assert cells == {("VGG16", "accuracy"): ("0.912", "0.905"), ("CustomCNN", "f1"): ("0.85", "0.86")}
        by_line = {p.line: p for p in rep.paper_lines}
        assert set(by_line) == {2, 4, 5}
        assert "old value 0.912" in by_line[2].reasons[0] and "percentage" in by_line[2].reasons[0]
        assert "refers to the figure fig:acc" in by_line[4].reasons[0]   # Figure~\ref{fig:acc}
        assert "uses accuracy" in by_line[5].reasons[0]                  # \includegraphics{figures/accuracy}
        # line 3: unchanged ResNet value and the word "accuracy" in a sentence; 7, 8: unrelated
        assert not {3, 6, 7, 8} & set(by_line)
        text = rep.render()
        assert "[VGG16, accuracy] 0.912 -> 0.905" in text and "paper/main.tex line 2" in text
        runs = st.conn.execute("SELECT commit_id FROM sync_runs ORDER BY run_id").fetchall()
        assert [r[0] for r in runs] == [c1, c2]


def test_no_new_commit(paper_repo, tmp_path):
    root, _ = paper_repo
    with Store(tmp_path / "l.sqlite") as st:
        repo = RepoSettings("paper", root.as_uri())
        sync_repo(st, repo, tmp_path / "cache")
        rep = sync_repo(st, repo, tmp_path / "cache")
        assert rep.status == "unchanged" and "No new commit" in rep.message


def test_rewritten_history_lists_every_csv_as_new(paper_repo, tmp_path):
    root, _ = paper_repo
    with Store(tmp_path / "l.sqlite") as st:
        repo = RepoSettings("paper", root.as_uri())
        sync_repo(st, repo, tmp_path / "cache")
        write(root, "results/accuracy.csv", CSV2)
        git(root, "add", "-A")
        git(root, "commit", "-q", "--amend", "-m", "rewritten")
        git(root, "reflog", "expire", "--expire=now", "--all")
        git(root, "gc", "-q", "--prune=now")
        shutil.rmtree(tmp_path / "cache")          # the mirror forgets the old commit too
        rep = sync_repo(st, repo, tmp_path / "cache")
        assert rep.status == "ok" and "no longer in the repo" in rep.message
        assert [d.status for d in rep.csv_changes] == ["added"]


def test_missing_branch_is_an_error(paper_repo, tmp_path):
    root, _ = paper_repo
    with Store(tmp_path / "l.sqlite") as st:
        rep = sync_repo(st, RepoSettings("paper", root.as_uri(), branch="nope"), tmp_path / "cache")
        assert rep.status == "error" and "nope" in rep.message


def test_unreachable_repo_is_an_error_not_a_crash(tmp_path):
    with Store(tmp_path / "l.sqlite") as st:
        rep = sync_repo(st, RepoSettings("gone", (tmp_path / "missing").as_uri()), tmp_path / "cache")
        assert rep.status == "error" and "failed" in rep.message


# ----------------------------------------------------------------------------- repo already on the laptop
def test_folder_repo_is_never_changed(paper_repo, tmp_path):
    root, c1 = paper_repo
    write(root, "paper/main.tex", TEX + "uncommitted line\n")   # work in progress, not committed
    before = tree_hash(root)
    with Store(tmp_path / "l.sqlite") as st:
        rep = sync_repo(st, RepoSettings("local", str(root)), tmp_path / "cache")
        assert rep.status == "first" and rep.commit_id == c1
        assert "not committed" in rep.message
    assert tree_hash(root) == before          # every file, .git included, byte for byte and time stamp
    assert not (tmp_path / "cache").exists()  # no copy is made of a folder repo


def test_settings_in_a_repo_cannot_run_programs(paper_repo, tmp_path):
    root, _ = paper_repo
    marker = tmp_path / "ran.txt"
    script = tmp_path / "evil.sh"
    script.write_text(f"#!/bin/sh\necho ran > {marker}\n")
    script.chmod(0o755)
    git(root, "config", "core.fsmonitor", str(script))
    with Store(tmp_path / "l.sqlite") as st:
        sync_repo(st, RepoSettings("local", str(root)), tmp_path / "cache")
    assert not marker.exists()


# ----------------------------------------------------------------------------- pieces
def test_layout_and_chart_csv_pairs():
    files = ["code/a.py", "results/accuracy.csv", "results/timing.csv", "figures/accuracy.png",
             "figures/loss.pdf", "paper/main.tex"]
    lay = layout_report(files)
    assert lay["missing_folders"] == []
    assert lay["pairs"]["results/accuracy.csv"] == ["figures/accuracy.png"]
    assert lay["csv_without_chart"] == ["results/timing.csv"]
    assert lay["chart_without_csv"] == ["figures/loss.pdf"]
    assert layout_report(["results/x.csv"])["missing_folders"] == ["code", "figures", "paper"]


def test_csv_rows_and_columns_added_and_removed():
    old = b"model,acc\nA,1.5\nB,2.5\n"
    new = b"model,acc,loss\nA,1.50\nC,3.5,0.2\n"
    d = diff_csv("results/x.csv", old, new)
    assert d.cells == []                       # 1.5 and 1.50 are the same value
    assert d.rows_added == ["C"] and d.rows_removed == ["B"] and d.columns_added == ["loss"]


def test_csv_without_row_names_uses_row_numbers():
    d = diff_csv("results/x.csv", b"epoch,loss\n1,0.52\n2,0.41\n", b"epoch,loss\n1,0.52\n2,0.39\n")
    assert [(c.row, c.column, c.old, c.new) for c in d.cells] == [("row 2", "loss", "0.41", "0.39")]


def test_csv_with_semicolons_and_layout_only_change():
    d = diff_csv("results/x.csv", b"a;b\n1;2\n", b"a ; b\n1 ; 2\n")
    assert d.cells == [] and "no value changed" in d.note


def test_value_forms_in_paper_lines():
    assert value_forms_in_line("0.912", r"reaches 91.2\% accuracy").startswith("as a percentage")
    assert value_forms_in_line("0.912", "accuracy of 0.912").startswith("exact")
    assert value_forms_in_line("0.9123", "accuracy of 0.91").startswith("rounded")
    assert value_forms_in_line("0.912", "we use 91 images") == ""
    assert value_forms_in_line("5", "trained for 5 epochs") == ""         # one digit matches everywhere


def test_docx_paper_paragraphs(paper_repo, tmp_path):
    root, _ = paper_repo
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml",
                   '<w:document><w:body><w:p><w:r><w:t>Intro text.</w:t></w:r></w:p>'
                   '<w:p><w:r><w:t>VGG16 reaches 0.912 </w:t></w:r><w:r><w:t>accuracy.</w:t></w:r></w:p>'
                   '</w:body></w:document>')
    write(root, "paper/draft.docx", buf.getvalue())
    commit(root, "docx")
    with Store(tmp_path / "l.sqlite") as st:
        repo = RepoSettings("paper", root.as_uri())
        sync_repo(st, repo, tmp_path / "cache")
        write(root, "results/accuracy.csv", CSV2)
        commit(root, "rerun")
        rep = sync_repo(st, repo, tmp_path / "cache")
        docx = [p for p in rep.paper_lines if p.file == "paper/draft.docx"]
        assert [(p.line, p.text) for p in docx] == [(2, "VGG16 reaches 0.912 accuracy.")]


def test_repos_from_config():
    repos = repos_from_config({"repos": [{"name": "a", "url": "https://github.com/u/a.git"},
                                         {"name": "b", "folder": "C:/p/b", "branch": "dev"}]})
    assert [(r.name, r.is_folder, r.branch) for r in repos] == [("a", False, ""), ("b", True, "dev")]
    with pytest.raises(SyncError):
        repos_from_config({"repos": [{"name": "x"}]})
    with pytest.raises(SyncError):
        gitsync.RepoReader(RepoSettings("../bad", "https://github.com/u/a.git"), Path("."))


def test_cli_sync_and_ask(paper_repo, tmp_path, capsys):
    from research_assistant.cli import main
    root, c1 = paper_repo
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"database: lib.sqlite\nllm: {{backend: none}}\n"
                   f"sync:\n  cache_dir: repos\n  repos:\n    - {{name: paper, url: '{root.as_uri()}'}}\n")
    assert main(["--config", str(cfg), "sync"]) == 0
    out = capsys.readouterr().out
    assert c1 in out and "[first] paper" in out
    assert main(["--config", str(cfg), "ask", "What is the learning rate?"]) == 0
    assert capsys.readouterr().out.strip().startswith("Not found")


def test_result_name_is_matched_as_a_file_name_not_a_word():
    from research_assistant.gitsync import _names_file
    assert _names_file("accuracy", "see results/accuracy.csv")
    assert _names_file("accuracy", r"\includegraphics{accuracy}")
    assert not _names_file("accuracy", "the accuracy of all models")
    assert not _names_file("accuracy", "we report accuracy.")
    assert not _names_file("accuracy", "loss-accuracy.csv")


# ----------------------------------------------------------------------------- review round 1: warnings stay open
CSV_A = "model,accuracy\nResNet50,0.941\nVGG16,0.902\n"
CSV_B = "model,accuracy\nResNet50,0.938\nVGG16,0.902\n"
TEX_A = "\\section{Results}\nResNet50 reaches 94.1\\% accuracy.\nVGG16 is lower.\n"


@pytest.fixture
def warn_repo(tmp_path):
    root = tmp_path / "w"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    for d in ("code", "figures"):
        write(root, f"{d}/.keep", "")
    write(root, "results/accuracy.csv", CSV_A)
    write(root, "paper/main.tex", TEX_A)
    commit(root, "first")
    return root


def _open(rep):
    return [(w["paper_file"], w["old_value"], w["new_value"]) for w in rep.open_warnings if w["kind"] == "old_value"]


def test_warning_stays_open_until_the_paper_is_fixed(warn_repo, tmp_path):
    root = warn_repo
    with Store(tmp_path / "l.sqlite") as st:
        repo = RepoSettings("w", root.as_uri())
        sync_repo(st, repo, tmp_path / "cache")
        write(root, "results/accuracy.csv", CSV_B)                     # 0.941 -> 0.938, paper still 94.1%
        commit(root, "rerun")
        r1 = sync_repo(st, repo, tmp_path / "cache")
        assert _open(r1) == [("paper/main.tex", "0.941", "0.938")]
        assert r1.open_warnings[0]["current_lines"] == [[2, "ResNet50 reaches 94.1\\% accuracy."]]
        r2 = sync_repo(st, repo, tmp_path / "cache")                   # sync again, nothing new
        assert r2.status == "unchanged" and _open(r2) == _open(r1)
        assert "OPEN WARNINGS (1)" in r2.render()
        write(root, "code/train.py", "print('x')\n")                   # unrelated commit
        commit(root, "unrelated")
        r3 = sync_repo(st, repo, tmp_path / "cache")
        assert r3.csv_changes == [] and _open(r3) == _open(r1)
        assert len(st.conn.execute("SELECT * FROM sync_warnings").fetchall()) == 1   # not duplicated
        write(root, "paper/main.tex", TEX_A.replace("94.1", "93.8"))   # the paper is fixed
        commit(root, "fix paper")
        r4 = sync_repo(st, repo, tmp_path / "cache")
        assert _open(r4) == []
        assert r4.closed_warnings and "no longer prints 0.941" in r4.closed_warnings[0]["close_note"]
        r5 = sync_repo(st, repo, tmp_path / "cache")
        assert r5.open_warnings == [] and r5.closed_warnings == []


def test_warning_can_be_dismissed(warn_repo, tmp_path):
    from research_assistant.gitsync import dismiss_warning
    root = warn_repo
    with Store(tmp_path / "l.sqlite") as st:
        repo = RepoSettings("w", root.as_uri())
        sync_repo(st, repo, tmp_path / "cache")
        write(root, "results/accuracy.csv", CSV_B)
        commit(root, "rerun")
        wid = sync_repo(st, repo, tmp_path / "cache").open_warnings[0]["warning_id"]
        assert dismiss_warning(st, wid)
        assert not dismiss_warning(st, wid)                            # already closed
        assert sync_repo(st, repo, tmp_path / "cache").open_warnings == []


def test_warning_closes_when_the_csv_goes_back(warn_repo, tmp_path):
    root = warn_repo
    with Store(tmp_path / "l.sqlite") as st:
        repo = RepoSettings("w", root.as_uri())
        sync_repo(st, repo, tmp_path / "cache")
        write(root, "results/accuracy.csv", CSV_B)
        commit(root, "rerun")
        sync_repo(st, repo, tmp_path / "cache")
        write(root, "results/accuracy.csv", CSV_A)
        commit(root, "back")
        rep = sync_repo(st, repo, tmp_path / "cache")
        assert _open(rep) == [] and "back to 0.941" in rep.closed_warnings[0]["close_note"]


def test_warning_survives_lines_moving(warn_repo, tmp_path):
    root = warn_repo
    with Store(tmp_path / "l.sqlite") as st:
        repo = RepoSettings("w", root.as_uri())
        sync_repo(st, repo, tmp_path / "cache")
        write(root, "results/accuracy.csv", CSV_B)
        commit(root, "rerun")
        sync_repo(st, repo, tmp_path / "cache")
        write(root, "paper/main.tex", "\\section{Intro}\nNew text.\n" + TEX_A)   # old value moves to line 4
        commit(root, "more text")
        rep = sync_repo(st, repo, tmp_path / "cache")
        assert rep.open_warnings[0]["current_lines"] == [[4, "ResNet50 reaches 94.1\\% accuracy."]]


def test_cli_lists_and_dismisses_warnings(warn_repo, tmp_path, capsys):
    from research_assistant.cli import main
    root = warn_repo
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"database: lib.sqlite\nsync:\n  cache_dir: repos\n  repos:\n    - {{name: w, url: '{root.as_uri()}'}}\n")
    main(["--config", str(cfg), "sync"])
    write(root, "results/accuracy.csv", CSV_B)
    commit(root, "rerun")
    main(["--config", str(cfg), "sync"])
    capsys.readouterr()
    assert main(["--config", str(cfg), "sync", "--warnings"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("#1 [w] paper/main.tex line 2")
    assert main(["--config", str(cfg), "sync", "--dismiss", "1"]) == 0
    assert main(["--config", str(cfg), "sync", "--warnings"]) == 0
    assert "No open warnings." in capsys.readouterr().out
