import shutil
import subprocess
import sys
from pathlib import Path

from pdf_factory import make_paper, make_simple_pdf
from research_assistant.ingest import ingest_file, ingest_paths
from research_assistant.store import Store

ROOT = Path(__file__).resolve().parent.parent


def test_read_store_and_skip_unchanged(tmp_path):
    pdf = tmp_path / "lib" / "paper.pdf"
    pdf.parent.mkdir()
    make_paper(pdf, seed=1)
    with Store(tmp_path / "lib.sqlite") as st:
        r1 = ingest_file(st, pdf)
        assert r1.status == "ok" and r1.sentences > 20 and r1.chunks > 5
        sents = st.sentences(r1.doc_id)
        assert all(s["page"] >= 1 for s in sents)
        assert len({s["sentence_id"] for s in sents}) == len(sents)
        r2 = ingest_file(st, pdf)
        assert r2.status == "unchanged"


def test_forced_reread_keeps_ids_and_edits(tmp_path):
    pdf = tmp_path / "paper.pdf"
    make_paper(pdf, seed=2)
    with Store(tmp_path / "lib.sqlite") as st:
        r1 = ingest_file(st, pdf)
        ids1 = [s["sentence_id"] for s in st.sentences(r1.doc_id)]
        st.update_working_text(ids1[3], "My edited sentence.")
        r2 = ingest_file(st, pdf, settings={"max_chunk_chars": 500}, force=True)
        rows = st.sentences(r2.doc_id)
        assert [s["sentence_id"] for s in rows] == ids1  # IDs do not depend on chunk size
        edited = [s for s in rows if s["sentence_id"] == ids1[3]][0]
        assert edited["text"] == "My edited sentence." and edited["original_text"] != edited["text"]


def test_changed_file_is_read_again_old_sentences_kept(tmp_path):
    pdf = tmp_path / "paper.pdf"
    make_paper(pdf, seed=3)
    with Store(tmp_path / "lib.sqlite") as st:
        r1 = ingest_file(st, pdf)
        make_paper(pdf, seed=4)  # new content at the same path
        r2 = ingest_file(st, pdf)
        assert r2.status == "ok" and r2.doc_id != r1.doc_id and "changed" in r2.message
        assert len(st.sentences(r1.doc_id)) == r1.sentences  # locked originals kept


def test_duplicate_content_other_path(tmp_path):
    a = tmp_path / "a.pdf"
    make_paper(a, seed=5)
    b = tmp_path / "copy.pdf"
    shutil.copy(a, b)
    with Store(tmp_path / "lib.sqlite") as st:
        assert ingest_file(st, a).status == "ok"
        assert ingest_file(st, b).status == "duplicate"


def test_batch_continues_after_bad_files(tmp_path):
    folder = tmp_path / "papers"
    folder.mkdir()
    make_paper(folder / "good.pdf", seed=6)
    (folder / "junk.pdf").write_bytes(b"not a pdf")
    make_simple_pdf(folder / "locked.pdf", encrypt_user_pw="pw")
    (folder / "empty.pdf").write_bytes(b"")
    (folder / "notes.txt").write_text("ignored")
    with Store(tmp_path / "lib.sqlite") as st:
        reports = {Path(r.path).name: r.status for r in ingest_paths(st, [folder])}
        assert reports == {"empty.pdf": "empty", "good.pdf": "ok", "junk.pdf": "corrupt", "locked.pdf": "encrypted"}
        # failed files are remembered too, so an unchanged bad file is skipped next time
        again = {Path(r.path).name: r.status for r in ingest_paths(st, [folder])}
        assert set(again.values()) == {"unchanged"}


def test_cli_read(tmp_path):
    pdf = tmp_path / "paper.pdf"
    make_paper(pdf, seed=7)
    cfg = tmp_path / "config.yaml"
    cfg.write_text("database: data/lib.sqlite\n", encoding="utf-8")
    out = subprocess.run([sys.executable, "-m", "research_assistant", "--config", str(cfg), "read", str(pdf)],
                         cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "[ok]" in out.stdout and "Summary: ok=1" in out.stdout
    assert (tmp_path / "data" / "lib.sqlite").exists()
