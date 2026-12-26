import sqlite3

import pytest

from research_assistant.store import Store


def _store_with_sentence(tmp_path):
    st = Store(tmp_path / "db" / "lib.sqlite")
    st.save_document(doc_id="d1", path=str(tmp_path / "a.pdf"), size_bytes=10, status="ok", message="",
                     page_count=1, scanned_pages=[],
                     pages=[dict(page=1, kind="text", chars=10, columns=1, image_cover=0.0, error="")],
                     chunks=[dict(chunk_id="d1:0", chunk_index=0, section="1 Intro", section_number="1",
                                  level=1, page_start=1, page_end=1, text="Hello there.")],
                     sentences=[dict(sentence_id="S-1", chunk_id="d1:0", sent_index=0, page=1,
                                     section="1 Intro", original_text="Hello there.")])
    return st


def test_original_text_is_locked(tmp_path):
    st = _store_with_sentence(tmp_path)
    with pytest.raises(sqlite3.IntegrityError, match="locked"):
        st.conn.execute("UPDATE sentences SET original_text = 'changed' WHERE sentence_id = 'S-1'")
    assert st.sentences("d1")[0]["original_text"] == "Hello there."


def test_sentences_cannot_be_deleted(tmp_path):
    st = _store_with_sentence(tmp_path)
    with pytest.raises(sqlite3.IntegrityError, match="cannot be deleted"):
        st.conn.execute("DELETE FROM sentences")
    assert len(st.sentences("d1")) == 1


def test_sentence_id_cannot_change(tmp_path):
    st = _store_with_sentence(tmp_path)
    with pytest.raises(sqlite3.IntegrityError, match="stable"):
        st.conn.execute("UPDATE sentences SET sentence_id = 'S-2'")


def test_working_copy_is_editable_and_original_stays(tmp_path):
    st = _store_with_sentence(tmp_path)
    st.update_working_text("S-1", "Hi there.")
    row = st.sentences("d1")[0]
    assert row["text"] == "Hi there." and row["original_text"] == "Hello there."


def test_resave_does_not_overwrite_original_or_edit(tmp_path):
    st = _store_with_sentence(tmp_path)
    st.update_working_text("S-1", "Edited.")
    st.save_document(doc_id="d1", path=str(tmp_path / "a.pdf"), size_bytes=10, status="ok", message="",
                     page_count=1, scanned_pages=[], pages=[], chunks=[],
                     sentences=[dict(sentence_id="S-1", chunk_id="d1:0", sent_index=0, page=1,
                                     section="1 Intro", original_text="Something else.")])
    row = st.sentences("d1")[0]
    assert row["original_text"] == "Hello there." and row["text"] == "Edited."
