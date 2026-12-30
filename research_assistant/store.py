"""SQLite store: documents, pages, chunks and sentences.

Every sentence has a stable ID and a locked original. The database refuses
any change to `original_text` and refuses to delete sentences, so the
original wording is always kept. The editable copy lives in `text`.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .textmatch import compact

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS documents (
    doc_id        TEXT PRIMARY KEY,          -- sha256 of the file bytes
    path          TEXT NOT NULL,             -- where it was first read
    file_name     TEXT NOT NULL,
    size_bytes    INTEGER NOT NULL,
    status        TEXT NOT NULL,
    message       TEXT NOT NULL DEFAULT '',
    page_count    INTEGER NOT NULL DEFAULT 0,
    scanned_pages TEXT NOT NULL DEFAULT '[]',
    read_at       TEXT NOT NULL,
    title         TEXT NOT NULL DEFAULT ''   -- as printed on page 1
);

-- Which content each file path had the last time it was read.
CREATE TABLE IF NOT EXISTS files (
    path       TEXT PRIMARY KEY,
    doc_id     TEXT NOT NULL REFERENCES documents(doc_id),
    seen_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pages (
    doc_id      TEXT NOT NULL REFERENCES documents(doc_id),
    page        INTEGER NOT NULL,            -- PDF page index, first page = 1
    kind        TEXT NOT NULL,               -- text / scanned / blank / error
    chars       INTEGER NOT NULL,
    columns     INTEGER NOT NULL,
    image_cover REAL NOT NULL,
    error       TEXT NOT NULL DEFAULT '',
    reading_order TEXT NOT NULL DEFAULT 'native',   -- native (the PDF's own text order) / geometry
    layout_uncertain INTEGER NOT NULL DEFAULT 0,    -- 1: check this page, its order may be wrong
    layout_note TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (doc_id, page)
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id       TEXT PRIMARY KEY,         -- doc_id:index
    doc_id         TEXT NOT NULL REFERENCES documents(doc_id),
    chunk_index    INTEGER NOT NULL,
    section        TEXT NOT NULL,
    section_number TEXT NOT NULL,
    level          INTEGER NOT NULL,
    page_start     INTEGER NOT NULL,
    page_end       INTEGER NOT NULL,
    text           TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sentences (
    sentence_id   TEXT PRIMARY KEY,
    doc_id        TEXT NOT NULL REFERENCES documents(doc_id),
    chunk_id      TEXT NOT NULL,
    sent_index    INTEGER NOT NULL,          -- order within the document
    page          INTEGER NOT NULL,          -- page where the sentence starts
    section       TEXT NOT NULL,
    original_text TEXT NOT NULL,             -- locked
    text          TEXT NOT NULL,             -- editable working copy
    match_text    TEXT NOT NULL DEFAULT '',  -- letters/digits only, for hyphen-proof search
    uncertain_words TEXT NOT NULL DEFAULT '[]' -- words whose line-end hyphen the PDF cannot settle
);

-- Every line-end hyphen the reader repaired, and whether the PDF settles it.
CREATE TABLE IF NOT EXISTS hyphen_repairs (
    doc_id     TEXT NOT NULL REFERENCES documents(doc_id),
    seq        INTEGER NOT NULL,
    page       INTEGER NOT NULL,
    left_part  TEXT NOT NULL,
    right_part TEXT NOT NULL,
    result     TEXT NOT NULL,
    rule       TEXT NOT NULL,
    uncertain  INTEGER NOT NULL,
    PRIMARY KEY (doc_id, seq)
);

CREATE INDEX IF NOT EXISTS idx_sent_doc ON sentences(doc_id, sent_index);
CREATE INDEX IF NOT EXISTS idx_chunk_doc ON chunks(doc_id, chunk_index);

CREATE TRIGGER IF NOT EXISTS lock_original_text
BEFORE UPDATE OF original_text ON sentences
WHEN NEW.original_text IS NOT OLD.original_text
BEGIN
    SELECT RAISE(ABORT, 'original_text is locked and cannot be changed');
END;

CREATE TRIGGER IF NOT EXISTS lock_sentence_id
BEFORE UPDATE OF sentence_id ON sentences
WHEN NEW.sentence_id IS NOT OLD.sentence_id
BEGIN
    SELECT RAISE(ABORT, 'sentence_id is stable and cannot be changed');
END;

CREATE TRIGGER IF NOT EXISTS keep_sentences
BEFORE DELETE ON sentences
BEGIN
    SELECT RAISE(ABORT, 'sentences cannot be deleted');
END;
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, db_path: str | Path):
        self.path = Path(db_path)
        if str(db_path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), timeout=30)   # the app and the auto-save share it
        self.conn.row_factory = sqlite3.Row
        self._add_missing_columns()
        self.conn.executescript(SCHEMA)

    def _add_missing_columns(self) -> None:
        """Bring a database made by an older version up to date (adds columns, deletes nothing)."""
        pages = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pages'").fetchone()
        if pages:
            pcols = {r[1] for r in self.conn.execute("PRAGMA table_info(pages)")}
            if "reading_order" not in pcols:
                self.conn.execute("ALTER TABLE pages ADD COLUMN reading_order TEXT NOT NULL DEFAULT 'native'")
            if "layout_uncertain" not in pcols:
                self.conn.execute("ALTER TABLE pages ADD COLUMN layout_uncertain INTEGER NOT NULL DEFAULT 0")
            if "layout_note" not in pcols:
                self.conn.execute("ALTER TABLE pages ADD COLUMN layout_note TEXT NOT NULL DEFAULT ''")
        dcols = {r[1] for r in self.conn.execute("PRAGMA table_info(documents)")}
        if dcols and "title" not in dcols:
            self.conn.execute("ALTER TABLE documents ADD COLUMN title TEXT NOT NULL DEFAULT ''")
        exists = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sentences'").fetchone()
        if not exists:
            self.conn.commit()
            return
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(sentences)")}
        if "match_text" not in cols:
            self.conn.execute("ALTER TABLE sentences ADD COLUMN match_text TEXT NOT NULL DEFAULT ''")
        if "uncertain_words" not in cols:
            self.conn.execute("ALTER TABLE sentences ADD COLUMN uncertain_words TEXT NOT NULL DEFAULT '[]'")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # --------------------------------------------------------- lookups
    def doc_for_path(self, path: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT d.* FROM files f JOIN documents d ON d.doc_id = f.doc_id WHERE f.path = ?",
            (path,)).fetchone()

    def document(self, doc_id: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()

    def chunks(self, doc_id: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM chunks WHERE doc_id = ? ORDER BY chunk_index", (doc_id,)).fetchall()

    def uncertain_pages(self, doc_id: str) -> list[sqlite3.Row]:
        """Pages whose reading order may be wrong: check them before relying on their text."""
        return self.conn.execute(
            "SELECT page, reading_order, layout_note FROM pages WHERE doc_id = ? AND layout_uncertain = 1 "
            "ORDER BY page", (doc_id,)).fetchall()

    def sentences(self, doc_id: str) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM sentences WHERE doc_id = ? ORDER BY sent_index", (doc_id,)).fetchall()

    # --------------------------------------------------------- writes
    def link_path(self, path: str, doc_id: str) -> None:
        self.conn.execute(
            "INSERT INTO files(path, doc_id, seen_at) VALUES (?, ?, ?) "
            "ON CONFLICT(path) DO UPDATE SET doc_id = excluded.doc_id, seen_at = excluded.seen_at",
            (path, doc_id, _now()))
        self.conn.commit()

    def forget_path(self, path: str) -> None:
        """An added file that could not be read: it is no longer part of the Library."""
        with self.conn:
            self.conn.execute("DELETE FROM files WHERE path = ?", (path,))

    def save_document(self, *, doc_id: str, path: str, size_bytes: int, status: str, message: str,
                      page_count: int, scanned_pages: list[int], pages: Iterable[dict],
                      chunks: Iterable[dict], sentences: Iterable[dict],
                      hyphen_repairs: Iterable[dict] = ()) -> None:
        """Save one read of a file in a single transaction."""
        with self.conn:
            self.conn.execute(
                "INSERT INTO documents(doc_id, path, file_name, size_bytes, status, message, page_count, "
                "scanned_pages, read_at) VALUES (?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(doc_id) DO UPDATE SET status=excluded.status, message=excluded.message, "
                "page_count=excluded.page_count, scanned_pages=excluded.scanned_pages, read_at=excluded.read_at",
                (doc_id, path, Path(path).name, size_bytes, status, message, page_count,
                 json.dumps(scanned_pages), _now()))
            # pages and chunks are derived data and are rebuilt on a forced re-read
            self.conn.execute("DELETE FROM pages WHERE doc_id = ?", (doc_id,))
            self.conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            self.conn.execute("DELETE FROM hyphen_repairs WHERE doc_id = ?", (doc_id,))
            self.conn.executemany(
                "INSERT INTO hyphen_repairs(doc_id, seq, page, left_part, right_part, result, rule, uncertain) "
                "VALUES (:doc_id, :seq, :page, :left_part, :right_part, :result, :rule, :uncertain)",
                [dict(h, doc_id=doc_id) for h in hyphen_repairs])
            self.conn.executemany(
                "INSERT INTO pages(doc_id, page, kind, chars, columns, image_cover, error, reading_order, "
                "layout_uncertain, layout_note) VALUES (:doc_id, :page, :kind, :chars, :columns, "
                ":image_cover, :error, :reading_order, :layout_uncertain, :layout_note)",
                [dict({"reading_order": "native", "layout_uncertain": 0, "layout_note": ""}, **p, doc_id=doc_id)
                 for p in pages])
            self.conn.executemany(
                "INSERT INTO chunks(chunk_id, doc_id, chunk_index, section, section_number, level, "
                "page_start, page_end, text) VALUES (:chunk_id, :doc_id, :chunk_index, :section, "
                ":section_number, :level, :page_start, :page_end, :text)",
                [dict(c, doc_id=doc_id) for c in chunks])
            # sentences: never overwrite the locked original or the working copy
            self.conn.executemany(
                "INSERT INTO sentences(sentence_id, doc_id, chunk_id, sent_index, page, section, "
                "original_text, text, match_text, uncertain_words) VALUES (:sentence_id, :doc_id, :chunk_id, "
                ":sent_index, :page, :section, :original_text, :original_text, :match_text, :uncertain_words) "
                "ON CONFLICT(sentence_id) DO UPDATE SET chunk_id=excluded.chunk_id, "
                "sent_index=excluded.sent_index, page=excluded.page, section=excluded.section, "
                "match_text=excluded.match_text, uncertain_words=excluded.uncertain_words",
                [dict({"match_text": compact(s["original_text"]), "uncertain_words": "[]"}, **s, doc_id=doc_id)
                 for s in sentences])
            self.conn.execute(
                "INSERT INTO files(path, doc_id, seen_at) VALUES (?, ?, ?) "
                "ON CONFLICT(path) DO UPDATE SET doc_id = excluded.doc_id, seen_at = excluded.seen_at",
                (path, doc_id, _now()))

    def search_sentences(self, phrase: str, doc_id: str | None = None) -> list[sqlite3.Row]:
        """Sentences containing `phrase`, ignoring hyphens, spaces and case
        (so 'reasonable', 'reason-able' and 'reason able' all match)."""
        key = compact(phrase)
        if not key:
            return []
        sql = "SELECT * FROM sentences WHERE instr(match_text, ?) > 0"
        args: list = [key]
        if doc_id:
            sql += " AND doc_id = ?"
            args.append(doc_id)
        return self.conn.execute(sql + " ORDER BY doc_id, sent_index", args).fetchall()

    def set_title(self, doc_id: str, title: str) -> None:
        with self.conn:
            self.conn.execute("UPDATE documents SET title = ? WHERE doc_id = ?", (title, doc_id))

    def update_working_text(self, sentence_id: str, new_text: str) -> None:
        with self.conn:
            self.conn.execute("UPDATE sentences SET text = ? WHERE sentence_id = ?", (new_text, sentence_id))
