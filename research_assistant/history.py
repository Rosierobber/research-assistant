"""Questions and answers, kept so they can be read again. They are saved with the Library."""
from __future__ import annotations

import json
import uuid

from .backup import now
from .store import Store

SCHEMA = """
CREATE TABLE IF NOT EXISTS question_log (
    id TEXT PRIMARY KEY, asked_at TEXT NOT NULL, question TEXT NOT NULL, status TEXT NOT NULL, text TEXT NOT NULL,
    quote TEXT NOT NULL, title TEXT NOT NULL, file_name TEXT NOT NULL, source TEXT NOT NULL, page INTEGER NOT NULL,
    pages TEXT NOT NULL, notes TEXT NOT NULL, looked_at TEXT NOT NULL, trace TEXT NOT NULL, model TEXT NOT NULL,
    seconds REAL NOT NULL);
"""       # `source` is the document's ID; a column named doc_id would split the saved file per paper


def prepare(store: Store) -> None:
    store.conn.executescript(SCHEMA)


def add(store: Store, a) -> None:
    prepare(store)
    with store.conn:
        store.conn.execute("INSERT INTO question_log VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            uuid.uuid4().hex, now(), a.question, a.status, a.text, a.quote, a.title, a.file_name, a.doc_id, a.page,
            a.pages, json.dumps(a.notes), json.dumps(a.looked_at), json.dumps(a.trace), a.model, a.seconds))


def count(store: Store) -> int:
    prepare(store)
    return store.conn.execute("SELECT count(*) FROM question_log WHERE status != 'error'").fetchone()[0]


def latest(store: Store, n: int) -> list[dict]:
    prepare(store)
    rows = store.conn.execute("SELECT * FROM question_log ORDER BY asked_at DESC, rowid DESC LIMIT ?", (n,)).fetchall()
    return [dict(r, doc_id=r["source"], notes=json.loads(r["notes"])) for r in rows]
