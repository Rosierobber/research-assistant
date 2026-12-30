"""Proof that a quote is printed on a page.

The proof does not use the reader's own output. The plain text of each PDF page is kept in the table
`page_text`, and a quote counts as confirmed only when its letters and digits, in order, are on that
page (or run from the end of one page to the start of the next). A quote that is not confirmed is
never shown.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .store import Store
from .textmatch import compact, find_all

SCHEMA = """
CREATE TABLE IF NOT EXISTS page_text (
    doc_id TEXT NOT NULL REFERENCES documents(doc_id),
    page   INTEGER NOT NULL,
    text   TEXT NOT NULL,
    PRIMARY KEY (doc_id, page)
);
"""
MIN_CHARS = 12          # letters and digits; anything shorter could be on any page by chance
SHORT_QUOTE = 25        # a shorter quote is shown as its whole sentence
MAX_SHOWN = 600


@dataclass
class Confirmed:
    quote: str              # the exact text from the Library
    page: int
    last_page: int          # same as page unless the quote runs onto the next page

    @property
    def pages(self) -> str:
        return f"p. {self.page}" if self.page == self.last_page else f"pp. {self.page}-{self.last_page}"


def ensure_page_text(store: Store, doc_id: str, folders: tuple[Path, ...] = ()) -> bool:
    """Keep the plain text of every page of this PDF. True when it is there."""
    store.conn.executescript(SCHEMA)
    if store.conn.execute("SELECT 1 FROM page_text WHERE doc_id = ? LIMIT 1", (doc_id,)).fetchone():
        return True
    path = find_pdf(store, doc_id, folders)
    if path is None:
        return False
    import pymupdf
    rows = []
    try:
        with pymupdf.open(str(path)) as doc:
            for i in range(doc.page_count):
                rows.append((doc_id, i + 1, doc[i].get_text()))
    except Exception:
        return False
    with store.conn:
        store.conn.executemany("INSERT OR IGNORE INTO page_text(doc_id, page, text) VALUES (?,?,?)", rows)
    return bool(rows)


def find_pdf(store: Store, doc_id: str, folders: tuple[Path, ...] = ()) -> Path | None:
    """The PDF this document was read from, checked by its content."""
    from .hashing import file_sha256
    rows = store.conn.execute("SELECT path FROM files WHERE doc_id = ? UNION SELECT path FROM documents "
                              "WHERE doc_id = ?", (doc_id, doc_id)).fetchall()
    for r in rows:
        for p in (Path(r[0]), *(f / Path(r[0]).name for f in folders)):
            if p.exists() and file_sha256(p) == doc_id:
                return p
    for f in folders:                      # renamed on restore
        for p in f.rglob("*.pdf"):
            if file_sha256(p) == doc_id:
                return p
    return None


def _page(store: Store, doc_id: str, page: int) -> str:
    r = store.conn.execute("SELECT text FROM page_text WHERE doc_id = ? AND page = ?", (doc_id, page)).fetchone()
    return compact(r[0]) if r else ""


def pages_of(store: Store, doc_id: str, page: int, quote: str) -> tuple[int, int] | None:
    """(first page, last page) where the quote is printed: `page`, the next page, or across both."""
    n = compact(quote)
    if len(n) < MIN_CHARS:
        return None
    here, after = _page(store, doc_id, page), _page(store, doc_id, page + 1)
    if n in here:
        return page, page
    if n in after:
        return page + 1, page + 1
    lo, hi = 0, len(n)                     # longest start of the quote that is on this page
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if n[:mid] in here else (lo, mid - 1)
    if lo >= 8 and len(n) - lo >= 8 and n[lo:] in after:
        return page, page + 1
    return None


_WORD = re.compile(r"[A-Za-z0-9.%]+")


def _words(text: str) -> set[str]:
    return {w.lower().strip(".") for w in _WORD.findall(text)} - {""}


def exact_text(store: Store, sentence_ids: list[str], wanted: str) -> tuple[str, int] | None:
    """The Library's own text for a quote the model gave: the same words as printed, or, when the
    model changed a few characters, the one sentence it must have copied. Returns (text, page)."""
    marks = ",".join("?" * len(sentence_ids))
    rows = store.conn.execute(f"SELECT original_text, page FROM sentences WHERE sentence_id IN ({marks}) "
                              "ORDER BY sent_index", sentence_ids).fetchall()
    if not rows:
        return None
    wanted = wanted.strip().strip('"\u201c\u201d\u2018\u2019\'').strip()
    pieces = [w for w in re.split(r"\s*(?:\.\.\.|\u2026)\s*", wanted) if len(compact(w)) >= 3]
    wanted = max(pieces, key=len) if pieces else wanted      # "a ... b": the longest piece counts
    full = " ".join(r[0] for r in rows)
    spans = find_all(wanted, full)
    if spans:
        a, b = spans[0]
        while b < len(full) and full[b] in ".)%]\u201d\"":
            b += 1
        start, page = 0, rows[0][1]
        owner = None
        for text, pg in rows:
            end = start + len(text)
            if start <= a < end:
                page, owner = pg, (text, start)
            start = end + 1
        text = full[a:b]
        if len(compact(text)) < SHORT_QUOTE and owner is not None:
            text = _shorten(owner[0], a - owner[1], min(b, owner[1] + len(owner[0])) - owner[1])
        return (_shorten(text, 0, 1) if len(text) > MAX_SHOWN else text), page
    want = _words(wanted)
    if len(want) < 4:
        return None
    best = max(rows, key=lambda r: len(want & _words(r[0])) / len(want))
    if len(want & _words(best[0])) / len(want) < 0.8:
        return None
    return _shorten(best[0], 0, 1), best[1]


def _shorten(text: str, a: int, b: int) -> str:
    """At most MAX_SHOWN characters of `text` around [a, b), cut between words. Always one exact piece."""
    if len(text) <= MAX_SHOWN:
        return text
    start = max(0, min(a - MAX_SHOWN // 3, len(text) - MAX_SHOWN))
    end = min(len(text), start + MAX_SHOWN)
    if start:
        start = text.find(" ", start, a + 1) + 1 or start
    if end < len(text):
        end = max(text.rfind(" ", b, end), b)
    return text[start:end].strip()


def confirm(store: Store, doc_id: str, sentence_ids: list[str], wanted: str) -> Confirmed | None:
    """The exact quote and the page it is printed on, or None when that cannot be proven."""
    got = exact_text(store, sentence_ids, wanted)
    if got is None:
        return None
    text, page = got
    where = pages_of(store, doc_id, page, text)
    return Confirmed(text, *where) if where else None


__all__ = ["Confirmed", "confirm", "ensure_page_text", "exact_text", "find_pdf", "pages_of"]
