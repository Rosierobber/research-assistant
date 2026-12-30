"""Read PDFs into the store, skipping files whose content has not changed."""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .hashing import file_sha256
from .pdf_reader import PdfResult, read_pdf
from .sentences import split_sentences, sentence_id
from .quotes import ensure_page_text
from .store import Store
from .textmatch import compact
from .titles import pdf_title


@dataclass
class FileReport:
    path: str
    status: str            # reader status, or "unchanged" / "duplicate" / "skipped"
    message: str = ""
    doc_id: str = ""
    pages: int = 0
    chunks: int = 0
    sentences: int = 0
    scanned_pages: list[int] = field(default_factory=list)
    layout_uncertain_pages: list[int] = field(default_factory=list)   # warned in the message too

    def line(self) -> str:
        extra = f" pages={self.pages} chunks={self.chunks} sentences={self.sentences}" if self.pages else ""
        return f"[{self.status}] {self.path}{extra} - {self.message}"


def sentence_rows(doc_id: str, result: PdfResult) -> tuple[list[dict], list[dict]]:
    """Turn a reader result into chunk and sentence rows with stable IDs."""
    chunk_rows: list[dict] = []
    sent_rows: list[dict] = []
    seen: Counter = Counter()
    order = 0
    uncertain = [d for d in result.hyphen_decisions if d.uncertain]
    for chunk in result.chunks:
        chunk_id = f"{doc_id[:16]}:{chunk.index}"
        chunk_rows.append(dict(chunk_id=chunk_id, chunk_index=chunk.index, section=chunk.section,
                               section_number=chunk.section_number, level=chunk.level,
                               page_start=chunk.page_start, page_end=chunk.page_end, text=chunk.text))
        for para in chunk.paragraphs:
            for offset, sent in split_sentences(para.text):
                key = " ".join(sent.split())
                occurrence = seen[key]
                seen[key] += 1
                page = para.page_at(offset)
                unsure = sorted({d.result for d in uncertain
                                 if abs(d.page - page) <= 1 and re.search(rf"(?<![A-Za-z]){re.escape(d.result)}(?![A-Za-z])", sent)})
                sent_rows.append(dict(sentence_id=sentence_id(doc_id, sent, occurrence), chunk_id=chunk_id,
                                      sent_index=order, page=page, section=chunk.section,
                                      original_text=sent, match_text=compact(sent),
                                      uncertain_words=json.dumps(unsure)))
                order += 1
    return chunk_rows, sent_rows


def ingest_file(store: Store, path: str | Path, settings: dict[str, Any] | None = None,
                force: bool = False) -> FileReport:
    p = Path(path).resolve()
    sp = str(p)
    if not p.exists():
        return FileReport(sp, "not_found", "File not found.")
    if p.suffix.lower() != ".pdf":
        return FileReport(sp, "skipped", "Not a .pdf file.")
    try:
        sha = file_sha256(p)
    except OSError as exc:
        return FileReport(sp, "error", f"Could not read file: {exc}")

    previous = store.doc_for_path(sp)
    if previous is not None and previous["doc_id"] == sha and not force:
        return FileReport(sp, "unchanged", f"Same content as last time (was: {previous['status']}). Skipped.",
                          doc_id=sha, pages=previous["page_count"])
    known = store.document(sha)
    if known is not None and not force:
        store.link_path(sp, sha)
        return FileReport(sp, "duplicate", f"Same content as {known['path']}. Not read again.",
                          doc_id=sha, pages=known["page_count"])

    result = read_pdf(p, settings)
    chunk_rows, sent_rows = sentence_rows(sha, result)
    pages = [dict(page=pg.page, kind=pg.kind, chars=pg.chars, columns=pg.columns,
                  image_cover=pg.image_cover, error=pg.error, reading_order=pg.reading_order,
                  layout_uncertain=int(pg.layout_uncertain), layout_note=pg.layout_note)
             for pg in result.pages]
    store.save_document(doc_id=sha, path=sp, size_bytes=p.stat().st_size, status=result.status,
                        message=result.message, page_count=result.page_count,
                        scanned_pages=result.scanned_pages, pages=pages, chunks=chunk_rows,
                        sentences=sent_rows,
                        hyphen_repairs=[dict(seq=k, page=d.page, left_part=d.left, right_part=d.right,
                                             result=d.result, rule=d.rule, uncertain=int(d.uncertain))
                                        for k, d in enumerate(result.hyphen_decisions)])
    if sent_rows:
        store.set_title(sha, pdf_title(p))
        ensure_page_text(store, sha)
    changed = previous is not None and previous["doc_id"] != sha
    message = result.message + (" File changed since last read; read again." if changed else "")
    return FileReport(sp, result.status, message, doc_id=sha, pages=result.page_count,
                      chunks=len(chunk_rows), sentences=len(sent_rows), scanned_pages=result.scanned_pages,
                      layout_uncertain_pages=result.layout_uncertain_pages)


def iter_pdfs(paths: Iterable[str | Path]) -> list[Path]:
    out: list[Path] = []
    for item in paths:
        p = Path(item)
        if p.is_dir():
            out.extend(sorted(x for x in p.rglob("*") if x.is_file() and x.suffix.lower() == ".pdf"))
        else:
            out.append(p)
    return out


def ingest_paths(store: Store, paths: Iterable[str | Path], settings: dict[str, Any] | None = None,
                 force: bool = False) -> list[FileReport]:
    reports = []
    for p in iter_pdfs(paths):
        try:
            reports.append(ingest_file(store, p, settings, force=force))
        except Exception as exc:  # one bad file never stops the batch
            reports.append(FileReport(str(p), "error", f"{type(exc).__name__}: {exc}"))
    return reports
