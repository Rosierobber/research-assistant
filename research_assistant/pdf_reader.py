"""PDF reader for the Library (SPEC Part 1, "PDF READER").

What it does:
- Reads one-column and two-column pages in reading order.
- Page numbers are the PDF page index, counted from 1 (the first page of the
  file is p. 1, whatever number is printed on it).
- Removes repeated headers and footers, page numbers and rotated margin stamps
  (such as the arXiv side stamp).
- Repairs words split by a hyphen at a line end.
- Starts a new chunk at every section heading and stores the section.
- Reports scanned, encrypted, empty and corrupt files instead of crashing.

The file is opened read-only and is never changed. Text found inside a PDF is
treated as data only.
"""
from __future__ import annotations

import bisect
from functools import lru_cache
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

# ----------------------------------------------------------------- results

STATUS_OK = "ok"
STATUS_PARTLY_SCANNED = "partly_scanned"
STATUS_SCANNED = "scanned"
STATUS_ENCRYPTED = "encrypted"
STATUS_EMPTY = "empty"
STATUS_CORRUPT = "corrupt"
STATUS_NOT_FOUND = "not_found"
STATUS_ERROR = "error"

READABLE = {STATUS_OK, STATUS_PARTLY_SCANNED}

DEFAULT_SETTINGS: dict[str, Any] = {
    "header_footer_margin": 0.09,
    "header_footer_min_repeat": 0.3,
    "scanned_min_chars": 25,
    "scanned_min_image_cover": 0.4,
    "two_column_min_share": 0.5,
    "max_chunk_chars": 3000,
}

UNNUMBERED_HEADINGS = {
    "abstract", "introduction", "references", "bibliography",
    "acknowledgments", "acknowledgements", "acknowledgment", "acknowledgement",
    "appendix", "appendices", "conclusion", "conclusions", "related work",
    "supplementary material", "contents",
}

_NUMBERED = re.compile(
    r"^(?P<num>(?:\d{1,2}(?:\.\d{1,2}){0,3}|[A-H](?:\.\d{1,2}){0,3}|[IVX]{1,4}))\.?\s+(?P<title>\S.*)$"
)
_CAPTION = re.compile(r"^(?:Figure|Fig\.|Table|Algorithm)\s+[A-Z]?\d+[:.]")
_PAGE_NUMBER = re.compile(r"^(?:page\s+)?\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?$|^[ivxlc]{1,6}$", re.I)


@dataclass
class Line:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    bold: bool
    page: int  # 1-based PDF page index
    block: int
    col: str = "full"  # "left", "right" or "full"
    max_size: float = 0.0     # largest span size on the line (small caps: the big letters)
    italic: bool = False
    bold_prefix: str = ""     # leading bold text, for run-in headings such as "Abstract."


@dataclass
class Heading:
    text: str
    number: str
    title: str
    level: int
    page: int


@dataclass
class Paragraph:
    text: str
    page: int  # page where the paragraph starts
    page_end: int
    line_starts: list[tuple[int, int]] = field(default_factory=list)  # (char offset, page)

    def page_at(self, offset: int) -> int:
        offsets = [o for o, _ in self.line_starts]
        i = bisect.bisect_right(offsets, offset) - 1
        return self.line_starts[max(i, 0)][1] if self.line_starts else self.page


@dataclass
class Chunk:
    index: int
    section: str
    section_number: str
    level: int
    page_start: int
    page_end: int
    paragraphs: list[Paragraph]

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.paragraphs)


@dataclass
class PageInfo:
    page: int
    kind: str  # "text", "scanned", "blank", "error"
    chars: int
    columns: int = 1
    image_cover: float = 0.0
    error: str = ""


@dataclass
class HyphenDecision:
    page: int
    left: str
    right: str
    result: str
    rule: str
    uncertain: bool = False  # the PDF alone cannot settle it (e.g. BerkeleyParser, re-learn)


@dataclass
class PdfResult:
    path: str
    status: str
    message: str = ""
    page_count: int = 0
    pages: list[PageInfo] = field(default_factory=list)
    headings: list[Heading] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    removed_margin_lines: list[tuple[int, str]] = field(default_factory=list)
    hyphen_decisions: list[HyphenDecision] = field(default_factory=list)

    @property
    def readable(self) -> bool:
        return self.status in READABLE

    @property
    def scanned_pages(self) -> list[int]:
        return [p.page for p in self.pages if p.kind == "scanned"]

    @property
    def text(self) -> str:
        return "\n\n".join(c.text for c in self.chunks)


# ----------------------------------------------------------------- helpers

def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "-")  # soft hyphen
    text = text.replace("\u2010", "-").replace("\u2011", "-")
    return re.sub(r"[ \t\u00a0]+", " ", text)


def _is_bold(span: dict) -> bool:
    if span.get("flags", 0) & 16:
        return True
    font = span.get("font", "").lower()
    return any(k in font for k in ("bold", "cmbx", "black", "heavy", "semibold", "-medi", "demi"))


def _is_italic(span: dict) -> bool:
    if span.get("flags", 0) & 2:
        return True
    font = span.get("font", "").lower()
    return any(k in font for k in ("italic", "oblique", "-ital", "cmti", "-it"))


def _margin_key(text: str) -> str:
    t = text.lower().strip()
    t = re.sub(r"\d+", "#", t)
    return re.sub(r"\s+", " ", t)


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z'-]*[A-Za-z]|[A-Za-z]", text)


# ----------------------------------------------------------------- reader

def read_pdf(path: str | Path, settings: dict[str, Any] | None = None) -> PdfResult:
    """Read a PDF and never raise: problems come back as a status."""
    cfg = dict(DEFAULT_SETTINGS)
    cfg.update(settings or {})
    p = Path(path)
    result = PdfResult(path=str(p), status=STATUS_ERROR)
    try:
        return _read(p, cfg, result)
    except Exception as exc:  # last safety net: report, don't crash
        result.status = STATUS_ERROR
        result.message = f"Unexpected error while reading: {type(exc).__name__}: {exc}"
        return result


def _read(p: Path, cfg: dict[str, Any], result: PdfResult) -> PdfResult:
    if not p.is_file():
        result.status, result.message = STATUS_NOT_FOUND, "File not found (or not a file)."
        return result
    if p.stat().st_size == 0:
        result.status, result.message = STATUS_EMPTY, "File is 0 bytes."
        return result
    try:
        doc = pymupdf.open(str(p), filetype="pdf")
    except Exception as exc:
        result.status = STATUS_CORRUPT
        result.message = f"Not a readable PDF ({type(exc).__name__}: {exc})"
        return result

    try:
        if doc.needs_pass and not doc.authenticate(""):
            result.status = STATUS_ENCRYPTED
            result.message = "Encrypted: needs a password to open. Not read."
            return result
        result.page_count = doc.page_count
        if doc.page_count == 0:
            result.status, result.message = STATUS_EMPTY, "PDF has no pages."
            return result

        all_lines: list[Line] = []
        page_dims: dict[int, tuple[float, float]] = {}
        for index in range(doc.page_count):
            pno = index + 1
            try:
                page = doc.load_page(index)
                lines, info = _extract_page(page, pno, cfg)
                page_dims[pno] = (page.rect.width, page.rect.height)
            except Exception as exc:
                info = PageInfo(page=pno, kind="error", chars=0, error=f"{type(exc).__name__}: {exc}")
                lines = []
            result.pages.append(info)
            all_lines.extend(lines)
    finally:
        doc.close()

    kinds = Counter(pg.kind for pg in result.pages)
    if kinds["text"] == 0:
        if kinds["scanned"]:
            result.status = STATUS_SCANNED
            result.message = (f"Scanned: {kinds['scanned']} page(s) are images with no text layer. "
                              "Needs OCR (image reader, build step 3).")
        elif kinds["error"]:
            result.status = STATUS_CORRUPT
            result.message = f"No page could be read ({kinds['error']} page error(s))."
        else:
            result.status = STATUS_EMPTY
            result.message = "No text and no images on any page."
        return result

    body_lines = _remove_margins(all_lines, page_dims, result, cfg)
    body_size = _body_size(body_lines)
    ordered: list[Line] = []
    by_page: dict[int, list[Line]] = defaultdict(list)
    for ln in body_lines:
        by_page[ln.page].append(ln)
    text_pages = [pg for pg in result.pages if pg.kind == "text"]
    # The paper's other pages are evidence too: a page whose own body text is thin follows
    # the layout of the paper's clear pages.
    layout = document_layout([page_column_evidence(by_page.get(pg.page, []), page_dims[pg.page][0],
                                                   body_size) for pg in text_pages])
    for pg in text_pages:
        page_lines = by_page.get(pg.page, [])
        width = page_dims[pg.page][0]
        cols, page_ordered = _order_page(page_lines, width, cfg, body_size, layout)
        pg.columns = cols
        ordered.extend(page_ordered)

    vocab = _vocabulary(ordered)
    _build_chunks(ordered, body_size, vocab, result, cfg)

    if kinds["scanned"]:
        result.status = STATUS_PARTLY_SCANNED
        result.message = (f"Read text pages; scanned page(s) {result.scanned_pages} have no text layer "
                          "and need OCR (build step 3).")
    else:
        result.status = STATUS_OK
        result.message = f"Read {kinds['text']} page(s)."
    if kinds["error"]:
        bad = [pg.page for pg in result.pages if pg.kind == "error"]
        result.message += f" Page(s) {bad} could not be read."
    return result


# ----------------------------------------------------------------- page extraction

def _extract_page(page: "pymupdf.Page", pno: int, cfg: dict[str, Any]) -> tuple[list[Line], PageInfo]:
    flags = pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_MEDIABOX_CLIP  # ligatures expanded
    data = page.get_text("dict", flags=flags)
    lines: list[Line] = []
    rotated = 0
    chars = 0
    for bno, block in enumerate(data.get("blocks", [])):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            dx, dy = line.get("dir", (1, 0))
            spans = [s for s in line.get("spans", []) if s.get("text")]
            if not spans:
                continue
            text = _clean("".join(s["text"] for s in spans)).strip()
            if not text:
                continue
            if abs(dy) > 0.1 or dx < 0:  # rotated or upside-down text: margin stamps
                rotated += 1
                lines.append(Line(text, *line["bbox"], size=0, bold=False, page=pno, block=bno, col="rotated"))
                continue
            weights: Counter = Counter()
            bold_chars = italic_chars = 0
            total = 0
            for s in spans:
                n = len(s["text"].strip())
                weights[round(s.get("size", 0) * 2) / 2] += n
                total += n
                if _is_bold(s):
                    bold_chars += n
                if _is_italic(s):
                    italic_chars += n
            size = weights.most_common(1)[0][0] if weights else 0
            max_size = max((round(s.get("size", 0), 1) for s in spans if s["text"].strip()), default=0)
            prefix = ""
            for s in spans:
                if not s["text"].strip():
                    prefix += s["text"]
                    continue
                if not _is_bold(s):
                    break
                prefix += s["text"]
            chars += len(text.replace(" ", ""))
            x0, y0, x1, y1 = line["bbox"]
            lines.append(Line(text, x0, y0, x1, y1, size=size, bold=total > 0 and bold_chars >= 0.8 * total,
                              page=pno, block=bno, max_size=max_size,
                              italic=total > 0 and italic_chars >= 0.8 * total,
                              bold_prefix=_clean(prefix).strip()))

    area = max(page.rect.width * page.rect.height, 1)
    cover = 0.0
    try:
        for img in page.get_image_info():
            r = pymupdf.Rect(img["bbox"]) & page.rect
            if not r.is_empty:
                cover += r.width * r.height
    except Exception:
        pass
    cover = min(cover / area, 1.0)

    if chars >= cfg["scanned_min_chars"]:
        kind = "text"
    elif cover >= cfg["scanned_min_image_cover"]:
        kind = "scanned"
    elif chars > 0:
        kind = "text"
    else:
        kind = "blank"
    return lines, PageInfo(page=pno, kind=kind, chars=chars, image_cover=round(cover, 3))


# ----------------------------------------------------------------- headers / footers

def _remove_margins(lines: list[Line], dims: dict[int, tuple[float, float]],
                    result: PdfResult, cfg: dict[str, Any]) -> list[Line]:
    margin = cfg["header_footer_margin"]
    text_pages = {pg.page for pg in result.pages if pg.kind == "text"}
    n_pages = len(text_pages)

    def in_margin(ln: Line) -> bool:
        h = dims.get(ln.page, (0, 1))[1]
        return ln.y1 <= h * margin or ln.y0 >= h * (1 - margin)

    def in_number_zone(ln: Line) -> bool:
        # a bare page number may sit a little further in (A4 pages put it near 91% of the height)
        h = dims.get(ln.page, (0, 1))[1]
        zone = margin + 0.04
        return ln.y1 <= h * zone or ln.y0 >= h * (1 - zone)

    pages_with_key: dict[str, set[int]] = defaultdict(set)
    for ln in lines:
        if ln.col != "rotated" and in_margin(ln):
            pages_with_key[_margin_key(ln.text)].add(ln.page)

    need = max(2, math.ceil(cfg["header_footer_min_repeat"] * n_pages))
    repeated = {k for k, pages in pages_with_key.items() if len(pages) >= need}

    by_page: dict[int, list[Line]] = defaultdict(list)
    for ln in lines:
        by_page[ln.page].append(ln)

    def alone_on_row(ln: Line) -> bool:
        # a page number stands alone; a section number has its title beside it
        return not any(o is not ln and o.col != "rotated" and _same_row(o, ln) for o in by_page[ln.page])

    # Printed page numbers a little further in (A4 puts them near 91% of the height) are
    # removed only when they follow the pages: printed number minus PDF page index is the same
    # on many pages. A section number alone on its line near the top does not follow that rule.
    def number_key(ln: Line) -> tuple[int, int]:
        # printed number minus page index, and where on the page it sits (page numbers keep their place)
        return int(ln.text.strip()) - ln.page, round(ln.y0 / 12)

    offsets: Counter = Counter()
    for pno in text_pages:
        seen = {number_key(ln) for ln in by_page[pno]
                if ln.col != "rotated" and ln.text.strip().isdigit() and in_number_zone(ln) and alone_on_row(ln)}
        offsets.update(seen)
    good_offsets = {o for o, n in offsets.items() if n >= need}

    def page_number(ln: Line) -> bool:
        t = ln.text.strip()
        if not _PAGE_NUMBER.match(t) or not alone_on_row(ln):
            return False
        if t.isdigit() and in_number_zone(ln) and number_key(ln) in good_offsets:
            return True
        return in_margin(ln)  # inside the normal header/footer band: "3", "Page 3 of 9", "iv"

    kept: list[Line] = []
    for ln in lines:
        if ln.col == "rotated":
            result.removed_margin_lines.append((ln.page, ln.text))
            continue
        if (in_margin(ln) and _margin_key(ln.text) in repeated) or page_number(ln):
            result.removed_margin_lines.append((ln.page, ln.text))
            continue
        kept.append(ln)
    return kept


def _body_size(lines: list[Line]) -> float:
    weights: Counter = Counter()
    for ln in lines:
        weights[ln.size] += len(ln.text)
    return weights.most_common(1)[0][0] if weights else 10.0


# ----------------------------------------------------------------- reading order

def _merge_row(row: list[Line]) -> Line:
    """Pieces of one visual line (justified text can come out word by word)."""
    row = sorted(row, key=lambda l: l.x0)
    if len(row) == 1:
        return row[0]
    weights: Counter = Counter()
    for piece in row:
        weights[piece.size] += len(piece.text)
    first = row[0]
    return Line(" ".join(piece.text for piece in row), min(l.x0 for l in row), min(l.y0 for l in row),
                max(l.x1 for l in row), max(l.y1 for l in row), size=weights.most_common(1)[0][0],
                bold=all(l.bold for l in row), page=first.page, block=first.block, col=first.col,
                max_size=max(l.max_size for l in row), italic=all(l.italic for l in row),
                bold_prefix=first.bold_prefix if not first.bold else " ".join(
                    l.text for l in row if l.bold))


def _same_row(a: Line, b: Line) -> bool:
    overlap = min(a.y1, b.y1) - max(a.y0, b.y0)
    height = min(a.y1 - a.y0, b.y1 - b.y0) or 1
    return overlap / height > 0.5


def _row_groups(lines: list[Line]) -> list[list[Line]]:
    lines = sorted(lines, key=lambda l: (l.y0, l.x0))
    groups: list[list[Line]] = []
    for ln in lines:
        if groups and _same_row(groups[-1][0], ln):
            groups[-1].append(ln)
        else:
            groups.append([ln])
    return groups


def _join_pieces(row: list[Line], mid: float | None) -> list[Line]:
    """Join side-by-side pieces of one visual line. Pieces that only touch a tall
    neighbour (such as a big title) are kept apart. With `mid`, never join
    across the page middle, which may be a column gutter."""
    pieces = sorted(row, key=lambda l: l.x0)
    out: list[list[Line]] = []
    for piece in pieces:
        for line_group in out:
            last = line_group[-1]
            if (_same_row(last, piece) and piece.x0 >= last.x1 - 1
                    and not (mid is not None and last.x1 < mid < piece.x0)):
                line_group.append(piece)
                break
        else:
            out.append([piece])
    return sorted((_merge_row(g) for g in out), key=lambda l: (l.y0, l.x0))


def _premerge(lines: list[Line], mid: float) -> list[Line]:
    out: list[Line] = []
    for row in _row_groups(lines):
        out.extend(_join_pieces(row, mid))
    return out


def _rows(lines: list[Line]) -> list[Line]:
    """Sort top to bottom and join pieces that sit on the same row (left to right)."""
    out: list[Line] = []
    for row in _row_groups(lines):
        out.extend(_join_pieces(row, None))
    return out


@dataclass
class ColumnEvidence:
    """What a page's body text says about its columns. Only "column-like" lines count: lines
    in the page's body text size that are at least a fifth of the page wide. Figure labels
    (tiny print) and table cells (short pieces) are left out, so they cannot hide columns."""
    n_left: int
    n_right: int
    n_full: int
    half_share: float    # share of evidence characters in half-width lines
    edges_ok: bool       # half-width lines share a common edge, as real columns do

    @property
    def strong_two(self) -> bool:
        return (self.n_left >= 5 and self.n_right >= 5 and self.half_share >= 0.5
                and self.edges_ok)

    @property
    def strong_one(self) -> bool:
        return self.n_full >= 5 and self.half_share < 0.2


def _classify_cols(lines: list[Line], width: float) -> None:
    mid, tol = width / 2, 0.02 * width
    for ln in lines:
        if ln.x1 <= mid + tol and ln.x0 < mid - tol:
            ln.col = "left"
        elif ln.x0 >= mid - tol and ln.x1 > mid + tol:
            ln.col = "right"
        else:
            ln.col = "full"


def _edge_share(values: list[float]) -> float:
    if not values:
        return 0.0
    bins = Counter(round(v / 3) for v in values)
    best = max(bins, key=lambda b: bins[b] + bins.get(b - 1, 0) + bins.get(b + 1, 0))
    return (bins[best] + bins.get(best - 1, 0) + bins.get(best + 1, 0)) / len(values)


def _evidence_lines(lines: list[Line], width: float, body_size: float) -> list[Line]:
    """Body-size lines at least a fifth of the page wide. If a page has no body-size text at
    all (a reference list in small print), the most common size of its wide lines stands in."""
    wide = [l for l in lines if l.x1 - l.x0 >= 0.2 * width and l.size >= 5]
    ev = [l for l in wide if abs(l.size - body_size) <= 1.0]
    if not ev and wide:
        sizes = Counter()
        for l in wide:
            sizes[l.size] += len(l.text)
        own = sizes.most_common(1)[0][0]
        ev = [l for l in wide if abs(l.size - own) <= 1.0]
    return ev


def _column_evidence(ev: list[Line]) -> ColumnEvidence:
    total = sum(len(l.text) for l in ev) or 1
    left = [l for l in ev if l.col == "left"]
    right = [l for l in ev if l.col == "right"]
    half = sum(len(l.text) for l in left + right) / total
    # Real columns have common edges (the right column's left edge, the left column's right
    # edge when justified). A one-column line split in the middle has neither.
    edges_ok = not (len(right) >= 4 and _edge_share([l.x0 for l in right]) < 0.4
                    and _edge_share([l.x1 for l in left]) < 0.4)
    return ColumnEvidence(len(left), len(right), len(ev) - len(left) - len(right), half, edges_ok)


def page_column_evidence(lines: list[Line], width: float, body_size: float) -> ColumnEvidence:
    lines = _premerge(lines, width / 2)
    _classify_cols(lines, width)
    return _column_evidence(_evidence_lines(lines, width, body_size))


def document_layout(evidence: list[ColumnEvidence]) -> str | None:
    """The paper's usual layout from its clear pages: "two", "one" or None (no clear pages,
    or as many of each)."""
    two = sum(1 for e in evidence if e.strong_two)
    one = sum(1 for e in evidence if e.strong_one)
    return "two" if two > one else "one" if one > two else None


def _page_two_columns(e: ColumnEvidence, layout: str | None, min_share: float) -> bool:
    if e.strong_two:
        return True
    if e.n_left == 0 or e.n_right == 0 or e.half_share < min_share or not e.edges_ok:
        return False
    if layout == "one":            # the rest of the paper is one column: ask for more
        return e.n_left >= 3 and e.n_right >= 3
    return True


def _order_page(lines: list[Line], width: float, cfg: dict[str, Any],
                body_size: float | None = None, layout: str | None = None) -> tuple[int, list[Line]]:
    """Reading order of one page. Columns are decided from body text only (see
    ColumnEvidence), and then band by band down the page: a band with column text on both
    sides is read left column then right column; a band with no body text (a figure, a table
    of tiny print) is read row by row."""
    if not lines:
        return 1, []
    mid = width / 2
    lines = _premerge(lines, mid)
    _classify_cols(lines, width)
    if body_size is None:
        body_size = _body_size(lines)
    ev = _evidence_lines(lines, width, body_size)
    if not _page_two_columns(_column_evidence(ev), layout, cfg["two_column_min_share"]):
        for ln in lines:
            ln.col = "full"
        return 1, _rows(lines)

    ev_ids = {id(l) for l in ev}
    col_ev = [l for l in ev if l.col != "full"]

    def beside_column_text(f: Line) -> bool:
        for c in col_ev:
            overlap = min(f.y1, c.y1) - max(f.y0, c.y0)
            if overlap > 0.3 * min(f.y1 - f.y0, c.y1 - c.y0):
                return True
        return False

    # Cuts: body-text lines across the middle, and other lines across the middle that have
    # no column text beside them (a full-width figure's labels, a centred title).
    cuts_lines = sorted([l for l in lines if l.col == "full"
                         and (id(l) in ev_ids or not beside_column_text(l))], key=lambda l: l.y0)
    cut_ids = {id(l) for l in cuts_lines}
    rest = [l for l in lines if id(l) not in cut_ids]
    for ln in rest:                    # a stray piece across the middle beside column text
        if ln.col == "full":
            ln.col = "left" if (ln.x0 + ln.x1) / 2 < mid else "right"
    cuts = [(f.y0 + f.y1) / 2 for f in cuts_lines]
    bands: list[list[Line]] = [[] for _ in range(len(cuts_lines) + 1)]
    for ln in rest:
        bands[bisect.bisect_right(cuts, (ln.y0 + ln.y1) / 2)].append(ln)
    ordered: list[Line] = []
    for i, band in enumerate(bands):
        if any(id(l) in ev_ids for l in band):
            ordered.extend(_rows([l for l in band if l.col == "left"]))
            ordered.extend(_rows([l for l in band if l.col == "right"]))
        else:
            for ln in band:
                ln.col = "full"
            ordered.extend(_rows(band))
        if i < len(cuts_lines):
            ordered.append(cuts_lines[i])
    return 2, ordered


# ----------------------------------------------------------------- hyphen repair

_SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "edly", "ers", "est", "ies", "ied",
             "ed", "es", "er", "ly", "s")


def _stem(word: str) -> str:
    """Very small suffix stripper, so 'aligned' and 'aligning' both give 'align'."""
    w = word.lower()
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


@dataclass
class Vocabulary:
    """Words seen in this document (never fragments next to a line-end hyphen)."""
    words: Counter
    hyphenated: Counter
    stems: set[str]
    standalone: Counter = field(default_factory=Counter)  # words seen on their own, not inside a compound

    def count(self, word: str) -> int:
        return self.words.get(word.lower(), 0)

    def knows(self, word: str) -> bool:
        w = word.lower()
        return self.words.get(w, 0) > 0 or _stem(w) in self.stems


def _vocabulary(lines: list[Line]) -> Vocabulary:
    words: Counter = Counter()
    hyph: Counter = Counter()
    standalone: Counter = Counter()
    prev_hyphen = False
    for ln in lines:
        tokens = ln.text.split()
        ends_hyphen = bool(tokens) and tokens[-1].endswith("-")
        if ends_hyphen:
            tokens = tokens[:-1]          # left fragment of a broken word
        if prev_hyphen and tokens:
            tokens = tokens[1:]           # right fragment of a broken word
        for w in tokens:
            for token in re.findall(r"[A-Za-z][A-Za-z-]*[A-Za-z]", w):
                if "-" in token:
                    hyph[token.lower()] += 1
                    for part in token.split("-"):
                        words[part.lower()] += 1
                else:
                    words[token.lower()] += 1
                    standalone[token.lower()] += 1
        prev_hyphen = ends_hyphen
    return Vocabulary(words, hyph, {_stem(w) for w in words}, standalone)


COMMON_ZIPF = 3.0   # wordfreq Zipf value of an everyday word (3 = once per million words)
REAL_ZIPF = 1.5     # still a real, if rare, English word


@lru_cache(maxsize=50000)
def zipf(word: str) -> float:
    """How common an English word is, from the free offline wordfreq list (0 if unknown).

    Returns 0 for every word if wordfreq is not installed; the document's own
    words are always checked first.
    """
    try:
        from wordfreq import zipf_frequency
    except ImportError:
        return 0.0
    return zipf_frequency(word.lower(), "en")


def word_list_available() -> bool:
    try:
        import wordfreq  # noqa: F401
        return True
    except ImportError:
        return False


def _join_hyphen(left_line: str, right_line: str, vocab: Vocabulary,
                 page: int, decisions: list[HyphenDecision]) -> tuple[str, bool]:
    """Join two lines when the first ends in a hyphen.

    Order of evidence: (1) how this document writes the word elsewhere,
    (2) the offline English word list, (3) a default. No word is hard-coded.
    Cases the PDF cannot settle are marked uncertain.
    Returns (joined text, handled); handled is False when the lines should be
    joined with a normal space instead.
    """
    m_left = re.search(r"([A-Za-z]+)-$", left_line)
    if not m_left:
        return left_line + " " + right_line, False
    m_right = re.match(r"([A-Za-z0-9]+)", right_line)
    if not m_right:
        return left_line + right_line, True
    a, b = m_left.group(1), m_right.group(1)
    left_tok = left_line.split()[-1][:-1]          # e.g. "state-of" from "state-of-"
    right_tok = right_line.split()[0] if right_line.split() else b
    right_tok = re.sub(r"[^A-Za-z0-9-]+$", "", right_tok)  # drop trailing punctuation
    joined = (a + b).lower()
    hyphenated = f"{a}-{b}".lower()
    full_hyph = f"{left_tok}-{right_tok}".lower()
    hyph_count = vocab.hyphenated.get(hyphenated, 0)
    if full_hyph != hyphenated:
        hyph_count += vocab.hyphenated.get(full_hyph, 0)
    joined_count = vocab.count(joined)

    def done(keep: bool, rule: str, uncertain: bool = False) -> tuple[str, bool]:
        if keep:
            decisions.append(HyphenDecision(page, a, b, f"{a}-{b}", rule, uncertain))
            return left_line + right_line, True
        decisions.append(HyphenDecision(page, a, b, a + b, rule, uncertain))
        return left_line[:-1] + right_line, True

    # 1. the document itself
    if b[0].isdigit():
        return done(True, "keep: next starts with a digit")          # ResNet-50
    if "-" in left_tok or "-" in right_tok:
        return done(True, "keep: part of a longer hyphenated compound")  # state-of-|the-art
    if joined_count > hyph_count:
        return done(False, "join: written as one word more often in this document")
    if hyph_count > joined_count:
        return done(True, "keep: written with a hyphen more often in this document")
    tie = joined_count > 0  # both forms used equally often
    if not tie and vocab.knows(joined):
        return done(False, "join: another form of the word is used in this document")

    # 2. the offline English word list
    zj = zipf(joined)
    capital = not b[0].islower()
    halves_common = (len(a) >= 2 and len(b) >= 2 and zipf(a) >= COMMON_ZIPF and zipf(b) >= COMMON_ZIPF)
    if zj >= COMMON_ZIPF:
        return done(False, "join: common English word", uncertain=tie)
    if zj >= REAL_ZIPF and a[-1].lower() == b[0].lower() and a[-1].lower() not in "aeiou":
        # sum-ming, run-ning: a doubled consonant split by the typesetter
        return done(False, "join: doubled consonant split at the line end", uncertain=tie)
    if zj >= REAL_ZIPF:
        # A real, if not common, English word (decompressed, nontrivial). Its joined and hyphenated
        # spellings are both in use (pre-processing / preprocessing), and the word list cannot tell
        # which this author chose, so the joined word is used and marked uncertain when both
        # halves are common words.
        own_halves = (len(a) >= 3 and len(b) >= 3 and vocab.standalone.get(a.lower(), 0) > 0
                      and vocab.standalone.get(b.lower(), 0) > 0)
        if halves_common and own_halves:
            return done(True, "keep: both halves are common words used on their own in this document",
                        uncertain=True)
        return done(False, "join: English word", uncertain=tie or halves_common)
    if capital:
        if zipf(b) < REAL_ZIPF and not vocab.standalone.get(b.lower(), 0):
            # the part after the break is no word (RE-ALNEWS): a capitalised word split by the typesetter
            return done(False, "join: part after the break is not a word")
        # Multi-Head, Berkeley-Parser: a capital word after the break; cannot be settled from the PDF
        return done(True, "keep: capital word after the break, not settled", uncertain=True)
    if halves_common:
        return done(True, "keep: joined word not an English word, both halves are common words",
                    uncertain=tie)
    if len(a) >= 3 and len(b) >= 3 and vocab.knows(a) and vocab.knows(b):
        return done(True, "keep: joined word unknown, both halves are words in this document",
                    uncertain=tie)
    return done(False, "join: default for line-end hyphen", uncertain=True)


# ----------------------------------------------------------------- headings

def _heading_info(text: str) -> tuple[str, str, int] | None:
    t = text.strip()
    if not t or len(t) > 120 or len(t.split()) > 14:
        return None
    if t.endswith((".", ",", ";", ":")) and not re.match(r"^\d+\.$", t):
        if not re.match(r"^\d+(\.\d+)*\.\s", t):
            return None
    m = _NUMBERED.match(t)
    if m:
        num, title = m.group("num"), m.group("title").strip()
        if not re.match(r"[A-Z]", title):
            return None
        if re.match(r"^\d", num) and len(re.sub(r"\D", "", num)) > 0 and not re.search(r"[A-Za-z]{2}", title):
            return None
        level = num.count(".") + 1
        return num, title, level
    low = re.sub(r"[^a-z ]", "", t.lower()).strip()
    if low in UNNUMBERED_HEADINGS:
        return "", t, 1
    return None


def _heading_info_relaxed(text: str) -> tuple[str, str, int] | None:
    """Numbered heading forms that are only accepted when they look like other headings:
    a title that starts with a number ("3.1 73 Reference Datasets") or ends with a full stop."""
    t = text.strip().rstrip(".").strip()
    if not t or len(t) > 140 or len(t.split()) > 16:
        return None
    m = _NUMBERED.match(t)
    if not m:
        return None
    num, title = m.group("num"), m.group("title").strip()
    if not re.match(r"(?:\d[\d,.]*\s+)?[A-Z]", title) or not re.search(r"[A-Za-z]{3}", title):
        return None
    return num, title, num.count(".") + 1


def _number_key(num: str) -> tuple | None:
    parts = num.rstrip(".").split(".")
    out: list = []
    for k, p in enumerate(parts):
        if p.isdigit():
            out.append(int(p))
        elif k == 0 and len(p) == 1 and p.isalpha():
            out.append(p.upper())
        else:
            return None  # roman numerals etc.: not checked
    return tuple(out)


def _next(v):
    return chr(ord(v) + 1) if isinstance(v, str) else v + 1


def number_fits(num: str, last: tuple | None) -> bool:
    """Does a section number follow the previous one? 3.2 may follow 3.1 (next), 3 (first child),
    or 2.4 (next section); "A" may start the appendix after numbered sections. One skipped
    number is tolerated, in case a heading was missed."""
    key = _number_key(num)
    if key is None:
        return True
    if last is None:
        return True  # nothing to compare with yet
    if (key[:len(last)] == last and len(key) > len(last) and all(v == 1 for v in key[len(last) + 1:])
            and isinstance(key[len(last)], int) and 1 <= key[len(last)] <= 3):
        return True  # first child (3 -> 3.1); 3.2 or 3.3 if earlier children were missed
    if isinstance(key[0], str) and not isinstance(last[0], str):
        return key[0] == "A" and all(v == 1 for v in key[1:])  # appendix starts
    for k in range(min(len(last), len(key))):
        if type(key[k]) is type(last[k]) and key[k] in (_next(last[k]), _next(_next(last[k]))):
            return all(v == 1 for v in key[k + 1:])
        if key[k] != last[k]:
            break
    return False


def _looks_like_title(text: str, max_words: int = 8) -> bool:
    t = text.strip()
    words = t.split()
    if not 1 <= len(words) <= max_words or t.endswith((".", ",", ";", ":")):
        return False
    if not re.match(r"[A-Z\u201c\"]", t) or re.match(r"^(?:Figure|Fig\.|Table|Algorithm)\b", t):
        return False
    letters = sum(c.isalpha() for c in t)
    return letters >= 0.75 * len(t.replace(" ", ""))


def _caps(text: str) -> bool:
    """ALL CAPS or small caps (small caps come out of the PDF as capitals)."""
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 3 and sum(c.isupper() for c in letters) >= 0.85 * len(letters)


def _style(ln: Line) -> tuple[bool, bool, float]:
    """What a heading looks like: bold, caps, size of its biggest letters."""
    m = _NUMBERED.match(ln.text.strip())
    title = m.group("title") if m else ln.text
    return ln.bold, _caps(title), round(ln.max_size or ln.size, 1)


def _is_heading_line(ln: Line, body_size: float, seen_numeric: bool = True,
                     section_styles: set[tuple[bool, bool, float]] | None = None,
                     spaced: bool = False, last_number: tuple | None = None,
                     level_styles: dict[int, set] | None = None,
                     centered: bool = False, seen_abstract: bool = False,
                     alone: bool = False) -> tuple[str, str, int] | None:
    """A heading is recognised by its numbering or name, plus how it looks:
    bold, bigger than body text, ALL CAPS / small caps, italic (numbered
    subsections only) or set apart by extra space above it. A number must follow
    the previous section number, so list items ("1. Question: ...") and figure text
    are not headings."""
    top = ln.max_size or ln.size
    if top < body_size - 0.6:
        return None  # smaller than body text: captions, tables, footnotes
    info = _heading_info(ln.text)
    if info and info[0] and not number_fits(info[0], last_number):
        return None
    if info is None and level_styles:
        relaxed = _heading_info_relaxed(ln.text)
        if relaxed and number_fits(relaxed[0], last_number) and \
                _style(ln) in level_styles.get(relaxed[2], set()):
            return relaxed  # same number pattern, font and size as other headings of this level
    if info:
        num, title, level = info
        if re.match(r"^[A-Z]", num) and not seen_numeric:
            return None  # "A ..." before any numbered section is a title or sentence, not appendix A
        if ln.bold or top >= body_size + 1.0:
            return info
        if _caps(title) and sum(c.isalpha() for c in title) >= 4:
            return info  # small caps or ALL CAPS, e.g. "1 INTRODUCTION"
        if num and "." in num and ln.italic:
            return info  # e.g. "3.3.1 Weighted quantile sketch" in italics
        if num and spaced and len(title.split()) <= 10:
            return info  # plain numbered line set apart by space
        return None
    if (not centered and (seen_numeric or seen_abstract)
            and _looks_like_title(ln.text, max_words=16)):
        # unnumbered heading in the same style as the paper's numbered headings of some level
        # (an appendix section written with \section*, a \subsection*, or "Keywords" after
        # the abstract): same bold and size (and caps, when not bold), short, title-like.
        # Before the abstract this would catch author names, so it starts after the abstract
        # or the first numbered section.
        bold, caps, size = _style(ln)
        styles = [(1, st) for st in (section_styles or set())]
        styles += [(lvl, st) for lvl, sts in sorted((level_styles or {}).items()) for st in sts]
        if (bold or caps) and size > body_size + 0.5:
            for lvl, (b, c, sz) in styles:
                if b == bold and abs(sz - size) <= 0.3 and (bold or c == caps):
                    return "", ln.text.strip(), lvl
        if bold and alone and abs(size - body_size) <= 0.5 and _looks_like_title(ln.text, max_words=12):
            # a bold line in body-text size, alone on its line and followed by a paragraph: a
            # \subsubsection* (or \subsection*) heading. It takes the level of numbered headings
            # in the same look, or the level below the deepest numbered heading.
            for lvl, (b, c, sz) in styles:
                if b and abs(sz - size) <= 0.3:
                    return "", ln.text.strip(), lvl
            deepest = max((level_styles or {}).keys(), default=1)
            return "", ln.text.strip(), min(deepest + 1, 3)
    return None


_NUMBER_ONLY = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}|[A-H](?:\.\d{1,2}){0,3})\.?$")
_RUN_IN = {"abstract", "acknowledgments", "acknowledgements", "acknowledgment", "acknowledgement"}


# ----------------------------------------------------------------- assembly

def _build_chunks(lines: list[Line], body_size: float, vocab: Vocabulary,
                  result: PdfResult, cfg: dict[str, Any]) -> None:
    max_chars = int(cfg["max_chunk_chars"])
    chunks: list[Chunk] = []
    section, number, level = "Front matter", "", 0
    paragraphs: list[Paragraph] = []

    para_text = ""
    para_starts: list[tuple[int, int]] = []
    para_page = 0
    para_end = 0
    prev: Line | None = None

    def flush_para() -> None:
        nonlocal para_text, para_starts, para_page, para_end
        text = para_text.rstrip()  # lines are already single-spaced, so offsets stay valid
        if text:
            paragraphs.append(Paragraph(text=text, page=para_page, page_end=para_end,
                                        line_starts=para_starts or [(0, para_page)]))
        para_text, para_starts, para_page, para_end = "", [], 0, 0

    def flush_chunk() -> None:
        nonlocal paragraphs
        flush_para()
        if paragraphs:
            for part in _split_long(paragraphs, max_chars):
                chunks.append(Chunk(index=len(chunks), section=section, section_number=number, level=level,
                                    page_start=part[0].page, page_end=max(p.page_end for p in part),
                                    paragraphs=part))
        paragraphs = []

    # left edge of each column on each page, to spot first-line indents
    edges: dict[tuple[int, str], Counter] = defaultdict(Counter)
    for ln in lines:
        edges[(ln.page, ln.col)][round(ln.x0)] += 1
    col_left: dict[tuple[int, str], int] = {}
    for k, c in edges.items():
        common = [x for x, n in c.items() if n >= max(2, c.most_common(1)[0][1] // 3)]
        col_left[k] = min(common) if common else min(c)

    # typical line pitch (top-to-top distance) per page and column
    pitches: dict[tuple[int, str], list[float]] = defaultdict(list)
    for a, b in zip(lines, lines[1:]):
        if a.page == b.page and a.col == b.col:
            d = b.y0 - a.y0
            if 0 < d < 3 * max(a.size, 1):
                pitches[(a.page, a.col)].append(d)
    pitch = {k: sorted(v)[len(v) // 2] for k, v in pitches.items()}
    # the same, per text size: tiny table rows next to a caption must not set the caption's pitch
    sized: dict[tuple[int, str, float], list[float]] = defaultdict(list)
    for a, b in zip(lines, lines[1:]):
        if a.page == b.page and a.col == b.col and abs(a.size - b.size) <= 0.5:
            d = b.y0 - a.y0
            if 0 < d < 3 * max(a.size, 1):
                sized[(a.page, a.col, round(a.size))].append(d)
    sized_pitch = {k: sorted(v)[len(v) // 2] for k, v in sized.items() if len(v) >= 2}

    def usual_pitch(ln: Line) -> float:
        return sized_pitch.get((ln.page, ln.col, round(ln.size)),
                               pitch.get((ln.page, ln.col), 1.2 * max(ln.size, 1)))

    # right edge of each column; justified text lets a short line mark a paragraph end
    rights: dict[tuple[int, str], Counter] = defaultdict(Counter)
    for ln in lines:
        rights[(ln.page, ln.col)][round(ln.x1)] += 1
    col_right: dict[tuple[int, str], float] = {}
    justified: dict[tuple[int, str], bool] = {}
    for k, c in rights.items():
        edge, _ = max(c.items(), key=lambda kv: (sum(n for x, n in c.items() if abs(x - kv[0]) <= 2), kv[0]))
        near = sum(n for x, n in c.items() if abs(x - edge) <= 2)
        col_right[k] = edge
        justified[k] = sum(c.values()) >= 6 and near / sum(c.values()) >= 0.5

    def short_end(ln: Line) -> bool:
        k = (ln.page, ln.col)
        width = col_right.get(k, ln.x1) - col_left.get(k, ln.x0)
        return justified.get(k, False) and col_right[k] - ln.x1 > max(0.03 * width, 1.5 * max(ln.size, 1))

    def indented(ln: Line) -> bool:
        return ln.x0 - col_left.get((ln.page, ln.col), ln.x0) > 0.8 * max(ln.size, 1)

    seen_numeric = False
    section_styles: set[tuple[bool, bool, float]] = set()  # looks of numbered top-level headings

    def is_spaced(k: int) -> bool:
        if k == 0:
            return False
        a, b = lines[k - 1], lines[k]
        if a.page != b.page or a.col != b.col:
            return False
        usual = usual_pitch(b)
        return b.y0 - a.y0 > 1.5 * usual

    last_number: tuple | None = None             # number of the last numbered heading
    level_styles: dict[int, set] = defaultdict(set)  # looks of numbered headings, per level

    # First look over the whole document: how do its clearly numbered headings look?
    # (Lets an unnumbered heading such as "Keywords" before section 1, or a heading of an
    # unusual form such as "3.1 73 Reference Datasets", be matched to that look.)
    scan_last: tuple | None = None
    for ln0 in lines:
        info0 = _heading_info(ln0.text)
        if not info0 or not info0[0] or not number_fits(info0[0], scan_last):
            continue
        top0 = ln0.max_size or ln0.size
        title0 = info0[1]
        if not (ln0.bold or top0 >= body_size + 1.0 or (_caps(title0) and sum(c.isalpha() for c in title0) >= 4)):
            continue
        if top0 < body_size - 0.6:
            continue
        scan_last = _number_key(info0[0]) or scan_last
        level_styles[info0[2]].add(_style(ln0))
        if info0[2] == 1 and re.match(r"^\d", info0[0]):
            section_styles.add(_style(ln0))

    def is_centered(ln: Line) -> bool:
        k = (ln.page, ln.col)
        left, right = col_left.get(k, ln.x0), col_right.get(k, ln.x1)
        indent = ln.x0 - left
        return indent > 2 * max(ln.size, 1) and abs((right - ln.x1) - indent) < 0.15 * max(right - left, 1)

    def alone_on_line(line: Line, k: int) -> bool:
        """A whole bold line that stops short of the column edge, set apart above, with extra
        space below it too, and followed by plain body text in the same column: the look of a
        \\subsubsection* heading. LaTeX puts space after a display heading; a bold label made with
        \\textbf and a blank line has none, so it stays part of the text."""
        if not line.bold or k + 1 >= len(lines):
            return False
        nxt = lines[k + 1]
        key = (line.page, line.col)
        left, right = col_left.get(key, line.x0), col_right.get(key, line.x1)
        usual = usual_pitch(line)
        prev_ok = k == 0 or lines[k - 1].page != line.page or lines[k - 1].col != line.col or is_spaced(k)
        return (prev_ok and nxt.page == line.page and nxt.col == line.col and not nxt.bold
                and abs(nxt.size - body_size) <= 0.5 and line.x0 - left <= 0.5 * max(line.size, 1)
                and right - line.x1 > 2 * max(line.size, 1)
                and usual + 0.25 * max(line.size, 1) < nxt.y0 - line.y0 < usual + 2.5 * max(line.size, 1))

    def heading_test(line: Line, k: int):
        seen_abstract = any(h.title.lower().startswith("abstract") for h in result.headings)
        return _is_heading_line(line, body_size, seen_numeric, section_styles, is_spaced(k),
                                last_number, level_styles, is_centered(line), seen_abstract,
                                alone_on_line(line, k))

    def heading_at(k: int):
        return heading_test(lines[k], k)

    i = 0
    while i < len(lines):
        ln = lines[i]
        info = heading_at(i)
        j = i + 1
        # section number printed as its own line, title on the next line
        if not info and _NUMBER_ONLY.match(ln.text.strip()) and i + 1 < len(lines):
            nxt = lines[i + 1]
            # only inside the same column, never across the column gap, and never a caption
            if (nxt.page == ln.page and nxt.col == ln.col and not _CAPTION.match(nxt.text)
                    and 0 <= nxt.y0 - ln.y0 < 2.5 * max(ln.size, nxt.size, 1)
                    and nxt.x0 >= ln.x0 - 2):
                joined = Line(ln.text.strip().rstrip(".") + " " + nxt.text, min(ln.x0, nxt.x0), ln.y0,
                              max(ln.x1, nxt.x1), nxt.y1, size=nxt.size, bold=nxt.bold, page=nxt.page,
                              block=nxt.block, col=nxt.col, max_size=max(ln.max_size, nxt.max_size),
                              italic=nxt.italic)
                info = heading_test(joined, i)
                if info:
                    ln = joined
                    j = i + 2
        # run-in heading at the start of a paragraph, e.g. "Abstract. We present ..."
        if not info and ln.bold_prefix and not ln.bold:
            name = ln.bold_prefix.rstrip(".:\u2014- ").strip()
            if name.lower() in _RUN_IN and ln.text.startswith(ln.bold_prefix):
                flush_chunk()
                number, title, level = "", name, 1
                section = name
                result.headings.append(Heading(text=name, number="", title=name, level=1, page=ln.page))
                rest = ln.text[len(ln.bold_prefix):].strip()
                ln = Line(rest, ln.x0, ln.y0, ln.x1, ln.y1, size=ln.size, bold=False, page=ln.page,
                          block=ln.block, col=ln.col, max_size=ln.max_size, italic=ln.italic)
                lines[i] = ln
                prev = None
                if not rest:
                    i += 1
                    continue
        if info:
            # a heading may wrap onto further lines in the same style
            text = ln.text
            style = _style(ln)
            def same_style(nxt: Line) -> bool:
                if nxt.bold != ln.bold or abs((nxt.max_size or nxt.size) - style[2]) >= 0.6:
                    return False
                if ln.bold:
                    return True
                # not bold: only small caps / ALL CAPS or italic headings can wrap, in the same look
                return (style[1] or ln.italic) and _caps(nxt.text) == style[1] and nxt.italic == ln.italic

            while (j < len(lines) and lines[j].page == ln.page and lines[j].col == ln.col
                   and same_style(lines[j])
                   and -0.5 * max(ln.size, 1) <= lines[j].y0 - lines[j - 1].y1 < 1.2 * max(ln.size, 1)
                   and len(text) + len(lines[j].text) < 160):
                nxt_info = heading_at(j)
                if nxt_info and nxt_info[0]:
                    break  # the next line is a numbered heading of its own
                text = text + " " + lines[j].text
                j += 1
            if text != ln.text:
                info = _heading_info(text) or (("", text.strip(), 1) if info[0] == ""
                                               and _looks_like_title(text, max_words=20) else info)
            if (info[0] == "" and _heading_info(text) is None
                    and any(is_centered(x) for x in lines[i:j])):
                # an unnumbered bold block set in the middle of the column (a centred title such as
                # BERT's appendix title) is not a section heading: keep it as text
                info = None
                j = i + 1
        if info:
            flush_chunk()
            number, title, level = info
            if number:
                last_number = _number_key(number) or last_number
                level_styles[level].add(_style(ln))
            if re.match(r"^\d", number):
                seen_numeric = True
                if level == 1:
                    section_styles.add(_style(ln))
            section = title if not number else f"{number} {title}"
            result.headings.append(Heading(text=text, number=number, title=title, level=level, page=ln.page))
            prev = None
            i = j
            continue

        new_para = False
        if prev is None or not para_text:
            new_para = True
        elif _CAPTION.match(ln.text):
            new_para = True  # "Figure 2:" / "Table 1." starts a caption
        elif ln.page == prev.page and (ln.col == "full") != (prev.col == "full"):
            new_para = True  # moving between column text and a full-width line
        elif ln.page != prev.page or ln.col != prev.col:
            # column or page change: a paragraph usually continues
            new_para = bool(re.search(r"[.!?:]$", para_text.rstrip())) and (
                indented(ln) or short_end(prev) or (ln.col == "full") != (prev.col == "full"))
        else:
            step = ln.y0 - prev.y0
            usual = usual_pitch(ln)
            if step > 1.3 * usual or step < -0.5 * usual:
                new_para = True
            elif abs(ln.size - prev.size) > 1.0:
                new_para = True
            elif indented(ln) and not indented(prev) and re.search(r"[.!?:]$", para_text.rstrip()):
                new_para = True  # first-line indent after a finished sentence
        if new_para:
            flush_para()
            para_page = ln.page
        if not para_text:
            para_text = ln.text
            para_starts = [(0, ln.page)]
            para_page = para_page or ln.page
        else:
            if para_text.endswith("-"):
                joined, handled = _join_hyphen(para_text, ln.text, vocab, ln.page,
                                               result.hyphen_decisions)
                offset = len(joined) - len(ln.text)
                para_text = joined
            else:
                offset = len(para_text) + 1
                para_text = para_text + " " + ln.text
            para_starts.append((offset, ln.page))
        para_end = ln.page
        prev = ln
        i += 1
    flush_chunk()
    result.chunks = chunks


def _split_long(paragraphs: list[Paragraph], max_chars: int) -> list[list[Paragraph]]:
    parts: list[list[Paragraph]] = []
    current: list[Paragraph] = []
    size = 0
    for p in paragraphs:
        if current and size + len(p.text) > max_chars:
            parts.append(current)
            current, size = [], 0
        current.append(p)
        size += len(p.text) + 2
    if current:
        parts.append(current)
    return parts
