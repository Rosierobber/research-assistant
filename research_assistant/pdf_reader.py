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
    reading_order: str = "native"   # "native" (the PDF's own text order) or "geometry" (fallback)
    layout_uncertain: bool = False  # the final order and the page layout disagree: check this page
    layout_note: str = ""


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
    def layout_uncertain_pages(self) -> list[int]:
        return [p.page for p in self.pages if p.layout_uncertain]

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
    finds = {pg.page: page_gutter(by_page.get(pg.page, []), page_dims[pg.page][0], body_size)
             for pg in text_pages}
    layout = document_layout(list(finds.values()))
    for pg in text_pages:
        page_lines = by_page.get(pg.page, [])
        width = page_dims[pg.page][0]
        # the paper's usual gap: the middle one of its clear pages of the same width
        same = sorted(f.gutter for p, f in finds.items() if f.strong and abs(page_dims[p][0] - width) < 1)
        paper_gutter = same[len(same) // 2] if same else None
        cols, page_ordered, check = _order_page(page_lines, width, cfg, body_size, layout, paper_gutter)
        pg.columns = cols
        pg.reading_order = check.source
        pg.layout_uncertain = check.uncertain
        pg.layout_note = check.note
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
    if result.layout_uncertain_pages:
        result.message += (f" Layout uncertain on page(s) {result.layout_uncertain_pages}: the reading order "
                           "may be wrong there, check these pages before relying on them.")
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
#
# The PDF's own text order (the order in which the page draws its text, as PyMuPDF gives it with
# get_text("dict", sort=False)) is the main reading order: LaTeX and most word processors draw a
# page column by column. Geometry checks that order and takes over only when it is clearly wrong
# (text drawn row by row across the columns, or in no order at all). Columns are split at the
# page's real empty vertical gap, the gutter, found from the text lines on each page and in each
# band of the page. Page width / 2 is never used, and no two pieces are ever joined across the
# gutter.

Gutter = tuple[float, float]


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


def _across_gutter(a: Line, b: Line, gutter: Gutter | None) -> bool:
    """True when the space between a and b holds the gutter: they belong to different columns."""
    if gutter is None:
        return False
    centre = (gutter[0] + gutter[1]) / 2
    lo, hi = (a, b) if a.x0 <= b.x0 else (b, a)
    return lo.x1 < centre < hi.x0


def _row_groups(lines: list[Line]) -> list[list[Line]]:
    lines = sorted(lines, key=lambda l: (l.y0, l.x0))
    groups: list[list[Line]] = []
    for ln in lines:
        if groups and _same_row(groups[-1][0], ln):
            groups[-1].append(ln)
        else:
            groups.append([ln])
    return groups


def _join_pieces(row: list[Line], gutter: Gutter | None) -> list[Line]:
    """Join side-by-side pieces of one visual line, never across the gutter."""
    pieces = sorted(row, key=lambda l: l.x0)
    out: list[list[Line]] = []
    for piece in pieces:
        for line_group in out:
            last = line_group[-1]
            if (_same_row(last, piece) and piece.x0 >= last.x1 - 1
                    and not _across_gutter(last, piece, gutter)):
                line_group.append(piece)
                break
        else:
            out.append([piece])
    return sorted((_merge_row(g) for g in out), key=lambda l: (l.y0, l.x0))


def _rows(lines: list[Line], gutter: Gutter | None = None) -> list[Line]:
    """Sort top to bottom and join pieces that sit on the same row (left to right), never
    across the gutter."""
    out: list[Line] = []
    for row in _row_groups(lines):
        out.extend(_join_pieces(row, gutter))
    return out


def _text_lines(lines: list[Line], body_size: float) -> list[Line]:
    """Lines that can show where the columns are: no tiny figure labels."""
    return [l for l in lines if l.size >= body_size - 2.5 and l.x1 - l.x0 > 0.5]


def _is_body(ln: Line, body_size: float, width: float) -> bool:
    return abs(ln.size - body_size) <= 1.5 and ln.x1 - ln.x0 >= 0.15 * width


@dataclass
class GutterFind:
    gutter: Gutter | None
    left: int = 0      # text lines wholly left of the gutter
    right: int = 0     # text lines wholly right of it
    across: int = 0    # lines across it (full-width lines)
    full_lines: int = 0  # with no gutter: text lines over half the page wide

    @property
    def strong(self) -> bool:
        return self.gutter is not None and self.left >= 5 and self.right >= 5


def _common_left_edge(lines: list[Line], width: float) -> bool:
    """Column text starts at one left edge (give or take a paragraph indent), or two when part of
    it is an indented list; the cells of a table, or the parts of a figure, start all over the
    place."""
    if not lines:
        return True
    tol = max(15.0, 0.03 * width)
    rest = list(lines)
    for _ in range(2):        # the usual left edge, and one more (an indented list or quote)
        if not rest:
            break
        edge = Counter(round(l.x0 / 3) for l in rest).most_common(1)[0][0] * 3
        rest = [l for l in rest if abs(l.x0 - edge) > tol]
    return len(rest) <= 0.3 * len(lines)


def find_gutter(lines: list[Line], width: float, body_size: float, min_side: int = 3) -> GutterFind:
    """The page's empty vertical gap between two columns, from the text lines.

    Over the middle half of the page, count how many lines cover each x position. A gutter is a
    stretch where the count is lowest (only full-width lines cross it), at least 3 pt wide, with
    at least `min_side` text lines (not tiny print, at least 15% of the page wide) wholly on each
    side and more lines beside it, on each side, than across it. Gutters off the page centre,
    narrow gutters and unequal margins are all found the same way."""
    text = _text_lines(lines, body_size)
    lo, hi = int(0.25 * width), int(math.ceil(0.75 * width))
    if len(text) < 2 * min_side or hi <= lo:
        return GutterFind(None)
    diff = [0] * (hi - lo + 2)
    for l in text:
        a, b = max(lo, math.ceil(l.x0)), min(hi, math.floor(l.x1))
        if a <= b:
            diff[a - lo] += 1
            diff[b - lo + 1] -= 1
    cover, run = [], 0
    for d in diff[:-1]:
        run += d
        cover.append(run)
    best: tuple[tuple, GutterFind] | None = None
    for level in sorted(set(cover))[:3]:            # the emptiest stretches first
        start = None
        for i, c in enumerate(cover + [level + 1]):
            if c <= level and start is None:
                start = i
            elif c > level and start is not None:
                g0, g1 = start + lo - 0.5, i - 1 + lo + 0.5
                start = None
                if g1 - g0 < 3:
                    continue
                left = [l for l in text if l.x1 <= g0 + 0.5]
                right = [l for l in text if l.x0 >= g1 - 0.5]
                across = len(text) - len(left) - len(right)
                lw = [l for l in left if l.x1 - l.x0 >= 0.15 * width]   # column text, not labels
                rw = [l for l in right if l.x1 - l.x0 >= 0.15 * width]
                lb, rb = len(lw), len(rw)
                if lb < min_side or rb < min_side or across > min(len(left), len(right)):
                    continue
                if not (_common_left_edge(lw, width) and _common_left_edge(rw, width)):
                    continue  # a table's cells, not two columns of text
                score = (min(lb, rb), -across, g1 - g0)
                if best is None or score > best[0]:
                    # tighten to the real edges of the column text
                    g0 = max([l.x1 for l in left] + [g0 - 0.5])
                    g1 = min([l.x0 for l in right] + [g1 + 0.5])
                    best = (score, GutterFind((g0, g1), lb, rb, across))
        if best is not None:
            break
    return best[1] if best else GutterFind(None)


def page_gutter(lines: list[Line], width: float, body_size: float) -> GutterFind:
    """Gutter evidence for one page (for the paper-wide layout)."""
    found = find_gutter(lines, width, body_size, min_side=3)
    if found.gutter is None:
        # how much running text crosses the page: lines over half the page wide
        found.full_lines = sum(1 for l in _text_lines(lines, body_size) if l.x1 - l.x0 >= 0.55 * width)
    return found


def document_layout(finds: list[GutterFind]) -> str | None:
    """The paper's usual layout from its clear pages: "two", "one" or None. A clear one-column
    page has running text across the page; a page with little text decides nothing."""
    two = sum(1 for f in finds if f.strong)
    one = sum(1 for f in finds if f.gutter is None and f.full_lines >= 5)
    return "two" if two > one else "one" if one > two else None


@dataclass
class Band:
    lines: list[Line]
    gutter: Gutter | None
    cut: Line | None = None      # the full-width line that ends this band, if any


def _bands(lines: list[Line], width: float, body_size: float, layout: str | None,
           paper_gutter: Gutter | None = None) -> list[Band]:
    """Cut the page into horizontal bands at full-width lines, and find each band's gutter."""
    # in a two-column paper even a last page with one line at the top of the right column has
    # two columns; in a one-column paper a page needs clear evidence
    min_side = 1 if layout == "two" else 5 if layout == "one" else 3
    found = find_gutter(lines, width, body_size, min_side=min_side)
    if found.gutter is None and layout == "two" and paper_gutter is not None:
        # a page with too little text to show its own gap (the end of the last column) keeps
        # the paper's usual gap, as long as no text crosses it
        centre = (paper_gutter[0] + paper_gutter[1]) / 2
        if lines and not any(l.x0 < centre < l.x1 for l in _text_lines(lines, body_size)):
            found = GutterFind(paper_gutter)
    if found.gutter is None:
        return [Band(sorted(lines, key=lambda l: (l.y0, l.x0)), None)]
    g = found.gutter
    centre = (g[0] + g[1]) / 2
    side = [l for l in lines if not (l.x0 < centre < l.x1)]
    body_side = [l for l in side if _is_body(l, body_size, width)]

    def beside_column_text(f: Line) -> bool:
        return any(min(f.y1, c.y1) - max(f.y0, c.y0) > 0.3 * min(f.y1 - f.y0, c.y1 - c.y0)
                   for c in body_side)

    # cut at body-size lines across the gutter, and at other lines across it with no column text
    # beside them (a full-width figure's labels, a centred title)
    page_edges = _column_edges(lines, g, width)
    cuts = sorted([l for l in lines if l.x0 < centre < l.x1
                   and (_is_body(l, body_size, width) or not beside_column_text(l))], key=lambda l: l.y0)
    cut_ids = {id(c) for c in cuts}
    marks = [(c.y0 + c.y1) / 2 for c in cuts]
    groups: list[list[Line]] = [[] for _ in range(len(cuts) + 1)]
    for ln in lines:
        if id(ln) not in cut_ids:
            groups[bisect.bisect_right(marks, (ln.y0 + ln.y1) / 2)].append(ln)
    bands: list[Band] = []
    for k, group in enumerate(groups):
        gutter: Gutter | None = None
        if group:
            own = find_gutter(group, width, body_size, min_side=2)
            if own.gutter is not None and (min(own.left, own.right) >= 8
                                           or _same_columns(group, own.gutter, page_edges, width)):
                gutter = own.gutter            # this band's own gap
            elif _fits_page_gap(group, g, width, body_size) and _same_columns(group, g, page_edges, width):
                gutter = g                     # a band with little text that fits the page's columns
        bands.append(Band(group, gutter, cuts[k] if k < len(cuts) else None))
    return bands


def _column_edges(lines: list[Line], g: Gutter, width: float) -> tuple[float | None, float | None]:
    """Where the left and the right column text start (the most common left edge on each side)."""
    centre = (g[0] + g[1]) / 2
    out = []
    for side in ([l for l in lines if l.x1 < centre], [l for l in lines if l.x0 > centre]):
        wide = [l for l in side if l.x1 - l.x0 >= 0.15 * width]
        if not wide:
            out.append(None)
            continue
        c = Counter(round(l.x0 / 3) for l in wide)
        out.append(c.most_common(1)[0][0] * 3)
    return out[0], out[1]


def _same_columns(group: list[Line], gutter: Gutter, edges: tuple, width: float) -> bool:
    """A small band's gap counts only when its text starts at the page's own column edges: a
    table whose cells leave a gap open is not two columns."""
    mine = _column_edges(group, gutter, width)
    tol = max(15.0, 0.03 * width)
    return all(a is None or b is None or abs(a - b) <= tol for a, b in zip(mine, edges))


def _fits_page_gap(group: list[Line], g: Gutter, width: float, body_size: float) -> bool:
    """A band too small to find its own gap still follows the page's columns when nothing in it
    crosses the gap and its text on each side starts at that column's left edge (a table whose
    cells happen to leave the same gap open does not)."""
    centre = (g[0] + g[1]) / 2
    text = _text_lines(group, body_size)
    if any(l.x0 < centre < l.x1 for l in text):
        return False
    left = [l for l in text if l.x1 < centre and l.x1 - l.x0 >= 0.15 * width]
    right = [l for l in text if l.x0 > centre and l.x1 - l.x0 >= 0.15 * width]
    near_gap = all(l.x0 - g[1] <= max(15.0, 0.03 * width) for l in right)
    return bool(left or right) and near_gap and _common_left_edge(left, width)


def _label_columns(bands: list[Band]) -> None:
    for band in bands:
        if band.cut is not None:
            band.cut.col = "full"
        if band.gutter is None:
            for ln in band.lines:
                ln.col = "full"
            continue
        centre = (band.gutter[0] + band.gutter[1]) / 2
        for ln in band.lines:
            ln.col = "left" if ln.x1 < centre else "right" if ln.x0 > centre else "full"


def _band_of(bands: list[Band]) -> dict[int, Band]:
    out = {}
    for band in bands:
        for ln in band.lines:
            out[id(ln)] = band
        if band.cut is not None:
            out[id(band.cut)] = band
    return out


def _native_rows(lines: list[Line], bands: list[Band]) -> list[Line]:
    """The PDF's own order, with neighbouring pieces of one visual line joined (never across
    the gutter)."""
    where = _band_of(bands)
    out: list[Line] = []
    group: list[Line] = []
    for ln in lines:                        # lines arrive in the order the page draws them
        if group:
            last = group[-1]
            band = where.get(id(last))
            gutter = band.gutter if band is not None else None
            if (_same_row(last, ln) and ln.col == last.col
                    and (ln.x0 >= max(g.x1 for g in group) - 1 or ln.x1 <= min(g.x0 for g in group) + 1)
                    and not any(_across_gutter(g, ln, gutter) for g in group)):
                group.append(ln)
                continue
            out.append(_merge_row(group))
        group = [ln]
    if group:
        out.append(_merge_row(group))
    return out


def _geometric_order(bands: list[Band], body_size: float, width: float) -> list[Line]:
    """Layout order: band by band; in a band with column text, the left column then the right;
    a band with no body text (a figure, a table in tiny print) row by row."""
    ordered: list[Line] = []
    for band in bands:
        has_body = any(_is_body(l, body_size, width) or abs(l.size - body_size) <= 1.5
                       for l in band.lines if l.col != "full")
        if band.gutter is not None and has_body:
            for ln in band.lines:            # a stray piece across the middle beside column text
                if ln.col == "full":
                    ln.col = "left" if (ln.x0 + ln.x1) / 2 < sum(band.gutter) / 2 else "right"
            ordered.extend(_rows([l for l in band.lines if l.col == "left"], band.gutter))
            ordered.extend(_rows([l for l in band.lines if l.col == "right"], band.gutter))
        else:
            ordered.extend(_rows(band.lines, band.gutter))
        if band.cut is not None:
            ordered.append(band.cut)
    return ordered


def _lis_share(seq: list[int]) -> float:
    """Share of the items in their longest increasing run (1.0 = same order)."""
    if not seq:
        return 1.0
    tails: list[int] = []
    for v in seq:
        k = bisect.bisect_left(tails, v)
        if k == len(tails):
            tails.append(v)
        else:
            tails[k] = v
    return len(tails) / len(seq)


@dataclass
class OrderCheck:
    source: str = "native"       # "native" (the PDF's own order) or "geometry"
    row_mixes: int = 0           # native order steps from one column to the other on the same row
    back_steps: int = 0          # native order steps clearly up the same column
    agreement: float = 1.0       # how far the final order agrees with the layout order (body text)
    uncertain: bool = False
    note: str = ""


def _column_text(bands: list[Band], body_size: float, width: float):
    """A test for lines of running column text: body size, starting at their column's usual left
    edge and filling most of the column (table cells and figure text do not)."""
    info = {}
    for band in bands:
        if band.gutter is None:
            body = [l for l in band.lines if _is_body(l, body_size, width)]
            if body:
                edge = Counter(round(l.x0 / 3) for l in body).most_common(1)[0][0] * 3
                span = max(l.x1 for l in body) - edge
                for ln in band.lines:
                    info[(round(ln.x0, 1), round(ln.y0, 1))] = ("one", edge, span)
            continue
        g0, g1 = band.gutter
        centre = (g0 + g1) / 2
        le, re_ = _column_edges(band.lines, band.gutter, width)
        right_end = max((l.x1 for l in band.lines if l.x0 > centre), default=width)
        for ln in band.lines:
            info[(round(ln.x0, 1), round(ln.y0, 1))] = (le, re_, g0, g1, right_end, centre)
    tol = max(15.0, 0.03 * width)

    def test(ln: Line) -> bool:
        if not _is_body(ln, body_size, width):
            return False
        got = info.get((round(ln.x0, 1), round(ln.y0, 1)))
        if got is None:
            return False
        if got[0] == "one":                  # one-column band: a line of the running text
            _, edge, span = got
            return ln.col == "full" and abs(ln.x0 - edge) <= tol and ln.x1 - ln.x0 >= 0.6 * span
        if ln.col not in ("left", "right"):
            return False
        le, re_, g0, g1, right_end, centre = got
        if ln.col == "left":
            return le is not None and abs(ln.x0 - le) <= tol and ln.x1 - ln.x0 >= 0.6 * (g0 - le)
        return re_ is not None and abs(ln.x0 - re_) <= tol and ln.x1 - ln.x0 >= 0.6 * (right_end - re_)
    return test


def _native_problems(order: list[Line], is_column_text) -> tuple[int, int, int]:
    """Signs that the PDF's own order is wrong, from geometry: a step between the columns on
    the same row (rows read across), or a step clearly back up the same column. Only running
    column text counts: the rows of a table are read across on purpose."""
    body = [l for l in order if is_column_text(l)]
    mixes = back = 0
    for a, b in zip(body, body[1:]):
        if {a.col, b.col} == {"left", "right"} and _same_row(a, b):
            mixes += 1
        elif a.col == b.col and b.y0 < a.y0 - 0.5 * max(a.y1 - a.y0, 1):
            back += 1          # the next line of running text sits above this one
    return mixes, back, max(len(body) - 1, 0)


def _order_page(lines: list[Line], width: float, cfg: dict[str, Any],
                body_size: float | None = None, layout: str | None = None,
                paper_gutter: Gutter | None = None) -> tuple[int, list[Line], OrderCheck]:
    """Reading order of one page: the PDF's own order, checked by geometry (see the section
    comment). Returns the number of columns, the ordered lines and what the check found."""
    check = OrderCheck()
    if not lines:
        return 1, [], check
    if body_size is None:
        body_size = _body_size(lines)
    bands = _bands(lines, width, body_size, layout, paper_gutter)
    _label_columns(bands)
    cols = 2 if any(b.gutter is not None and any(l.col == "right" for l in b.lines) for b in bands) else 1
    native = _native_rows(lines, bands)
    geometric = _geometric_order(bands, body_size, width)
    # the same column labels for both orders (the geometric pass may move a stray piece)
    mixes, back, steps = _native_problems(native, _column_text(bands, body_size, width))
    check.row_mixes, check.back_steps = mixes, back
    native_wrong = mixes >= 3 or (steps >= 6 and back >= 3 and back > 0.25 * steps)
    final = geometric if native_wrong else native
    check.source = "geometry" if native_wrong else "native"

    # safety net: compare the final order with the layout order on body text
    def key(l: Line) -> tuple:
        return (round(l.y0, 1), round(l.x0, 1))

    geo_rank = {}
    for i, l in enumerate(geometric):
        for piece_key in [key(l)]:
            geo_rank.setdefault(piece_key, i)
    body_final = [l for l in final if _is_body(l, body_size, width)]
    ranks = [geo_rank[key(l)] for l in body_final if key(l) in geo_rank]
    check.agreement = round(_lis_share(ranks), 3)
    if native_wrong:
        check.uncertain = True
        check.note = (f"the PDF's own text order looked wrong ({mixes} steps across the columns on one row, "
                      f"{back} steps back up a column); used the layout order")
    elif len(ranks) >= 8 and check.agreement < cfg.get("layout_min_agreement", 0.7):
        check.uncertain = True
        check.note = (f"the PDF's own text order and the page layout disagree "
                      f"(only {check.agreement:.0%} of body lines in the same order)")
    return cols, final, check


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


def effective_key(num: str, last: tuple | None, local: bool = False) -> tuple | None:
    """A section number as a position in the paper. Inside an appendix section ("B"), headings
    numbered by hand from 1 again ("1.", "2.1.") are its parts: B.1, B.2.1. That reading starts
    only straight after the bare appendix heading ("B"), and goes on while the headings keep
    that numbering (`local`); after "C.1" a "2." is not C.2."""
    key = _number_key(num)
    if key and last and isinstance(last[0], str) and isinstance(key[0], int) and (len(last) == 1 or local):
        return (last[0],) + key
    return key


def is_local_number(num: str, last: tuple | None) -> bool:
    """Is this a by-hand number inside an appendix section (digits after a lettered heading)?"""
    return bool(num) and num[0].isdigit() and last is not None and isinstance(last[0], str)


def number_fits(num: str, last: tuple | None, local: bool = False) -> bool:
    """Does a section number follow the previous one? 3.2 may follow 3.1 (next), 3 (first child),
    or 2.4 (next section); "A" may start the appendix after numbered sections. One skipped
    number is tolerated, in case a heading was missed."""
    key = effective_key(num, last, local)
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


def infer_unnumbered_styles(lines: list[Line], body_size: float, spaced_or_top) -> dict[tuple, int]:
    """For a paper with NO numbered headings (e.g. AAAI style): learn its heading looks from the
    text itself. A heading look is bold or caps, bigger than body text, used for short title-like
    lines that stand apart (space above, or first line of a column), after the paper's first named
    heading (Abstract, Introduction, ...), so the title and author lines do not count. A look counts
    if it is used at least twice, or by a named heading other than the abstract (References,
    Acknowledgments ...). Bigger looks are higher levels: the biggest is level 1, the next level 2.
    Returns {look: level}. Nothing is hard-coded about any template."""
    start = None
    named_styles: set[tuple] = set()
    for k, ln in enumerate(lines):
        info = _heading_info(ln.text)
        if info and not info[0] and (ln.bold or _caps(ln.text)):
            if start is None:
                start = k
            if not ln.text.strip().lower().startswith("abstract"):
                named_styles.add(_style(ln))
    if start is None:
        return {}
    counts: Counter = Counter()
    for k in range(start, len(lines)):
        ln = lines[k]
        bold, caps, size = _style(ln)
        if not (bold or caps) or size < body_size + 0.5:
            continue
        if _CAPTION.match(ln.text) or not _looks_like_title(ln.text, max_words=12):
            continue
        if not spaced_or_top(k):
            continue
        counts[(bold, caps, size)] += 1
    looks = {st for st, n in counts.items() if n >= 2} | {st for st in named_styles if st in counts}
    if not looks:
        return {}
    sizes = sorted({st[2] for st in looks}, reverse=True)
    return {st: min(sizes.index(st[2]) + 1, 3) for st in looks}


def _is_heading_line(ln: Line, body_size: float, seen_numeric: bool = True,
                     section_styles: set[tuple[bool, bool, float]] | None = None,
                     spaced: bool = False, last_number: tuple | None = None,
                     level_styles: dict[int, set] | None = None,
                     centered: bool = False, seen_abstract: bool = False,
                     alone: bool = False, top: bool = False, local: bool = False,
                     inferred_styles: dict[tuple, int] | None = None) -> tuple[str, str, int] | None:
    """A heading is recognised by its numbering or name, plus how it looks:
    bold, bigger than body text, ALL CAPS / small caps, italic (numbered
    subsections only) or set apart by extra space above it. A number must follow
    the previous section number, so list items ("1. Question: ...") and figure text
    are not headings."""
    top = ln.max_size or ln.size
    if top < body_size - 0.6:
        return None  # smaller than body text: captions, tables, footnotes
    info = _heading_info(ln.text)
    if info and info[0] and not number_fits(info[0], last_number, local):
        return None
    if info is None and level_styles:
        relaxed = _heading_info_relaxed(ln.text)
        if relaxed and number_fits(relaxed[0], last_number, local) and \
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
        if (num and top and level_styles and _style(ln) in level_styles.get(level, set())
                and _looks_like_title(title, max_words=10)):
            return info  # at the top of a column, where space above cannot be seen: the same
                         # look as the paper's other headings of this level
        return None
    if (inferred_styles and seen_abstract and (spaced or top) and not _CAPTION.match(ln.text)
            and _looks_like_title(ln.text, max_words=12) and _style(ln) in inferred_styles):
        # a paper without numbered headings: a heading look learned from the paper itself
        return "", ln.text.strip(), inferred_styles[_style(ln)]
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
    local_numbering = False                      # inside an appendix section numbered by hand
    scan_local = False
    level_styles: dict[int, set] = defaultdict(set)  # looks of numbered headings, per level

    # First look over the whole document: how do its clearly numbered headings look?
    # (Lets an unnumbered heading such as "Keywords" before section 1, or a heading of an
    # unusual form such as "3.1 73 Reference Datasets", be matched to that look.)
    scan_last: tuple | None = None
    scan_digits = False
    for ln0 in lines:
        info0 = _heading_info(ln0.text)
        if not info0 or not info0[0] or not number_fits(info0[0], scan_last, scan_local):
            continue
        if re.match(r"^[A-Z]", info0[0]) and not scan_digits:
            continue  # "A Study of ..." before any numbered section is a title, not appendix A
                      # (the same rule as the main pass below)
        top0 = ln0.max_size or ln0.size
        title0 = info0[1]
        if not (ln0.bold or top0 >= body_size + 1.0 or (_caps(title0) and sum(c.isalpha() for c in title0) >= 4)):
            continue
        if top0 < body_size - 0.6:
            continue
        was_local = is_local_number(info0[0], scan_last)
        scan_last = effective_key(info0[0], scan_last, scan_local) or scan_last
        scan_local = was_local
        level_styles[info0[2]].add(_style(ln0))
        if info0[2] == 1 and re.match(r"^\d", info0[0]):
            section_styles.add(_style(ln0))
        if re.match(r"^\d", info0[0]):
            scan_digits = True

    inferred_styles: dict[tuple, int] = {}
    if not level_styles:
        def _spaced_or_top(k: int) -> bool:
            return is_spaced(k) or k == 0 or lines[k - 1].page != lines[k].page or lines[k - 1].col != lines[k].col
        inferred_styles = infer_unnumbered_styles(lines, body_size, _spaced_or_top)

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

    def top_of_column(line: Line, k: int) -> bool:
        """The first line of a column on its page, and short (not a sentence running on)."""
        if k > 0 and lines[k - 1].page == line.page and lines[k - 1].col == line.col:
            return False
        right = col_right.get((line.page, line.col), line.x1)
        return right - line.x1 > 2 * max(line.size, 1)

    def heading_test(line: Line, k: int):
        seen_abstract = any(h.title.lower().startswith("abstract") for h in result.headings)
        return _is_heading_line(line, body_size, seen_numeric, section_styles, is_spaced(k),
                                last_number, level_styles, is_centered(line), seen_abstract,
                                alone_on_line(line, k), top_of_column(line, k), local_numbering,
                                inferred_styles)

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
            if (info[0] == "" and _heading_info(text) is None and _style(ln) not in inferred_styles
                    and any(is_centered(x) for x in lines[i:j])):
                # an unnumbered bold block set in the middle of the column (a centred title such as
                # BERT's appendix title) is not a section heading: keep it as text
                info = None
                j = i + 1
        if info:
            flush_chunk()
            number, title, level = info
            if number:
                was_local = is_local_number(number, last_number)
                last_number = effective_key(number, last_number, local_numbering) or last_number
                local_numbering = was_local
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
