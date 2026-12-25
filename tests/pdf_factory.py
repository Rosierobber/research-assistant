"""Builds synthetic test PDFs with an exact answer key.

The factory lays text out itself, line by line, so the test knows the true
reading order, the headings, every line-end hyphen and the page of every
paragraph. Nothing here is copied from a real paper.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

PAGE_W, PAGE_H = 612, 792
MARGIN_X, TOP, BOTTOM = 54, 72, 720
GUTTER = 18
BODY_FONT, BOLD_FONT = "tiro", "tibo"
BODY_SIZE, HEAD_SIZE = 10, 11
LEADING = 12.2

# words with allowed hyphenation points, written with "|"
BREAKABLE = [
    "con|vo|lu|tion|al", "rep|re|sen|ta|tions", "ar|chi|tec|ture", "op|ti|mi|za|tion",
    "per|for|mance", "ex|per|i|ments", "trans|for|ma|tion", "eval|u|a|tion", "gen|er|al|iza|tion",
    "in|for|ma|tion", "com|pu|ta|tion|al", "sig|nif|i|cant|ly", "pa|ram|e|ters", "dis|tri|bu|tion",
    "ap|prox|i|ma|tion", "re|sid|u|al", "at|ten|tion", "se|quen|tial", "con|fig|u|ra|tion",
    "ac|cu|ra|cy", "un|der|stand|ing", "clas|si|fi|ca|tion", "in|ter|pre|ta|tion",
]
COMPOUNDS = ["state-of-the-art", "pre-trained", "fine-tuning", "self-attention", "end-to-end"]
PLAIN = [
    "the", "model", "we", "data", "layer", "results", "show", "that", "this", "network", "is",
    "trained", "on", "a", "large", "set", "of", "images", "with", "our", "method", "and", "in",
    "each", "case", "error", "rate", "drops", "when", "depth", "grows", "for", "all", "tasks",
    "baseline", "deeper", "uses", "fewer", "steps", "than", "prior", "work", "it", "learns",
    "features", "from", "raw", "input", "which", "helps", "training", "test", "score",
]


def _word_bank() -> list[str]:
    bank = [w.replace("|", "") for w in BREAKABLE] * 3 + COMPOUNDS * 2 + PLAIN * 4
    return bank


BREAKS = {w.replace("|", ""): w.split("|") for w in BREAKABLE}


@dataclass
class KeyParagraph:
    section: str
    text: str
    page: int


@dataclass
class PaperKey:
    title: str
    headings: list[str] = field(default_factory=list)
    paragraphs: list[KeyParagraph] = field(default_factory=list)
    hyphen_breaks: list[tuple[str, str, str]] = field(default_factory=list)  # left, right, expected
    header: str = ""
    pages: int = 0


def make_text(rng: random.Random, n_sentences: int) -> str:
    bank = _word_bank()
    sentences = []
    for _ in range(n_sentences):
        words = [rng.choice(bank) for _ in range(rng.randint(8, 18))]
        words[0] = words[0][0].upper() + words[0][1:]
        sentences.append(" ".join(words) + ".")
    return " ".join(sentences)


class Layout:
    def __init__(self, doc: pymupdf.Document, key: PaperKey, columns: int, header: str | None,
                 footer_numbers: bool, stamp: str | None, para_gap: float,
                 margins: tuple[float, float] | None = None, gutter: float | None = None,
                 left_share: float = 0.5):
        self.doc, self.key, self.columns = doc, key, columns
        self.header, self.footer_numbers, self.stamp = header, footer_numbers, stamp
        self.para_gap = para_gap
        self.page: pymupdf.Page | None = None
        self.col = 0
        self.y = TOP
        self.top = TOP
        ml, mr = margins or (MARGIN_X, MARGIN_X)
        g = GUTTER if gutter is None else gutter
        if columns == 2:
            # unequal margins, a narrow gutter or unequal columns move the gap off the page centre
            text_w = PAGE_W - ml - mr - g
            wl = text_w * left_share
            self.cols = [(ml, ml + wl), (ml + wl + g, PAGE_W - mr)]
        else:
            self.cols = [(ml, PAGE_W - mr)]
        self.new_page()

    def new_page(self) -> None:
        self.page = self.doc.new_page(width=PAGE_W, height=PAGE_H)
        n = self.doc.page_count
        if self.header:
            w = pymupdf.get_text_length(self.header, fontname="helv", fontsize=8)
            self.page.insert_text(((PAGE_W - w) / 2, 40), self.header, fontname="helv", fontsize=8)
        if self.footer_numbers:
            s = str(n + 4)  # printed number differs from the PDF index on purpose
            w = pymupdf.get_text_length(s, fontname="tiro", fontsize=9)
            self.page.insert_text(((PAGE_W - w) / 2, 760), s, fontname="tiro", fontsize=9)
        if self.stamp and n == 1:
            self.page.insert_text((32, 560), self.stamp, fontname="tiro", fontsize=16, rotate=90)
        self.col = 0
        self.top = TOP
        self.y = TOP

    def advance(self, height: float) -> None:
        if self.y + height > BOTTOM:
            if self.col + 1 < len(self.cols):
                self.col += 1
                self.y = self.top
            else:
                self.new_page()

    @property
    def x0(self) -> float:
        return self.cols[self.col][0]

    @property
    def width(self) -> float:
        return self.cols[self.col][1] - self.cols[self.col][0]

    def title(self, text: str) -> None:
        w = pymupdf.get_text_length(text, fontname=BOLD_FONT, fontsize=16)
        self.page.insert_text(((PAGE_W - w) / 2, TOP + 16), text, fontname=BOLD_FONT, fontsize=16)
        self.top = self.y = TOP + 50

    def heading(self, text: str, style: str = "bold") -> None:
        """Draw a heading. Styles:
        bold      - bold 11 pt (default)
        smallcaps - not bold, small caps: capitals 12/9.6 pt for sections, 10/8 pt for subsections
                    (ICLR style, like VGG and ViT); the expected text is in capitals
        numline   - like smallcaps, but the section number sits on its own line above
        italic    - numbered subsection in italics at body size
        """
        self.y += 6
        self.advance(LEADING * 3)
        base = self.y + HEAD_SIZE
        if style == "bold":
            self.page.insert_text((self.x0, base), text, fontname=BOLD_FONT, fontsize=HEAD_SIZE)
            expected = text
        elif style == "italic":
            self.page.insert_text((self.x0, base), text, fontname="tiit", fontsize=BODY_SIZE)
            expected = text
        else:
            parts = text.split(" ", 1)
            number, title = (parts[0], parts[1]) if parts[0][0].isdigit() and len(parts) > 1 else ("", text)
            big, small = (12.0, 9.6) if "." not in number else (10.0, 8.0)
            x = self.x0
            if number:
                if style == "numline":
                    self.page.insert_text((x, base), number, fontname=BODY_FONT, fontsize=big)
                    self.y += LEADING
                    base = self.y + HEAD_SIZE
                else:
                    self.page.insert_text((x, base), number, fontname=BODY_FONT, fontsize=big)
                    x += pymupdf.get_text_length(number + "  ", fontname=BODY_FONT, fontsize=big)
            for w, word in enumerate(title.split()):
                if w:
                    x += pymupdf.get_text_length(" ", fontname=BODY_FONT, fontsize=big)
                first, rest = word[0].upper(), word[1:].upper()
                self.page.insert_text((x, base), first, fontname=BODY_FONT, fontsize=big)
                x += pymupdf.get_text_length(first, fontname=BODY_FONT, fontsize=big)
                if rest:
                    self.page.insert_text((x, base), rest, fontname=BODY_FONT, fontsize=small)
                    x += pymupdf.get_text_length(rest, fontname=BODY_FONT, fontsize=small)
            expected = (number + " " if number else "") + title.upper()
        self.y += LEADING + 4
        self.key.headings.append(expected)
        return expected

    def runin(self, label: str, heading: str, text: str) -> None:
        """Bold label at the start of a paragraph; the rest in normal text, wrapped."""
        self.advance(LEADING)
        x = self.x0
        self.page.insert_text((x, self.y + BODY_SIZE), label, fontname=BOLD_FONT, fontsize=BODY_SIZE)
        x += pymupdf.get_text_length(label + " ", fontname=BOLD_FONT, fontsize=BODY_SIZE)
        words = text.split()
        line: list[str] = []
        first_line = True
        start_page = self.doc.page_count
        while words:
            avail = self.x0 + self.width - (x if first_line else self.x0)
            if pymupdf.get_text_length(" ".join(line + [words[0]]), fontname=BODY_FONT,
                                       fontsize=BODY_SIZE) <= avail:
                line.append(words.pop(0))
                continue
            self.page.insert_text((x if first_line else self.x0, self.y + BODY_SIZE), " ".join(line),
                                  fontname=BODY_FONT, fontsize=BODY_SIZE)
            self.y += LEADING
            self.advance(LEADING)
            first_line, line = False, []
        if line:
            self.page.insert_text((x if first_line else self.x0, self.y + BODY_SIZE), " ".join(line),
                                  fontname=BODY_FONT, fontsize=BODY_SIZE)
            self.y += LEADING
        self.key.headings.append(heading)
        self.key.paragraphs.append(KeyParagraph(heading, text, start_page))

    def wrapped_title(self, text: str) -> None:
        """A long bold title in heading size, wrapped over as many lines as needed."""
        self.y += 6
        self.advance(LEADING * 4)
        words, line = text.split(), []
        while words:
            if pymupdf.get_text_length(" ".join(line + [words[0]]), fontname=BOLD_FONT,
                                       fontsize=HEAD_SIZE) <= self.width or not line:
                line.append(words.pop(0))
                continue
            self.page.insert_text((self.x0, self.y + HEAD_SIZE), " ".join(line), fontname=BOLD_FONT,
                                  fontsize=HEAD_SIZE)
            self.y += HEAD_SIZE + 2
            line = []
        self.page.insert_text((self.x0, self.y + HEAD_SIZE), " ".join(line), fontname=BOLD_FONT,
                              fontsize=HEAD_SIZE)
        self.y += LEADING + 4
        self.key.headings.append(text)

    def paragraph(self, section: str, text: str) -> None:
        words = text.split()
        self.advance(LEADING)
        start_page = self.doc.page_count
        indent = 10.0
        line: list[str] = []
        i = 0

        def width_of(ws: list[str]) -> float:
            return pymupdf.get_text_length(" ".join(ws), fontname=BODY_FONT, fontsize=BODY_SIZE)

        def emit(ws: list[str], first: bool) -> None:
            self.advance(LEADING)
            x = self.x0 + (indent if first else 0)
            self.page.insert_text((x, self.y + BODY_SIZE), " ".join(ws), fontname=BODY_FONT, fontsize=BODY_SIZE)
            self.y += LEADING

        first = True
        pending = None
        while i < len(words) or pending:
            word = pending if pending else words[i]
            if not pending:
                i += 1
            pending = None
            # lines are wrapped to the narrowest column, so a line still fits after it moves to
            # another column or page (columns of unequal width)
            avail = min(b - a for a, b in self.cols) - (indent if first else 0)
            if width_of(line + [word]) <= avail:
                line.append(word)
                continue
            # try to hyphenate the word that does not fit
            split = None
            if word.rstrip(".") in BREAKS:
                parts = BREAKS[word.rstrip(".")]
                for k in range(len(parts) - 1, 0, -1):
                    left = "".join(parts[:k])
                    if width_of(line + [left + "-"]) <= avail and len(left) >= 2:
                        split = (left, word[len(left):], "plain")
                        break
            elif "-" in word:
                pieces = word.split("-")
                for k in range(len(pieces) - 1, 0, -1):
                    left = "-".join(pieces[:k])
                    if width_of(line + [left + "-"]) <= avail:
                        split = (left, word[len(left) + 1:], "compound")
                        break
            if split and line:
                left, right, kind = split
                emit(line + [left + "-"], first)
                first = False
                self.key.hyphen_breaks.append((left.split("-")[-1], right.split("-")[0].rstrip("."),
                                               word.rstrip(".") if kind == "plain" else word.rstrip(".")))
                line = []
                pending = right
                continue
            if not line:
                line = [word]
                continue
            emit(line, first)
            first = False
            line = []
            pending = word
        if line:
            emit(line, first)
        self.y += self.para_gap
        self.key.paragraphs.append(KeyParagraph(section, " ".join(words), start_page))


def make_paper(path: str | Path, *, seed: int = 1, columns: int = 2, sections: int = 5,
               paras_per_section: int = 3, header: str | None = "Proceedings of the Synthetic Testing Workshop 2026",
               footer_numbers: bool = True, stamp: str | None = "arXiv:2601.00001v1 [cs.CL] 1 Jan 2026",
               para_gap: float = 0.0, subsections: bool = True,
               unnumbered: list[str] | None = None, heading_style: str = "bold",
               sub_style: str | None = None, abstract_style: str = "heading",
               appendix_title: str | None = None, margins: tuple[float, float] | None = None,
               gutter: float | None = None, left_share: float = 0.5) -> PaperKey:
    rng = random.Random(seed)
    title = "A Synthetic Study of Reading Order in Test Documents"
    key = PaperKey(title=title, header=header or "")
    doc = pymupdf.open()
    lay = Layout(doc, key, columns, header, footer_numbers, stamp, para_gap, margins, gutter, left_share)
    lay.title(title)
    if abstract_style == "runin":
        # LNCS style: "Abstract." in bold at the start of the paragraph (like U-Net)
        text = make_text(rng, 4)
        lay.runin("Abstract.", "Abstract", text)
    else:
        head = lay.heading("Abstract", "bold" if heading_style == "bold" else "smallcaps")
        lay.paragraph(head, make_text(rng, 4))
    names = ["Introduction", "Related Work", "Method", "Experiments", "Discussion", "Conclusion",
             "Limitations", "Analysis"]
    for s in range(sections):
        head = lay.heading(f"{s + 1} {names[s % len(names)]}", heading_style)
        for _ in range(paras_per_section):
            lay.paragraph(head, make_text(rng, rng.randint(3, 6)))
        if subsections and s % 2 == 1:
            sub = lay.heading(f"{s + 1}.1 Details of Part {s + 1}", sub_style or heading_style)
            lay.paragraph(sub, make_text(rng, 4))
    if appendix_title:
        # a long bold appendix title that wraps over lines, like BERT's and RoBERTa's
        lay.wrapped_title(appendix_title)
        lay.paragraph(appendix_title, make_text(rng, 3))
    for name in unnumbered or []:  # e.g. an appendix section written with \section*
        head = lay.heading(name, "bold" if heading_style == "bold" else "smallcaps")
        lay.paragraph(head, make_text(rng, 4))
    lay.heading("References", "bold" if heading_style == "bold" else "smallcaps")
    refs = ("[1] A. Author and B. Writer. A paper about testing. In Proc. Synthetic Conf., 2025. "
            "[2] C. Person. Layer normalization. arXiv preprint arXiv:1607.06450, 2016.")
    lay.paragraph("References", refs)
    key.pages = doc.page_count
    doc.save(str(path))
    doc.close()
    return key


def make_banded_page(path: str | Path) -> list[str]:
    """One two-column page with a full-width line in the middle.

    Returns the lines in true reading order.
    """
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    w = (PAGE_W - 2 * MARGIN_X - GUTTER) / 2
    left_x, right_x = MARGIN_X, MARGIN_X + w + GUTTER
    order: list[str] = []

    def column_block(x: float, y: float, tag: str, n: int) -> float:
        for k in range(n):
            text = f"{tag} line {k + 1} of the block holds words"
            page.insert_text((x, y), text, fontname=BODY_FONT, fontsize=BODY_SIZE)
            order.append(text)
            y += LEADING
        return y

    column_block(left_x, 100, "Upper left", 8)
    column_block(right_x, 100, "Upper right", 8)
    wide = "Table 1: A wide caption that spans both columns of the page from the left edge to the right edge."
    page.insert_text((MARGIN_X, 220), wide, fontname=BODY_FONT, fontsize=BODY_SIZE)
    order.append(wide)
    column_block(left_x, 260, "Lower left", 8)
    column_block(right_x, 260, "Lower right", 8)
    doc.save(str(path))
    doc.close()
    return order


def make_scanned_pdf(path: str | Path, pages: int = 2, with_text_page: bool = False) -> None:
    """Pages that are only pictures of text (no text layer)."""
    src = pymupdf.open()
    sp = src.new_page(width=PAGE_W, height=PAGE_H)
    sp.insert_textbox(pymupdf.Rect(72, 72, 540, 700), make_text(random.Random(3), 30), fontname="tiro", fontsize=11)
    pix = sp.get_pixmap(dpi=60)
    src.close()
    doc = pymupdf.open()
    if with_text_page:
        tp = doc.new_page(width=PAGE_W, height=PAGE_H)
        tp.insert_textbox(pymupdf.Rect(72, 72, 540, 700), make_text(random.Random(4), 12), fontname="tiro",
                          fontsize=11)
    for _ in range(pages):
        page = doc.new_page(width=PAGE_W, height=PAGE_H)
        page.insert_image(page.rect, pixmap=pix)
    doc.save(str(path))
    doc.close()


def make_simple_pdf(path: str | Path, text: str = "Hello world. This is a test page.", pages: int = 1,
                    encrypt_user_pw: str | None = None, encrypt_owner_only: bool = False) -> None:
    doc = pymupdf.open()
    for _ in range(pages):
        page = doc.new_page(width=PAGE_W, height=PAGE_H)
        page.insert_textbox(pymupdf.Rect(72, 72, 540, 700), text, fontname="tiro", fontsize=11)
    if encrypt_user_pw:
        doc.save(str(path), encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw=encrypt_user_pw, owner_pw="owner-pw")
    elif encrypt_owner_only:
        doc.save(str(path), encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner-pw", user_pw="",
                 permissions=int(pymupdf.PDF_PERM_ACCESSIBILITY))
    else:
        doc.save(str(path))
    doc.close()


def make_blank_pdf(path: str | Path, pages: int = 2) -> None:
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page(width=PAGE_W, height=PAGE_H)
    doc.save(str(path))
    doc.close()


ZERO_PAGE_PDF = (b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
                 b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n"
                 b"trailer\n<< /Root 1 0 R >>\n%%EOF\n")


def make_story_paper(path: str | Path, *, seed: int = 7, sections: int = 5, columns: int = 2,
                     justify: bool = True) -> PaperKey:
    """Same kind of content, but laid out by MuPDF's own HTML engine (Story).

    This is a second, independent layout engine, so the reader is not only
    tested on layouts made by the factory above. Paragraphs are separated by
    space (no first-line indent) and text is justified.
    """
    rng = random.Random(seed)
    key = PaperKey(title="An Independent Layout Check")
    align = "justify" if justify else "left"
    html = [f'<h1 style="text-align:center">{key.title}</h1>', "<h2>Abstract</h2>"]
    t = make_text(rng, 4)
    key.headings.append("Abstract")
    key.paragraphs.append(KeyParagraph("Abstract", t, 0))
    html.append(f'<p style="text-align:{align}">{t}</p>')
    for s in range(1, sections + 1):
        h = f"{s} Section Number {s}"
        key.headings.append(h)
        html.append(f"<h2>{h}</h2>")
        for _ in range(3):
            t = make_text(rng, rng.randint(3, 6))
            key.paragraphs.append(KeyParagraph(h, t, 0))
            html.append(f'<p style="text-align:{align}">{t}</p>')
    css = "h2{font-size:12px;font-weight:bold} p{font-size:10px;margin-bottom:6px} body{font-family:serif}"
    story = pymupdf.Story("".join(html), user_css=css)
    writer = pymupdf.DocumentWriter(str(path))
    if columns == 2:
        rects = [pymupdf.Rect(54, 72, 297, 720), pymupdf.Rect(315, 72, 558, 720)]
    else:
        rects = [pymupdf.Rect(72, 72, 540, 720)]
    more, i, dev = 1, 0, None
    while more:
        if i % len(rects) == 0:
            dev = writer.begin_page(pymupdf.Rect(0, 0, PAGE_W, PAGE_H))
        more, _ = story.place(rects[i % len(rects)])
        story.draw(dev)
        if i % len(rects) == len(rects) - 1 or not more:
            writer.end_page()
        i += 1
    writer.close()
    with pymupdf.open(str(path)) as doc:
        key.pages = doc.page_count
    return key


def make_lines_pdf(path: str | Path, lines: list[str]) -> None:
    """One column of lines placed exactly as given (one paragraph, no wrapping)."""
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    y = TOP + BODY_SIZE
    for text in lines:
        page.insert_text((MARGIN_X, y), text, fontname=BODY_FONT, fontsize=BODY_SIZE)
        y += LEADING
    doc.save(str(path))
    doc.close()


def make_glue_page(path: str | Path) -> dict:
    """Two-column page like XGBoost p.6: a left-column heading ("4.2" + title) sits at almost the
    same height as a right-column body line, and the right column has many indented equation
    pieces (so its left edge is shared by few lines). Returns what the reader must produce."""
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    lx, rx = 54, 317
    body = "the data are split into blocks and each block holds"
    y = 80
    for k in range(30):                                     # left column, justified-looking body
        page.insert_text((lx, y), f"{body} {k:02d}", fontname=BODY_FONT, fontsize=9)
        y += 11
    hy = 80 + 11 * 30 + 8
    page.insert_text((lx, hy), "4.2", fontname=BOLD_FONT, fontsize=11)
    page.insert_text((lx + 27, hy), "Cache-aware Access", fontname=BOLD_FONT, fontsize=11)
    y = hy + 16
    for k in range(8):
        page.insert_text((lx, y), f"{body} {k + 50}", fontname=BODY_FONT, fontsize=9)
        y += 11
    # right column: a sentence that crosses the heading's height, plus equation pieces
    right = []
    y = 80
    for k in range(40):
        if k % 3 == 1:                                     # an indented equation piece
            page.insert_text((rx + 40 + (k % 5) * 9, y), f"x{k} = w{k} + b{k}  ({k})", fontname=BODY_FONT, fontsize=9)
        else:
            text = f"line {k} is a part of the right column sentence that goes"
            page.insert_text((rx, y), text, fontname=BODY_FONT, fontsize=9)
            right.append(text)
        if abs(y - hy) < 6:
            crossing = text if k % 3 != 1 else None
        y += 11
    doc.save(str(path))
    doc.close()
    return {"heading": "4.2 Cache-aware Access", "right_lines": right}


def make_labelled_figure_page(path: str | Path, n_labels: int = 150, rows: int = 20,
                              extra_one_column_page: bool = False) -> dict:
    """Two-column page like Mask R-CNN p.5: a full-width figure at the top holds many tiny labels
    (scattered over the whole width, some across the middle), a full-width caption under it,
    then two columns of body text whose rows sit side by side. Returns the column lines in
    their true order. With `extra_one_column_page`, a plain one-column page follows."""
    rng = random.Random(5)
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    for k in range(n_labels):                       # tiny labels all over the figure area
        x = rng.uniform(MARGIN_X, PAGE_W - MARGIN_X - 40)
        y = rng.uniform(TOP + 5, TOP + 200)
        page.insert_text((x, y), f"person{k % 10}.9{k % 7}", fontname=BODY_FONT, fontsize=1.9)
    cap = ("Figure 5. More results of the method on the test images, using a deep network and "
           "running at five frames per second, with every mask shown in colour.")
    page.insert_text((MARGIN_X, TOP + 222), cap, fontname=BODY_FONT, fontsize=9)
    col_w = (PAGE_W - 2 * MARGIN_X - GUTTER) / 2
    lx, rx = MARGIN_X, MARGIN_X + col_w + GUTTER
    left, right = [], []
    y0 = TOP + 250
    for k in range(rows):
        lt = f"{k:02d} left line tells the story of the first column {k:02d}"
        rt = f"{k:02d} right line carries on the second column {k:02d}"
        page.insert_text((lx, y0 + k * LEADING), lt, fontname=BODY_FONT, fontsize=BODY_SIZE)
        page.insert_text((rx, y0 + k * LEADING), rt, fontname=BODY_FONT, fontsize=BODY_SIZE)
        left.append(lt)
        right.append(rt)
    if extra_one_column_page:
        p2 = doc.new_page(width=PAGE_W, height=PAGE_H)
        for k in range(20):
            p2.insert_text((MARGIN_X, TOP + k * LEADING),
                           f"one column line {k:02d} runs across the whole page from the left margin to the right side",
                           fontname=BODY_FONT, fontsize=BODY_SIZE)
    doc.save(str(path))
    doc.close()
    return {"left": left, "right": right, "caption": cap}
