"""Step 2 review round 1, point 4: headings with no section number (AAAI style, Double DQN 4/18)."""
import random

import pymupdf

from pdf_factory import make_text
from research_assistant.pdf_reader import read_pdf

W, H = 612, 792


def _paper(path, sections, single_bold_phrase=False):
    """Two pages, one column. Sections: (title, size, centred). No section numbers anywhere."""
    rng = random.Random(4)
    doc = pymupdf.open()
    page = doc.new_page(width=W, height=H)
    y = 90

    def text_block(page, y, n=4):
        txt = make_text(rng, n)
        r = pymupdf.Rect(72, y, 540, y + 140)
        page.insert_textbox(r, txt, fontname="tiro", fontsize=10)
        return y + 150

    def heading(page, y, title, size, centred):
        width = pymupdf.get_text_length(title, fontname="tibo", fontsize=size)
        x = (W - width) / 2 if centred else 72
        page.insert_text((x, y + size), title, fontname="tibo", fontsize=size)
        return y + size + 14

    y = heading(page, y, "A Study of Something Useful", 14.3, True)
    y = heading(page, y, "Ann Author and Bob Writer", 12, True)
    y = heading(page, y, "Abstract", 10, True)
    y = text_block(page, y, 3)
    for k, (title, size, centred) in enumerate(sections):
        if y > H - 220:
            page = doc.new_page(width=W, height=H)
            y = 72
        y = heading(page, y, title, size, centred)
        y = text_block(page, y)
        if single_bold_phrase and k == 0:
            y = heading(page, y, "An Emphasised Remark", 12, False)
            y = text_block(page, y, 2)
    doc.save(str(path))
    doc.close()


SECTIONS = [("Background", 12, True), ("Deep Q Networks", 10.9, False), ("Double Q-learning", 10.9, False),
            ("Empirical Results", 12, True), ("Results on Overoptimism", 10.9, False),
            ("Discussion", 12, True), ("References", 12, True)]


def test_unnumbered_headings_found_with_levels(tmp_path):
    pdf = tmp_path / "aaai.pdf"
    _paper(pdf, SECTIONS)
    res = read_pdf(pdf)
    got = [(h.title, h.level) for h in res.headings]
    assert got == [("Abstract", 1), ("Background", 1), ("Deep Q Networks", 2), ("Double Q-learning", 2),
                   ("Empirical Results", 1), ("Results on Overoptimism", 2), ("Discussion", 1),
                   ("References", 1)]
    # the title and author line (before the abstract) are not headings
    assert all(c.section != "A Study of Something Useful" for c in res.chunks)
    assert {c.section for c in res.chunks} >= {"Background", "Deep Q Networks", "Discussion"}


def test_unique_bold_line_without_a_shared_look_is_not_a_heading(tmp_path):
    # a bold 12 pt line on its own counts only because it shares the look of the named heading
    # "References"; a bold line in a look used once (and by no named heading) stays text
    pdf = tmp_path / "aaai2.pdf"
    _paper(pdf, [("Background", 13, True), ("Method", 13, True), ("Discussion", 13, True)],
           single_bold_phrase=True)
    titles = [h.title for h in read_pdf(pdf).headings]
    assert titles == ["Abstract", "Background", "Method", "Discussion"]
    assert "An Emphasised Remark" not in titles


def test_numbered_papers_do_not_use_the_new_rule(tmp_path):
    pdf = tmp_path / "numbered.pdf"
    _paper(pdf, [("1 Introduction", 12, False), ("Some Bold Phrase Here", 12, True), ("2 Method", 12, False),
                 ("Another Bold Phrase", 12, True)])
    titles = [h.title for h in read_pdf(pdf).headings]
    assert "Introduction" in titles and "Method" in titles
