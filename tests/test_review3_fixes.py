"""Cases from review round 3 (11-paper arXiv run on commit c057d8b), rebuilt as synthetic PDFs.

The real-paper numbers are in PROGRESS.md; these tests keep each fix from coming back.
"""
import pymupdf
import pytest

from pdf_factory import BODY_FONT, BOLD_FONT, make_glue_page, make_lines_pdf
from eval.latex_key import build_key
from eval.score import mixed_column_count
from research_assistant.pdf_reader import number_fits, read_pdf, word_list_available
from research_assistant.textmatch import compact

needs_wordlist = pytest.mark.skipif(not word_list_available(), reason="wordfreq not installed")


# ---- 1. never join across the column gap ------------------------------------------------

def test_heading_beside_right_column_line_stays_clean(tmp_path):
    pdf = tmp_path / "glue.pdf"
    want = make_glue_page(pdf)
    r = read_pdf(pdf)
    assert r.pages[0].columns == 2
    assert want["heading"] in [h.text for h in r.headings]
    text = compact(r.text)
    positions = [text.find(compact(line)) for line in want["right_lines"]]
    assert all(p >= 0 for p in positions)                 # every right-column line is complete
    assert positions == sorted(positions)                 # and in order
    mixed = mixed_column_count(str(pdf), [(h.text, h.page, h.page) for h in r.headings],
                               [(p.text, p.page, p.page_end) for c in r.chunks for p in c.paragraphs])
    assert mixed["count"] == 0 and mixed["pairs_checked"] > 0


def test_mixed_column_check_catches_glued_text(tmp_path):
    pdf = tmp_path / "glue.pdf"
    make_glue_page(pdf)
    doc = pymupdf.open(str(pdf))
    lines = [(l["bbox"], "".join(s["text"] for s in l["spans"])) for b in doc[0].get_text("dict")["blocks"]
             for l in b.get("lines", [])]
    doc.close()
    # glue a left-column line to the right-column line on the same row, as the old reader did
    lb, lt = [(bb, t) for bb, t in lines if bb[2] < 306 and bb[0] < 60][5]
    rt = [t for bb, t in lines if bb[0] > 306 and abs(bb[1] - lb[1]) < 3][0]
    m = mixed_column_count(str(pdf), [], [(lt + " " + rt, 1, 1)])
    assert m["count"] == 1


# ---- 2. headings with a number after the section number, or a full stop -------------------

def _two_level_paper(tmp_path, odd_titles):
    pdf = tmp_path / "climb.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    y = 80
    filler = "Body text of this part goes on for a while with ordinary words in it."
    for head in ["1 Introduction", "1.1 Scope of Work", "2 Framework"] + odd_titles + ["2.4 Final Notes"]:
        size = 12 if "." not in head.split()[0] else 10
        page.insert_text((72, y), head, fontname=BOLD_FONT, fontsize=size)
        y += 18
        for _ in range(2):
            page.insert_text((72, y), filler, fontname=BODY_FONT, fontsize=10)
            y += 12
        y += 8
    doc.save(str(pdf))
    return read_pdf(pdf)


def test_title_starting_with_a_number_and_title_with_full_stop(tmp_path):
    odd = ["2.1 73 Reference Imbalanced Datasets", "2.2 Pairwise comparisons between all methods.",
           "2.3 29 Class-imbalanced Learning Algorithms"]
    r = _two_level_paper(tmp_path, odd)
    got = [h.text for h in r.headings]
    for h in odd:
        assert h in got


# ---- 3. false headings: list items and figure text -----------------------------------------

def test_number_sequence():
    assert number_fits("1", None) and number_fits("4.2", None) and number_fits("2", (1,)) and number_fits("2.1", (2,))
    assert number_fits("3", (2, 4)) and number_fits("A", (6,)) and number_fits("C.2", ("C", 1))
    assert number_fits("3.3", (3,))                       # earlier children missed
    assert not number_fits("1", ("C", 1))                 # "1. Question: ..." in appendix C.1
    assert not number_fits("1", (4, 2))                   # "1. All layers ..." in section 4.2
    assert not number_fits("16", (4, 1))                  # "16 Figure 8: ..." figure text


def test_bold_list_items_are_not_headings(tmp_path):
    pdf = tmp_path / "list.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 80), "1 Introduction", fontname=BOLD_FONT, fontsize=12)
    page.insert_text((72, 100), "Some text of the introduction comes first here.", fontname=BODY_FONT, fontsize=10)
    page.insert_text((72, 125), "2 Method", fontname=BOLD_FONT, fontsize=12)
    page.insert_text((72, 145), "Text of the method section is written here.", fontname=BODY_FONT, fontsize=10)
    page.insert_text((72, 165), "1. Question: Does the model really need such", fontname=BOLD_FONT, fontsize=10)
    page.insert_text((72, 177), "a large amount of training data to work?", fontname=BODY_FONT, fontsize=10)
    page.insert_text((72, 200), "16", fontname=BODY_FONT, fontsize=10)
    page.insert_text((72, 212), "Figure 8: Short range data dependency pattern.", fontname=BODY_FONT, fontsize=10)
    doc.save(str(pdf))
    r = read_pdf(pdf)
    assert [h.text for h in r.headings] == ["1 Introduction", "2 Method"]
    assert "Question: Does the model really need such a large amount" in r.text


def test_centered_bold_title_is_not_a_heading(tmp_path):
    pdf = tmp_path / "center.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 80), "1 Introduction", fontname=BOLD_FONT, fontsize=12)
    words = "body text of the introduction is here and it goes on across the whole width".split()
    line = ""
    while pymupdf.get_text_length(line, fontname=BODY_FONT, fontsize=10) < page.rect.width - 150:
        line += words[len(line.split()) % len(words)] + " "
    line = line.strip()                                     # a full-width (justified-looking) line
    for k in range(6):
        page.insert_text((72, 100 + 12 * k), line, fontname=BODY_FONT, fontsize=10)
    t = "Appendix for a Long Paper Title"
    w = pymupdf.get_text_length(t, fontname=BOLD_FONT, fontsize=12)
    page.insert_text(((page.rect.width - w) / 2, 200), t, fontname=BOLD_FONT, fontsize=12)
    page.insert_text((72, 225), "We organize the appendix into three parts.", fontname=BODY_FONT, fontsize=10)
    doc.save(str(pdf))
    r = read_pdf(pdf)
    assert [h.text for h in r.headings] == ["1 Introduction"]
    assert r.text.find(t) < r.text.find("We organize the appendix")


# ---- answer key ------------------------------------------------------------------------------

def test_key_drops_text_inside_a_discarding_macro(tmp_path):
    tex = (r"\documentclass{article}\newcommand{\eat}[1]{\ignorespaces}\begin{document}"
           "\n\\section{Intro}\n\\eat{This paragraph is never printed in the PDF at all, so it must not be "
           "in the key. \\\\{\\tt more}}\n\nThis paragraph is printed in the PDF and has more than twelve words.\n"
           r"\paragraph{Acknowledgements} We thank everyone who helped with this work very much indeed."
           "\n\\end{document}")
    (tmp_path / "main.tex").write_text(tex)
    key = build_key(tmp_path)
    assert not any("never printed" in p for p in key.paragraphs)
    assert any("is printed in the PDF" in p for p in key.paragraphs)
    assert key.headings == ["Intro", "Acknowledgements"]


def test_key_takes_headings_printed_by_the_class(tmp_path):
    (tmp_path / "my.cls").write_text(
        r"\def\appendix{\par\section*{APPENDIX}}\newcommand\printccs{\ifx\a\b\else\section*{CCS Concepts}\fi}"
        r"\NewEnviron{ack}{\section*{Acknowledgments and Disclosure of Funding}\BODY}")
    tex = (r"\documentclass{my}\begin{document}\section{Intro}" "\nEnough words in this paragraph to be kept "
           "by the key builder here.\n" r"\printccs\begin{ack}Thanks.\end{ack}\appendix\section{More}\end{document}")
    (tmp_path / "main.tex").write_text(tex)
    key = build_key(tmp_path)
    assert "Acknowledgments and Disclosure of Funding" in key.headings
    assert "APPENDIX" in key.headings
    assert "CCS Concepts" not in key.headings                 # printed only under a condition


# ---- page numbers ---------------------------------------------------------------------------

def test_a4_page_number_removed_section_number_kept(tmp_path):
    pdf = tmp_path / "a4.pdf"
    doc = pymupdf.open()
    for n in range(1, 4):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 90), str(n), fontname=BOLD_FONT, fontsize=12)          # section number
        page.insert_text((90, 90), f"Part {n} Title", fontname=BOLD_FONT, fontsize=12)
        page.insert_text((72, 110), f"Text on page {n} ends without a full stop and", fontname=BODY_FONT, fontsize=10)
        page.insert_text((294, 776), str(n), fontname=BODY_FONT, fontsize=10)        # page number at 92%
    doc.save(str(pdf))
    r = read_pdf(pdf)
    assert [h.text for h in r.headings] == ["1 Part 1 Title", "2 Part 2 Title", "3 Part 3 Title"]
    assert [t for _, t in r.removed_margin_lines] == ["1", "2", "3"]


# ---- hyphens ---------------------------------------------------------------------------------

@needs_wordlist
def test_real_words_joined(tmp_path):
    pdf = tmp_path / "h.pdf"
    make_lines_pdf(pdf, ["We are sum-", "ming the de-", "compressed values, a non-", "trivial task on RE-",
                         "ALNEWS data."])
    t = read_pdf(pdf).text
    assert "summing the decompressed values, a nontrivial task on REALNEWS data." in t
