"""Cases from review round 4 (Mask R-CNN and LoRA on commit a630117), rebuilt as synthetic PDFs.

The real-paper numbers are in PROGRESS.md; these tests keep each fix from coming back.
"""
import pymupdf
import pytest

from pdf_factory import BODY_FONT, BOLD_FONT, MARGIN_X, PAGE_H, PAGE_W, TOP, make_labelled_figure_page
from eval.latex_key import build_key
from eval.score import _norm_heading, mixed_column_count, page_scores
from research_assistant.pdf_reader import GutterFind, document_layout, read_pdf
from research_assistant.textmatch import compact


def _paragraphs(r):
    return [(p.text, p.page, p.page_end) for c in r.chunks for p in c.paragraphs]


# ---- 1. a full-width figure full of tiny labels must not hide the columns -------------------

@pytest.mark.parametrize("n_labels", [60, 150, 300])
def test_columns_found_under_a_figure_with_many_tiny_labels(tmp_path, n_labels):
    pdf = tmp_path / "labels.pdf"
    want = make_labelled_figure_page(pdf, n_labels=n_labels, extra_one_column_page=True)
    r = read_pdf(pdf)
    assert r.pages[0].columns == 2 and r.pages[1].columns == 1
    text = compact(r.text)
    left = [text.find(compact(t)) for t in want["left"]]
    right = [text.find(compact(t)) for t in want["right"]]
    assert all(p >= 0 for p in left + right)                  # every column line is whole
    assert left == sorted(left) and right == sorted(right)    # each column in order
    assert max(left) < min(right)                             # the whole left column first
    mixed = mixed_column_count(str(pdf), [(h.text, h.page, h.page) for h in r.headings], _paragraphs(r))
    assert mixed["count"] == 0
    assert mixed["pages_checked"] == [1]
    assert [p for p, _ in mixed["pages_skipped"]] == [2]      # skipped pages are listed ...
    assert "one column" in mixed["pages_skipped"][0][1]       # ... with the reason


def test_column_check_fails_on_interleaved_columns(tmp_path):
    """What the a630117 reader did on Mask R-CNN p.5: left and right lines taken row by row."""
    pdf = tmp_path / "labels.pdf"
    want = make_labelled_figure_page(pdf)
    interleaved = " ".join(f"{a} {b}" for a, b in zip(want["left"], want["right"]))
    mixed = mixed_column_count(str(pdf), [], [(interleaved, 1, 1)])
    assert mixed["count"] >= len(want["left"]) - 1
    assert mixed["pages_checked"] == [1]


def test_column_check_does_not_blame_captions_that_start_alike(tmp_path):
    """Mask R-CNN p.10: Tables 8 and 9 sit side by side and their captions use the same words,
    so the end of a left caption line followed by the start of the right one also occurs inside
    a correctly read caption. Such pairs cannot tell anything; they are counted as ambiguous."""
    pdf = tmp_path / "captions.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    lx, rx = MARGIN_X, PAGE_W / 2 + 9
    same = ["Table 8. Enhanced detection results of the model on the",
            "validation set. Each row adds an extra component to the"]
    left_cap = same + ["row above it. We write ResNeXt as X for brevity here."]
    right_cap = [same[0].replace("8", "9").replace("detection", "keypoint"), same[1],
                 "row above it. Here we use only keypoint labels and no masks."]
    y = TOP
    for a, b in zip(left_cap, right_cap):
        page.insert_text((lx, y + 11), a, fontname=BODY_FONT, fontsize=9)   # one line lower,
        page.insert_text((rx, y), b, fontname=BODY_FONT, fontsize=9)        # as on that page
        y += 11
    y += 11
    y += 14
    for k in range(12):
        page.insert_text((lx, y), f"left body line {k:02d} of the first column goes on here",
                         fontname=BODY_FONT, fontsize=10)
        page.insert_text((rx, y), f"right body line {k:02d} of the second column goes on",
                         fontname=BODY_FONT, fontsize=10)
        y += 12
    doc.save(str(pdf))
    doc.close()
    r = read_pdf(pdf)
    paras = _paragraphs(r)
    assert any(compact(" ".join(left_cap)) in compact(t) for t, _, _ in paras)
    assert any(compact(" ".join(right_cap)) in compact(t) for t, _, _ in paras)
    mixed = mixed_column_count(str(pdf), [], paras)
    assert mixed["count"] == 0 and mixed["pairs_ambiguous"] >= 1


# ---- 2. the paper's other pages are evidence ----------------------------------------------

def test_thin_page_follows_the_papers_layout(tmp_path):
    clear_two = GutterFind((290.0, 305.0), left=20, right=20, across=2)
    clear_one = GutterFind(None, full_lines=40)
    thin = GutterFind((290.0, 305.0), left=2, right=2, across=1)
    assert document_layout([clear_two] * 5 + [thin]) == "two"
    assert document_layout([clear_one] * 5 + [thin]) == "one"
    # a real paper: three clear two-column pages, then a last page with only 3 short rows per column
    pdf = tmp_path / "thin.pdf"
    doc = pymupdf.open()
    lx, rx = MARGIN_X, PAGE_W / 2 + 9
    for n in (30, 30, 30, 3):
        page = doc.new_page(width=PAGE_W, height=PAGE_H)
        for k in range(n):
            page.insert_text((lx, TOP + 12 * k), f"left text line {k:02d} of this page runs to the gap",
                             fontname=BODY_FONT, fontsize=10)
        for k in range(n):
            page.insert_text((rx, TOP + 12 * k), f"right text line {k:02d} of this page also runs on",
                             fontname=BODY_FONT, fontsize=10)
    doc.save(str(pdf))
    doc.close()
    r = read_pdf(pdf)
    assert [p.columns for p in r.pages] == [2, 2, 2, 2]


# ---- 3. unnumbered headings ---------------------------------------------------------------

def _heading_paper(tmp_path, extra):
    """Numbered sections and subsections, then `extra`: (text, size, bold, space_before,
    space_after) lines, each followed by two body lines."""
    pdf = tmp_path / "heads.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    body = "Body text of this part goes on for a while with ordinary words in it and more."
    y = TOP

    def body_lines(n=2):
        nonlocal y
        for _ in range(n):
            page.insert_text((MARGIN_X, y), body, fontname=BODY_FONT, fontsize=10)
            y += 12

    for head, size in [("1 Introduction", 12), ("2 Method", 12), ("2.1 Setup", 11), ("2.2 Data", 11)]:
        y += 8
        page.insert_text((MARGIN_X, y), head, fontname=BOLD_FONT, fontsize=size)
        y += 16
        body_lines()
    for text, size, bold, before, after in extra:
        y += before
        page.insert_text((MARGIN_X, y), text, fontname=BOLD_FONT if bold else BODY_FONT, fontsize=size)
        y += 12 + after
        body_lines()
    doc.save(str(pdf))
    doc.close()
    return read_pdf(pdf)


def test_unnumbered_heading_in_the_subsection_style(tmp_path):
    # Mask R-CNN's appendix: \subsection*{Keypoint Detection} looks like "4.1. Main Results"
    r = _heading_paper(tmp_path, [("Keypoint Detection", 11, True, 8, 4)])
    got = {h.text: h.level for h in r.headings}
    assert got.get("Keypoint Detection") == 2


def test_body_size_bold_subsubsection_star_is_a_heading(tmp_path):
    # \subsubsection*{Training Details}: bold, body size, alone, with space above and below
    r = _heading_paper(tmp_path, [("Training Details", 10, True, 10, 5)])
    assert "Training Details" in [h.text for h in r.headings]


def test_bold_label_without_space_after_stays_text(tmp_path):
    # ResNet's appendix: \vspace{.5em}\noindent\textbf{PASCAL VOC} and a blank line. It looks
    # set apart above, but LaTeX puts no space after it, and it is not a section in the source.
    r = _heading_paper(tmp_path, [("PASCAL VOC", 10, True, 6, 0)])
    assert "PASCAL VOC" not in [h.text for h in r.headings]
    assert "PASCAL VOC" in r.text


# ---- 4. the answer key and the scorers ----------------------------------------------------

def test_key_keeps_acknowledgements_when_paragraph_is_redefined(tmp_path):
    (tmp_path / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\makeatletter\\renewcommand\\paragraph{\\@startsection{paragraph}{4}{\\z@}{1ex}{-1em}{\\bf}}\\makeatother\n"
        "\\begin{document}\n\\begin{abstract}A short abstract.\\end{abstract}\n"
        "\\footnotetext{Compared to version one, this draft has more results.}\n"
        "\\section{Introduction}\nSome words of the introduction go here.\n"
        "\\paragraph{Acknowledgements:} We thank the people who helped.\n"
        "\\end{document}\n", encoding="utf-8")
    key = build_key(tmp_path)
    assert key.headings == ["Abstract", "Introduction", "Acknowledgements"]
    # a footnote prints at the bottom of the page, not where it is written in the source
    assert not any("Compared to version one" in p for p in key.paragraphs)


def test_heading_score_keeps_digits():
    # LoRA: "D.3 GPT-2" and "D.4 GPT-3" are two headings, not one "gpt"
    assert _norm_heading("D.3 GPT-2") != _norm_heading("D.4 GPT-3")
    assert _norm_heading("4.1. Main Results") == "main results"


def test_page_score_does_not_blame_labels_read_in_another_order(tmp_path):
    """Figure labels read row by row can come out in another order than PyMuPDF's raw text; if
    every probe word is on the stored page, the probe cannot settle the page either way."""
    pdf = tmp_path / "pages.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page(width=PAGE_W, height=PAGE_H)
    for k, w in enumerate(["handbag", "person", "traffic", "bicycle", "umbrella", "giraffe"]):
        p1.insert_text((MARGIN_X + 80 * k, TOP + (k % 2) * 30), w, fontname=BODY_FONT, fontsize=6)
    p2 = doc.new_page(width=PAGE_W, height=PAGE_H)
    p2.insert_text((MARGIN_X, TOP), "handbag person bicycle traffic giraffe umbrella",
                   fontname=BODY_FONT, fontsize=10)
    doc.save(str(pdf))
    doc.close()
    res = page_scores(str(pdf), [("handbag person bicycle traffic giraffe umbrella", 1)])
    assert res["wrong"] == [] and res["unsettled"] == 1
    res = page_scores(str(pdf), [("handbag person bicycle traffic giraffe umbrella", 2)])
    assert res["wrong"] == [] and str(res["accuracy"]).startswith("1/1")
