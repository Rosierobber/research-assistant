"""Cases from review round 5: the PDF's own text order, real gutters and the layout safety net.

The real-paper numbers are in PROGRESS.md; these tests keep each fix from coming back.
"""
import pymupdf
import pytest

from pdf_factory import BODY_FONT, MARGIN_X, PAGE_H, PAGE_W, TOP, make_labelled_figure_page, make_paper
from eval.score import mixed_column_count, order_scores, page_gap
from research_assistant.ingest import ingest_file
from research_assistant.pdf_reader import find_gutter, read_pdf, Line
from research_assistant.store import Store
from research_assistant.textmatch import compact


def _paragraphs(r):
    return [(p.text, p.page, p.page_end) for c in r.chunks for p in c.paragraphs]


# ---- 1. gutters that are not at page width / 2 --------------------------------------------

GEOMETRIES = {
    # Grad-CAM: gap at x 282-297 on a 595 pt page, so the page middle (297.6) is at its edge
    "off_centre": dict(margins=(42.0, 58.0), gutter=15.0, left_share=0.5),
    "narrow_gutter": dict(margins=(54.0, 54.0), gutter=6.0),
    "unequal_margins": dict(margins=(90.0, 36.0), gutter=14.0),
    "unequal_columns": dict(margins=(54.0, 54.0), gutter=12.0, left_share=0.42),
}


@pytest.mark.parametrize("name", sorted(GEOMETRIES))
def test_two_columns_with_an_off_centre_or_narrow_gutter(tmp_path, name):
    pdf = tmp_path / f"{name}.pdf"
    key = make_paper(pdf, seed=7, columns=2, sections=5, **GEOMETRIES[name])
    r = read_pdf(pdf)
    assert all(p.columns == 2 for p in r.pages if p.chars > 500)   # a last page of 2 lines is not
    got = {p.text for c in r.chunks for p in c.paragraphs}
    assert all(p.text in got for p in key.paragraphs)          # every paragraph whole
    assert [h for h in key.headings if h in [x.text for x in r.headings]] == key.headings
    order = order_scores([p.text for p in key.paragraphs], r.text)
    assert order["adjacent_order"].found == order["adjacent_order"].total
    mixed = mixed_column_count(str(pdf), [(h.text, h.page, h.page) for h in r.headings], _paragraphs(r))
    assert mixed["count"] == 0
    full = [p.page for p in r.pages if p.chars > 500]
    assert mixed["pages_checked"] == full                         # every two-column page checked
    assert not r.layout_uncertain_pages


def test_gutter_is_found_where_the_gap_is():
    def line(x0, x1, y, size=10.0):
        return Line("text " * 8, x0, y, x1, y + 10, size=size, bold=False, page=1, block=0)
    # left column 42-282, right column 297-537 on a 595 pt page
    lines = [line(42, 282, 80 + 12 * k) for k in range(30)] + [line(297, 537, 80 + 12 * k) for k in range(30)]
    found = find_gutter(lines, 595.3, 10.0)
    assert found.gutter is not None
    g0, g1 = found.gutter
    assert 281 <= g0 <= 283 and 296 <= g1 <= 298                  # the real gap, not 297.6 +/- a margin
    one_col = [line(42, 537, 80 + 12 * k) for k in range(40)]
    assert find_gutter(one_col, 595.3, 10.0).gutter is None
    boxes = [((l.x0, l.y0, l.x1, l.y1), l.size) for l in lines]
    assert page_gap(boxes, 595.3, 10.0) is not None                # the check finds it on its own


def test_never_join_across_the_gutter(tmp_path):
    """Rows of the two columns at the same height, with a narrow gap, drawn left piece then
    right piece on each row (the order a row-by-row PDF writer uses)."""
    pdf = tmp_path / "rows.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595.3, height=PAGE_H)
    for k in range(30):
        page.insert_text((42, TOP + 12 * k), f"{k:02d} left column words keep running on to here",
                         fontname=BODY_FONT, fontsize=10)
        page.insert_text((289, TOP + 12 * k), f"{k:02d} right column words carry on here too",
                         fontname=BODY_FONT, fontsize=10)
    doc.save(str(pdf))
    doc.close()
    r = read_pdf(pdf)
    text = compact(r.text)
    left = [text.find(compact(f"{k:02d} left column words keep running on to here")) for k in range(30)]
    right = [text.find(compact(f"{k:02d} right column words carry on here too")) for k in range(30)]
    assert all(p >= 0 for p in left + right) and max(left) < min(right)
    # the PDF's own order is row by row here, so the layout order was used, and the page is flagged
    assert r.pages[0].reading_order == "geometry" and r.pages[0].layout_uncertain


# ---- 2. the PDF's own order first --------------------------------------------------------

def test_native_order_is_used_when_it_is_sound(tmp_path):
    pdf = tmp_path / "paper.pdf"
    make_paper(pdf, seed=3, columns=2, sections=4)
    r = read_pdf(pdf)
    assert all(p.reading_order == "native" and not p.layout_uncertain for p in r.pages)


def test_page_drawn_bottom_up_falls_back_to_layout_and_is_flagged(tmp_path):
    pdf = tmp_path / "bottom_up.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    lines = [f"line {k:02d} of a one column page written from the bottom of the page upwards"
             for k in range(30)]
    for k in reversed(range(30)):                 # drawn last line first
        page.insert_text((MARGIN_X, TOP + 12 * k), lines[k], fontname=BODY_FONT, fontsize=10)
    doc.save(str(pdf))
    doc.close()
    r = read_pdf(pdf)
    text = compact(r.text)
    pos = [text.find(compact(t)) for t in lines]
    assert pos == sorted(pos)
    assert r.pages[0].reading_order == "geometry" and r.pages[0].layout_uncertain


# ---- 3. the safety net reaches the database and the user --------------------------------

def test_layout_uncertain_is_stored_and_warned(tmp_path):
    pdf = tmp_path / "labels.pdf"
    make_labelled_figure_page(pdf)                # drawn row by row: the native order is wrong
    with Store(tmp_path / "lib.db") as store:
        report = ingest_file(store, pdf, {})
        assert report.layout_uncertain_pages == [1]
        assert "Layout uncertain on page(s) [1]" in report.message
        rows = store.uncertain_pages(report.doc_id)
        assert [row["page"] for row in rows] == [1]
        assert rows[0]["reading_order"] == "geometry" and rows[0]["layout_note"]
