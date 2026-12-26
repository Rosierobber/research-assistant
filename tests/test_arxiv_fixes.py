"""Cases from the first arXiv run (on commit e5de1c1), rebuilt as synthetic PDFs.

The words below appear only in these test PDFs. The reader has no word list:
it decides from other words in the same document.
"""
from pdf_factory import make_lines_pdf, make_paper
from eval.score import arxiv_mentions, own_stamp_count
from research_assistant.pdf_reader import read_pdf


# ---- 1. stamp check must not count citations -------------------------------------

def test_stamp_check_counts_only_the_papers_own_stamp():
    stamp = "arXiv:1706.03762v7 [cs.CL] 2 Aug 2023"
    citation = "Jimmy Lei Ba et al. Layer normalization. arXiv preprint arXiv:1607.06450, 2016."
    assert own_stamp_count([citation], "1706.03762") == 0
    assert own_stamp_count([f"Some text {stamp} more text"], "1706.03762") == 1
    assert own_stamp_count([stamp], "1810.04805") == 0       # another paper's id is not this stamp
    assert arxiv_mentions([citation, stamp]) == 2              # old check counted both


def test_reader_removes_stamp_but_keeps_arxiv_citations(tmp_path):
    pdf = tmp_path / "paper.pdf"
    make_paper(pdf, seed=3)                                    # stamp arXiv:2601.00001v1 on page 1
    r = read_pdf(pdf)
    texts = [c.text for c in r.chunks]
    assert own_stamp_count(texts, "2601.00001") == 0
    refs = [c for c in r.chunks if c.section == "References"][0]
    assert "arXiv preprint arXiv:1607.06450, 2016." in refs.text


# ---- 2. hyphen repair ------------------------------------------------------------

CONTEXT = [
    "We align the positions to steps, and aligning them helps. The source and the target",
    "are short. The left side and the right side matter. Results on PASCAL VOC are shown.",
    "The learned representations are good, and we understand the model. Each sequence is long.",
]


def _read_lines(tmp_path, body):
    pdf = tmp_path / "lines.pdf"
    make_lines_pdf(pdf, CONTEXT + body)
    r = read_pdf(pdf)
    assert r.status == "ok"
    return r.text


def test_compound_kept_when_joined_word_unknown(tmp_path):
    text = _read_lines(tmp_path, [
        "Models use sequence-",
        "aligned recurrence and each source-",
        "target pair is scored with only the right-",
        "side context in the model.",
    ])
    assert "sequence-aligned" in text and "sequencealigned" not in text
    assert "source-target" in text and "sourcetarget" not in text
    assert "right-side" in text and "rightside" not in text


def test_capital_word_joined_when_seen_whole(tmp_path):
    text = _read_lines(tmp_path, ["We test on PAS-", "CAL and on ResNet-", "50 as well."])
    assert "PASCAL and" in text and "PAS-CAL" not in text
    assert "ResNet-50" in text                                  # not seen as one word: kept


def test_ordinary_breaks_still_joined(tmp_path):
    text = _read_lines(tmp_path, [
        "The represen-",                                        # whole word seen elsewhere
        "tations improve and under-",                           # 'understand' seen: a form of it
        "standing grows while the convolu-",                    # unknown halves: default join
        "tional layer and state-of-",                           # compound: kept
        "the-art results stay.",
    ])
    assert "representations improve" in text
    assert "understanding grows" in text
    assert "convolutional layer" in text
    assert "state-of-the-art" in text


# ---- 3. unnumbered heading in section style ---------------------------------------

def test_unnumbered_appendix_heading_found(tmp_path):
    pdf = tmp_path / "paper.pdf"
    key = make_paper(pdf, seed=9, unnumbered=["Attention Visualizations"])
    r = read_pdf(pdf)
    assert [h.text for h in r.headings] == key.headings
    assert any(c.section == "Attention Visualizations" for c in r.chunks)


def test_bold_body_size_line_is_not_a_heading(tmp_path):
    import pymupdf
    pdf = tmp_path / "bold.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "1 Introduction", fontname="tibo", fontsize=11)
    page.insert_text((72, 120), "Normal text of the introduction goes here and continues.", fontname="tiro",
                     fontsize=10)
    page.insert_text((72, 140), "Important Note Here", fontname="tibo", fontsize=10)   # body size, bold
    page.insert_text((72, 160), "More normal text follows after the bold words.", fontname="tiro", fontsize=10)
    doc.save(str(pdf))
    r = read_pdf(pdf)
    assert [h.text for h in r.headings] == ["1 Introduction"]
