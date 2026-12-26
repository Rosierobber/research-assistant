"""Cases from review round 2 (arXiv run on commit f16b7a1, 11 papers), rebuilt as synthetic PDFs.

No word or title is hard-coded in the reader: every case here is decided from the
document's own words, the offline word list (wordfreq) and the layout.
"""
import json

import pymupdf
import pytest

from pdf_factory import make_lines_pdf, make_paper
from eval.latex_key import build_key, expand_macros
from eval.score import order_scores
from research_assistant.ingest import ingest_file
from research_assistant.pdf_reader import read_pdf, word_list_available
from research_assistant.store import Store
from research_assistant.textmatch import compact, contains, find_all, same_text

needs_wordlist = pytest.mark.skipif(not word_list_available(), reason="wordfreq not installed")


def _paras(r):
    return [p.text for c in r.chunks if c.section != "Front matter" for p in c.paragraphs]


# ---- 1. headings that are not bold (VGG, ViT: ICLR small caps) ----------------------

@pytest.mark.parametrize("columns", [1, 2])
@pytest.mark.parametrize("style", ["smallcaps", "numline"])
def test_small_caps_headings_not_bold(tmp_path, columns, style):
    pdf = tmp_path / "iclr.pdf"
    key = make_paper(pdf, seed=2, columns=columns, sections=6, heading_style=style)
    r = read_pdf(pdf)
    assert [h.text for h in r.headings] == key.headings        # e.g. "1 INTRODUCTION", "2.1 DETAILS OF PART 2"
    assert _paras(r) == [p.text for p in key.paragraphs]
    assert sum(c.section == "Front matter" for c in r.chunks) == 1   # only the title page part


def test_small_caps_appendix_section_unnumbered(tmp_path):
    pdf = tmp_path / "iclr.pdf"
    key = make_paper(pdf, seed=3, heading_style="smallcaps", unnumbered=["Attention Visualizations"])
    r = read_pdf(pdf)
    assert [h.text for h in r.headings] == key.headings


def test_italic_numbered_subsections(tmp_path):
    pdf = tmp_path / "acm.pdf"
    key = make_paper(pdf, seed=4, sections=6, sub_style="italic")
    r = read_pdf(pdf)
    assert [h.text for h in r.headings] == key.headings
    assert _paras(r) == [p.text for p in key.paragraphs]


def test_small_text_in_caps_is_not_a_heading(tmp_path):
    pdf = tmp_path / "t.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "1 Introduction", fontname="tibo", fontsize=11)
    for k, t in enumerate(["Normal text of the introduction goes here and continues for a while.",
                           "More normal text in the same paragraph keeps going on."]):
        page.insert_text((72, 120 + 12 * k), t, fontname="tiro", fontsize=10)
    page.insert_text((72, 170), "2 VGG NETWORKS", fontname="tiro", fontsize=7)       # a table row
    page.insert_text((72, 190), "3 More words here. Plain numbered body line.", fontname="tiro", fontsize=10)
    doc.save(str(pdf))
    r = read_pdf(pdf)
    assert [h.text for h in r.headings] == ["1 Introduction"]


# ---- 2. other heading misses ------------------------------------------------------------

def test_run_in_abstract(tmp_path):
    pdf = tmp_path / "lncs.pdf"
    key = make_paper(pdf, seed=5, abstract_style="runin")
    r = read_pdf(pdf)
    assert r.headings[0].text == "Abstract"
    assert [h.text for h in r.headings] == key.headings
    assert _paras(r) == [p.text for p in key.paragraphs]     # "Abstract." is not left in the text


@pytest.mark.parametrize("columns", [1, 2])
def test_long_appendix_title_is_one_heading(tmp_path, columns):
    title = "Appendix for the Synthetic Study of Reading Order in Test Documents and Other Long Titles"
    pdf = tmp_path / "app.pdf"
    key = make_paper(pdf, seed=6, columns=columns, sections=6, appendix_title=title)
    r = read_pdf(pdf)
    assert [h.text for h in r.headings] == key.headings
    assert sum(h.text.startswith("Appendix") for h in r.headings) == 1


def test_answer_key_expands_latex_macros(tmp_path):
    tex = (r"\documentclass{article}\newcommand{\climb}{CLIMB\xspace}\def\sys{XGBoost}"
           r"\begin{document}\section{The \climb{} Benchmark}"
           "\nThe \\sys{} system and the \\climb benchmark are described here in enough words to count.\n"
           r"\end{document}")
    (tmp_path / "main.tex").write_text(tex)
    key = build_key(tmp_path)
    assert key.headings == ["The CLIMB Benchmark"]
    assert "XGBoost" in key.paragraphs[0]
    assert "CLIMB" in expand_macros(r"\newcommand\climb{CLIMB}\climb")


# ---- 3 + 4. hyphen repair ---------------------------------------------------------------

def _read_lines(tmp_path, lines):
    pdf = tmp_path / "lines.pdf"
    make_lines_pdf(pdf, lines)
    r = read_pdf(pdf)
    assert r.status == "ok"
    return r


def test_document_counts_beat_compound_rule(tmp_path):
    # the document writes "pretraining" as one word many times, and "pre-training" once (a cited title)
    lines = ["We study pretraining here. Our pretraining recipe and the pretraining data matter."] * 3
    lines += ["A cited title says Pre-training of deep models.", "Longer pre-", "training improves results."]
    r = _read_lines(tmp_path, lines)
    assert "Longer pretraining improves" in r.text


@needs_wordlist
def test_common_english_words_joined(tmp_path):
    r = _read_lines(tmp_path, [
        "This is a reason-", "able choice. Interest-", "ingly, it works. We success-", "fully trained it.",
    ])
    t = r.text
    assert "reasonable choice" in t and "Interestingly, it" in t and "successfully trained" in t


@needs_wordlist
def test_both_halves_common_keeps_hyphen(tmp_path):
    r = _read_lines(tmp_path, ["Only the right-", "side context is used, with a source-", "target pair."])
    assert "right-side" in r.text and "source-target" in r.text


@needs_wordlist
def test_unsettled_cases_marked_uncertain(tmp_path):
    r = _read_lines(tmp_path, [
        "It beats the Berkeley-", "Parser and can re-", "learn quickly. The convolu-", "tional layer works.",
    ])
    by_word = {d.left + "|" + d.right: d for d in r.hyphen_decisions}
    assert by_word["Berkeley|Parser"].uncertain
    assert by_word["re|learn"].uncertain
    assert not by_word["convolu|tional"].uncertain and by_word["convolu|tional"].result == "convolutional"


@needs_wordlist
def test_uncertain_words_stored_in_database(tmp_path):
    pdf = tmp_path / "lines.pdf"
    make_lines_pdf(pdf, ["It beats the Berkeley-", "Parser easily. A reason-", "able result."])
    with Store(tmp_path / "lib.sqlite") as st:
        rep = ingest_file(st, pdf)
        rows = st.sentences(rep.doc_id)
        marked = [json.loads(r["uncertain_words"]) for r in rows]
        assert ["Berkeley-Parser"] in marked
        repairs = st.conn.execute("SELECT result, uncertain FROM hyphen_repairs WHERE doc_id=?",
                                  (rep.doc_id,)).fetchall()
        assert {(x["result"], x["uncertain"]) for x in repairs} == {("Berkeley-Parser", 1), ("reasonable", 0)}


# ---- 5. hyphen-proof matching for search and checkers ----------------------------------

def test_reasonable_variants_match():
    for v in ("reasonable", "reason-able", "reason able", "Reason- able"):
        assert same_text(v, "reasonable")
        assert contains(f"This is a {v} result.", "reasonable")
        assert contains("This is a reasonable result.", v)
    text = "a reason-able one"
    (start, end), = find_all("reasonable", text)
    assert text[start:end] == "reason-able"
    assert compact("BERT-Base, 110M") == "bertbase110m"


def test_store_search_ignores_hyphen_repair(tmp_path):
    pdf = tmp_path / "lines.pdf"
    make_lines_pdf(pdf, ["Results are reason-able here and the right-side view is fine."])
    with Store(tmp_path / "lib.sqlite") as st:
        rep = ingest_file(st, pdf)
        for q in ("reasonable", "reason able", "reason-able", "rightside", "right side"):
            assert len(st.search_sentences(q, rep.doc_id)) == 1, q


def test_order_score_not_moved_by_hyphen_repair():
    key = ["We pre-train the model on large unlabeled text and then fine tune it on each task with labels.",
           "The second paragraph explains the encoder architecture with many layers and attention heads."]
    good = "We pretrain the model on large unlabeled text and then fine-tune it on each task with labels. " \
           "The second paragraph explains the encoder archi- tecture with many layers and attention heads."
    s = order_scores(key, good)
    assert s["coverage"].found == 2 and s["adjacent_order"].rate == 1.0 and s["out_of_order"] == []
