# Progress

Build order is in SPEC.md. Each step stops for Rabia's approval.

## Step 1: Core and PDF reader (branch `claude/step-1-core-pdf-reader-3gql9v`)

Status: fixes for review round 3 done and scored on all 11 arXiv papers; waiting for approval.

### What was built
- `.gitignore` first: PDFs, .tex/.bib, .docx, CSVs, results/, figures/, images, audio,
  databases, Chroma stores, models, keys, and `eval_data/` (downloaded test papers).
- `config.yaml` with all reader settings; `research_assistant/config.py` loads it.
- `research_assistant/store.py`: SQLite tables for documents, file paths, pages, chunks and
  sentences. Every sentence has a stable ID and a locked `original_text`. The database itself
  refuses to change an original, change a sentence ID, or delete a sentence. The editable copy
  is the `text` column.
- `research_assistant/sentences.py`: sentence splitter (handles et al., Fig., e.g., initials,
  decimals) and stable IDs (file hash + sentence text + repeat count).
- `research_assistant/pdf_reader.py` (PyMuPDF):
  - one-column and two-column reading order, including full-width lines (titles, wide captions)
    that cut a two-column page into bands;
  - joins word pieces of justified lines, without joining across the column gap;
  - page numbers are the PDF page index counted from 1 (first page of the file = p. 1);
  - removes repeated headers/footers, printed page numbers and rotated margin stamps (arXiv);
  - repairs line-end hyphens, deciding join or keep from words used elsewhere in the same PDF;
    keeps compounds such as state-of-the-art and ResNet-50;
  - new chunk at every section heading (numbered, appendix letters, Abstract, References...),
    section stored per chunk; long sections split at paragraph breaks, same section;
  - reports scanned (all or some pages), encrypted, empty, corrupt, missing files without crashing.
- `research_assistant/ingest.py`: reads files or folders into the database; skips a file whose
  SHA-256 is unchanged; same content at another path is marked duplicate; a changed file is read
  again and the old version's sentences are kept. One bad file never stops a batch.
- Command line: `python -m research_assistant read <files or folders> [--force]`.
- `eval/`: LaTeX answer-key builder, scoring, the arXiv evaluation script, and a synthetic benchmark.

### Decisions
- ChromaDB, Ollama, onnxruntime and Streamlit are not installed yet: step 1 does not use them.
  They come in with the steps that need them.
- "Page numbers match the PDF page index": stored counted from 1, so p. 1 is the first page as a
  PDF viewer shows it. Printed page numbers are ignored.
- Sentence IDs include the file's hash, so a changed file gets new IDs; the old ones stay.

### Test results (cloud machine, Linux, Python 3.11.18, PyMuPDF 1.28.7)
First build: `python -m pytest -v` -> `65 passed, 3 skipped`. The 3 skipped tests are the arXiv papers.

`python -m eval.synthetic_eval --papers 80` (synthetic papers with an exact answer key; 60 laid out
by the test factory, 20 by MuPDF's own HTML layout engine with justified text):
- paragraphs exactly right: 1746/1748 (99.9%)
- headings exactly right: 788/788
- line-end hyphens right: 2190/2190
- reading order (adjacent paragraphs): 1668/1668
- sentence page numbers vs raw page text: 6920/6920

### arXiv run 1 (by Rabia, cloud Linux, commit e5de1c1)
Only the figures reported in her message are recorded here; the full score table was not passed on.
- pytest: 65 passed, 3 failed (the three arXiv tests).
- All 3 failed on `chunks_still_containing_arxiv_stamp`: the check counted any "arXiv:" text, so
  citations in the references were flagged. The real side stamp was removed in all 3 papers.
- Transformer hyphen repair: 9/13 (69.2%), below the 90% mark. Wrong: sequence-aligned ->
  sequencealigned (twice), source-target -> sourcetarget; plus Berkeley-Parser (key unclear).
- Smaller misses: BERT right-side -> rightside; ResNet PASCAL -> PAS-CAL.
- Transformer heading "Attention Visualizations" missed.

### Fixes after arXiv run 1 (commit after e5de1c1)
1. Stamp check now looks only for the paper's own stamp (`arXiv:<id>vN [category]`); citations are
   counted separately for information (`arxiv_mentions_kept`). Tests: `test_stamp_check_counts_only_
   the_papers_own_stamp`, `test_reader_removes_stamp_but_keeps_arxiv_citations`.
2. Hyphen repair (no word list, no hard-coded words): the document vocabulary now also counts the
   first word of each line (only real fragments next to a hyphen are left out) and matches simple word
   forms (aligned / aligning -> align). If the joined word is unknown but both halves are words in the
   document, the hyphen is kept. A capitalised break (PAS-CAL) is joined when the whole word appears
   elsewhere in the document. Tests: `test_compound_kept_when_joined_word_unknown`,
   `test_capital_word_joined_when_seen_whole`, `test_ordinary_breaks_still_joined`.
   The eval now prints how the LaTeX source writes each wrongly scored word (joined / hyphen / space),
   to settle answer-key questions such as Berkeley-Parser.
3. Headings: an unnumbered bold line in the same size as the numbered sections, short and title-like,
   after the first numbered section, is now a heading (e.g. an appendix written with \section*).
   Tests: `test_unnumbered_appendix_heading_found`, `test_bold_body_size_line_is_not_a_heading`.
No pass mark was changed.

After the fixes, on this cloud machine: `python -m pytest -q` -> `72 passed, 3 skipped`;
synthetic benchmark unchanged (paragraphs 1746/1748, headings 788/788, hyphens 2190/2190,
order 1668/1668, sentence pages 6920/6920).
arXiv run 2 is still needed: arxiv.org is blocked on the build machine, so the fixes have not been
scored on the real papers, and ResNet/BERT have not been re-checked for changes.

### arXiv run 2 (by Rabia, commit f16b7a1, 11 papers)
Figures as reported in her message (full tables were not passed on):
- The 3 SPEC papers pass: 75 passed.
- Extra papers: 1412.6980 Adam (no usable LaTeX key), 1409.1556 VGG, 1505.04597 U-Net, 1603.02754 XGBoost,
  2010.11929 ViT, 1907.11692 RoBERTa, 1608.06993 DenseNet, 2505.17451 CLIMB.
- Headings: VGG 0/24 and ViT 0/34 (non-bold small-caps headings; every chunk stored as "Front matter");
  CLIMB 17/22; XGBoost 26/31; U-Net missed Abstract; BERT and RoBERTa split the appendix title into
  extra headings.
- Hyphens: RoBERTa "pretraining" (29 times in the text) became "pre-training" 5 times; also
  reason-able, Interest-ingly, success-fully, rightside. Unknowable from the PDF: BerkeleyParser, re-learn.
- BERT reading order 102/104 -> 101/104.

### Fixes after review round 2
1. Headings no longer need bold. A numbered line is a heading if it is bold, OR bigger than body text,
   OR in capitals / small caps (size taken from its biggest letters, e.g. 12/9.6 pt), OR (numbered
   subsections) italic, OR set apart by extra space. A section number on its own line is joined to
   the title below it. Unnumbered headings in the same look as the numbered sections are found too.
   Tests: `test_small_caps_headings_not_bold` (small caps, number on its own line, 1 and 2 columns),
   `test_small_caps_appendix_section_unnumbered`, `test_italic_numbered_subsections`,
   `test_small_text_in_caps_is_not_a_heading`.
2. Other heading misses: run-in "Abstract." (LNCS, U-Net) is now a heading (`test_run_in_abstract`);
   a long appendix title over several lines is one heading (`test_long_appendix_title_is_one_heading`);
   the answer key now expands LaTeX macros such as `\newcommand{\climb}{CLIMB}`, a key problem in
   titles like "The CLIMB Benchmark" (`test_answer_key_expands_latex_macros`). Whether each remaining
   CLIMB / XGBoost miss is the reader or the key can only be seen on the real files: the eval now
   prints every missing and extra heading.
3. Hyphen rule order: the document's own counts (joined vs hyphenated) are compared first; only a
   break inside a longer compound (state-of-|the-art) is kept before that.
   Test: `test_document_counts_beat_compound_rule`.
4. Offline English word list (wordfreq, free, works offline) as the second check after the document:
   joined form common (Zipf >= 3) -> join; otherwise both halves common -> keep the hyphen.
   Tests: `test_common_english_words_joined` (reason-able, Interest-ingly, success-fully),
   `test_both_halves_common_keeps_hyphen` (right-side, source-target).
   Download: wordfreq 56.8 MB + helpers 2.4 MB = about 59 MB; about 60 MB on disk. Not yet installed on
   the laptop: needs Rabia's OK. Without it the reader still works, using the document's words only.
5. Uncertain cases are marked. Each hyphen repair is stored in a new `hyphen_repairs` table with its rule
   and an `uncertain` flag; each sentence has `uncertain_words`. Every sentence also stores
   `match_text` (letters and digits only), and `research_assistant/textmatch.py` gives search and the
   checkers one way to compare text, so "reasonable", "reason-able" and "reason able" are the same.
   `Store.search_sentences()` already uses it. Search (step 2) and the checkers (steps 4-5) must use
   these helpers. Tests: `test_unsettled_cases_marked_uncertain`, `test_uncertain_words_stored_in_database`,
   `test_reasonable_variants_match`, `test_store_search_ignores_hyphen_repair`.
6. BERT reading order: the code that orders lines did not change between e5de1c1 and f16b7a1 (checked
   with git diff), so the lines came out in the same order. Most likely the drop came from the scorer: it
   placed each paragraph at its first unique 6-word window, and the new hyphen repairs changed which window
   matched. This is an inference; the BERT PDF could not be opened here, so run 3 must confirm it.
   The scorer now ignores hyphens and spaces and places each paragraph at the middle of 3 anchors, and it
   lists every out-of-order paragraph. Test: `test_order_score_not_moved_by_hyphen_repair`. This is a
   change to how order is measured: run-3 order numbers are not directly comparable with runs 1-2, and
   no pass mark was changed.
7. Paragraph ends at a page break in justified text: a last line shorter than the column by more than
   1.5 x the font size now ends the paragraph (fixed the last 2 synthetic misses).

All 11 papers are in `eval/arxiv_eval.py`; `python -m eval.arxiv_eval --download` gets them (asks first),
and the eval prints every remaining mistake: missing/extra headings, out-of-order and unfound paragraphs,
wrong hyphens (with how the LaTeX source writes the word and whether it was marked uncertain) and pages.

After the fixes, on the build machine: `python -m pytest -q` -> `91 passed, 11 skipped` (the 11 arXiv
papers). Synthetic benchmark (`python -m eval.synthetic_eval --papers 120`, 6 heading styles, 1 and 2
columns, 30 laid out by MuPDF's HTML engine): paragraphs 2632/2632, headings 1192/1192, hyphens
3219/3219, reading order 2512/2512, sentence pages 10452/10452.
arXiv run 3 is still needed: arxiv.org is still refused on the build machine, even after Rabia allowed it
(the running session keeps its old network settings).

### arXiv run 3 (coordinator, commit c057d8b, 11 papers)
pytest with papers: 2 failed, 99 passed, 1 skipped. XGBoost headings 26/31 and CLIMB 18/22 (below 0.9);
BERT order 101/104; extra headings in BERT (appendix title, two "Question:" lines), DenseNet
("1. All layers ..."), XGBoost ("16 Figure 8: ..."), Acknowledgements in Transformer, DenseNet, CLIMB;
XGBoost headings glued to right-column text; hyphens non-trivial, sum-ming, de-compressed, RE-ALNEWS;
Adam pages 230/234; ViT 1 page error. Saved as eval/run3_c057d8b.* in the project folder.

### Fixes after review round 3 (decisions with evidence)
arxiv.org now opens from the build machine, so all 11 papers were downloaded and scored here.
1. Text from two columns glued (XGBoost p.6, 11, 12): those pages were read as one column because the
   right column holds many indented equation pieces, so few of its lines share its left edge. A page now
   counts as one column only if neither the right column's left edge nor the left column's right edge is
   shared. A section number is joined to a title only in the same column, never a caption.
   Test: `test_heading_beside_right_column_line_stays_clean` (heading clean, every right-column line
   complete and in order).
2. New check, independent of the reader (`mixed_column_count`): on pages set in two columns, any heading
   or paragraph holding the end of a left-column line followed straight by the start of the right-column
   line on the same row. It finds 16 such places in c057d8b's output (XGBoost) and 0 now in all 11
   papers. Test: `test_mixed_column_check_catches_glued_text`.
3. CLIMB headings "3.1 73 Reference ..." and "C.2 ... methods." are accepted when their number follows
   the previous heading and their font and size match other headings of the same level (taken from a first
   look over the whole document). Test: `test_title_starting_with_a_number_and_title_with_full_stop`.
4. Numbers must follow the section sequence (3.2 after 3.1 or 3, 4 after 3.x, A after numbers; one
   skipped number allowed). This removes BERT "1. Question: ...", DenseNet "1. All layers ..." and
   XGBoost "16 Figure 8: ...". Tests: `test_number_sequence`, `test_bold_list_items_are_not_headings`.
5. BERT reading order, the 3 places (all answer-key errors, checked in the LaTeX source):
   - "The standard pattern in many NLP models ..." and "During the fine-tuning stage, we simply plug in ..."
     are inside `\eat{...}` in bert.tex; main.tex defines `\newcommand{\eat}[1]{\ignorespaces}`, so they
     are never printed. The key now expands macros with arguments and drops text such macros discard.
   - "Appendix for BERT: ..." is centred bold text in `\begin{center}` (appendix_main.tex), not a section.
     The key leaked the word "center"; the reader called it a heading. Now centred unnumbered bold blocks
     are not headings, and `\begin`/`\end` words no longer leak into the key.
   Tests: `test_key_drops_text_inside_a_discarding_macro`, `test_centered_bold_title_is_not_a_heading`.
6. Acknowledgements: a real visible heading, and the key was wrong. Transformer and DenseNet write
   `\paragraph{Acknowledgements}`; CLIMB uses NeurIPS' `ack` environment, whose style file prints
   `\section*{Acknowledgments and Disclosure of Funding}`. The key now counts acknowledgements written
   with `\paragraph` and takes headings printed by style/class files (ack environment; XGBoost's
   `\appendix` and `\keywords`, which print APPENDIX and Keywords in two-column mode). A heading printed
   only under a condition the key cannot evaluate (XGBoost's empty CCS concepts) is left out.
   Test: `test_key_takes_headings_printed_by_the_class`.
7. Other key fixes: `\cite`/`\ref`/footnotes mark a gap instead of vanishing ("Lemma , we" vs "Lemma 2.4,
   we"); settings commands (`\bibliography`, `\setlength`, ...) and the CCSXML block are dropped; a brace
   after `\\` is no longer read as an escaped brace.
8. Hyphens. Word-list threshold: "join if common (Zipf >= 3)" missed summing (2.91), decompressed (1.85),
   nontrivial (2.29). Now a real English word (Zipf >= 1.5) is joined; a doubled consonant at the break
   (sum-ming) is always joined; a capitalised word whose second part is not a word (RE-ALNEWS) is joined.
   Evidence that no word-list threshold can separate the rest: preprocessing 2.05, defacto 2.11 and
   relearn 2.34 (sources write pre-processing, de-facto, re-learn) sit between the joined cases above.
   These 3 are now joined and marked uncertain. Test: `test_real_words_joined`.
9. Page numbers: Adam is A4, and its page numbers sit at 91% of the height, just outside the 9% band.
   A bare number a little further in is now removed only when printed number minus page index, and its
   position, repeat across pages (so a section number alone on its line near the top stays).
   Test: `test_a4_page_number_removed_section_number_kept`.
   ViT p.18 and XGBoost p.11 were scorer errors: figure labels and equations made the 6-word probe match
   another page (equations (17) and (20) are on p.11, where the reader put them). The page check now
   takes words until the probe holds 4 words of 3+ letters.

### arXiv run 4 (build machine, this commit, 11 papers)
`python -m pytest -q` with the papers: `111 passed, 1 skipped` (skipped: Adam, whose arXiv source is only
a PDF, so it has no LaTeX answer key; its reader checks pass).

| Paper | Headings found | Headings correct | Paragraphs found | Order | Hyphens | Marked uncertain | Pages | Mixed-column text |
|---|---|---|---|---|---|---|---|---|
| ResNet 1512.03385 | 16/16 | 16/16 | 81/81 | 80/80 | 158/158 | 1 | 447/447 | 0 |
| BERT 1810.04805 | 31/31 | 31/31 | 101/101 | 100/100 | 277/277 | 9 | 414/414 | 0 |
| Transformer 1706.03762 | 26/26 | 26/26 | 62/62 | 61/61 | 12/13 | 2 | 282/282 | 0 |
| Adam 1412.6980 | n/a | n/a | n/a | n/a | n/a | 2 | 224/224 | 0 |
| VGG 1409.1556 | 24/24 | 24/24 | 76/76 | 75/75 | 45/46 | 1 | 270/270 | 0 |
| U-Net 1505.04597 | 9/9 | 9/9 | 28/28 | 27/27 | 30/30 | 1 | 136/136 | 0 |
| XGBoost 1603.02754 | 33/33 | 33/33 | 88/88 | 87/87 | 134/136 | 5 | 413/413 | 0 |
| ViT 2010.11929 | 34/34 | 34/34 | 70/70 | 69/69 | 54/54 | 2 | 411/411 | 0 |
| RoBERTa 1907.11692 | 28/28 | 28/28 | 75/75 | 74/74 | 190/190 | 10 | 330/330 | 0 |
| DenseNet 1608.06993 | 13/13 | 13/13 | 58/58 | 57/57 | 147/148 | 4 | 301/301 | 0 |
| CLIMB 2505.17451 | 23/23 | 23/23 | 60/60 | 59/59 | 22/22 | 2 | 417/417 | 0 |

Every remaining mistake (5, all hyphens, all marked uncertain in the database):
- Transformer p.10 Berkeley-|Parser -> Berkeley-Parser; source writes BerkeleyParser.
- VGG p.2 pre-|processing -> preprocessing; source writes pre-processing.
- XGBoost p.1 de-|facto -> defacto; source writes de-facto.
- XGBoost p.7 pre-|fecthing -> prefecthing; source writes pre-fecthing (a typo for prefetching).
- DenseNet p.2 re-|learn -> relearn; source writes re-learn.
Search and the checkers treat the joined, hyphenated and spaced forms as the same (textmatch), so these
cannot change a result. Full output: eval/run4_<commit>.txt and .json in the project folder.

Synthetic benchmark (120 papers): paragraphs 2632/2632, headings 1192/1192, hyphens 3219/3219,
order 2512/2512, sentence pages 10450/10450.

### Broken / not done
- The arXiv check cannot run on the build machine (arxiv.org is blocked there).

### Uncertain
- The synthetic scores are high partly because the reader was tuned on these layouts. Real papers
  have equations, tables, figure labels and footnotes; expect lower scores there.
- Text inside tables and vector figures (e.g. labels in an architecture diagram) currently flows
  into the chunk text. Tables and figures are build step 3.
- Footnotes are kept in the text where they appear on the page.
- A paragraph that ends exactly at the full line width at a page break still has no visual clue
  (none in the synthetic set now, but possible in real papers).
- None of the round-2 fixes has been run on the real 11 papers yet.
- The arXiv pass marks (headings >= 90%, order >= 95%, pages >= 98%, hyphens >= 90%) are unchanged.

### Only testable on Rabia's laptop (Windows 10, i5-8250U, 16 GB)
1. Install and run the tests on Windows (paths, PyMuPDF wheel for Windows).
2. The arXiv evaluation (needs internet; downloads about 5-10 MB, asks first):
   `python -m eval.arxiv_eval --download` then `python -m pytest -m arxiv -v`.
3. Speed on her own PDF folder (here: an 8-page synthetic paper reads in about 0.1 s).
4. Installing wordfreq (about 59 MB download) needs her OK first.
