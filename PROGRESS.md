# Progress

Build order is in SPEC.md. Each step stops for Rabia's approval.

## Step 1: Core and PDF reader (branch `claude/step-1-core-pdf-reader-3gql9v`)

Status: approved and merged into main on 2026-12-26 (PR #1, head f4966ea), after the unseen-paper
check below found no scrambled page.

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

### Review round 4 (Rabia, on a630117: Mask R-CNN p.5 read as one column)

**1. The check first: it now fails on a630117.** `mixed_column_count` (eval/score.py) uses only lines in
the paper's body size (give or take 1 pt) that run across their column (from the left column's left
edge to its right edge, or from the right column's left edge, at least a fifth of the page wide), so
tiny figure labels, table cells and author names cannot hide a page or raise false alarms. A page set
wholly in smaller print (a reference list) is checked in its own size. Every page that is not checked
is listed with the reason, and the report gives `two_column_pages_checked`, `column_pairs_checked`,
`column_pairs_ambiguous` and `pages_skipped_by_column_check`. Run with the a630117 reader
(`failing_check_a630117.txt` in the project folder): Mask R-CNN `mixed_column_text: 10`, all on p.5, e.g.
"...of Mask R-CNN to | train/test, horizontal flip..." in "We perform a thorough comparison of Mask
R-CNN to train/test"; 11 two-column pages checked, p.12 skipped (references fill only the left column).
The other 12 papers: 0. Tests: `test_column_check_fails_on_interleaved_columns`,
`test_columns_found_under_a_figure_with_many_tiny_labels`.

**2. Then the reader.** Cause confirmed: on Mask R-CNN p.5 about 4,000 characters are 1.9 pt figure
labels against about 1,900 of body text, so the labels decided the page's column test. Now
(`_order_page`, `ColumnEvidence`):
- Columns are decided from body-size lines at least a fifth of the page wide only; figure labels and
  table cells never count. A page with no body-size text uses the size of its own wide lines.
- The decision is made band by band down the page: full-width body lines, and lines across the middle
  with no column text beside them, cut the page into bands; a band with column text is read left
  column then right column, a band with no body text (a figure, a table in tiny print) row by row.
- The paper's other pages are evidence: pages with clear evidence set the paper's layout, and a page
  with thin evidence follows it (a one-column paper needs at least 3 column lines on each side).
- Line pitch for paragraph breaks is now measured per text size, so tiny table rows next to a caption
  no longer split the caption (this had split ResNet's Table 1 caption at "Down-|sampling").
Test: `test_columns_found_under_a_figure_with_many_tiny_labels` (60, 150 and 300 labels; the a630117
reader fails at 150 and 300) and `test_thin_page_follows_the_papers_layout`.

**3. Mask R-CNN p.10, Tables 8 and 9.** The 3 cases were false alarms: the two tables sit side by side
and their captions use the same words ("...of Mask R-CNN on COCO minival. Each row adds an extra
component to the above row."), so "left line end + right line start" also occurs inside each correct
caption. I checked the reader's text: both captions are whole and correct (with a630117 too). The check
now counts such a pair as ambiguous instead (2 on that page). Test:
`test_column_check_does_not_blame_captions_that_start_alike`.

**4. Headings.**
- Unnumbered headings now match the look of numbered headings of any level, not only top-level
  sections, and take that level: Mask R-CNN's `\subsection*{Instance Segmentation and Object
  Detection}` and `\subsection*{Keypoint Detection}` (bold 11 pt like "4.1. Main Results") are found.
- A bold line in body size, alone on its line, set apart above, with extra space below it and plain
  body text after it, is a `\subsubsection*` heading. LaTeX puts space after a display heading; a bold
  label made with `\textbf` and a blank line has none. That rule keeps ResNet's
  `\vspace{.5em}\noindent\textbf{PASCAL VOC}` labels as text (they are not sections in the source).
  Tests: `test_unnumbered_heading_in_the_subsection_style`,
  `test_body_size_bold_subsubsection_star_is_a_heading`, `test_bold_label_without_space_after_stays_text`.
- LoRA: the heading that a630117 missed was "D.3 GPT-2", not "D.4 GPT-3". The heading scorer dropped
  digits, so it printed the miss as "gpt". Cause: p.19 (a page with a wide table) was read as two
  columns. With body-text column evidence it is one column and D.3 is found. The heading scorer now
  keeps digits (`test_heading_score_keeps_digits`).

**Answer-key and scorer fixes found on the 2 new papers (all with tests):**
- Mask R-CNN redefines `\paragraph` with `\renewcommand`; the key expanded it and lost
  "Acknowledgements". Redefinitions of sectioning commands are no longer expanded.
- LoRA puts a footnote with `\footnotetext` before Section 1; the key now treats it like `\footnote`
  (it prints at the page bottom), as for every other paper.
- Page check: figure labels read row by row can come out in another order than PyMuPDF's raw text.
  When every probe word is also on the stored page, the probe cannot settle the page and is counted as
  `page_probes_unsettled` instead of wrong. This happened 3 times (Mask R-CNN figure labels); I checked
  all 3 by hand: the stored pages (2, 2, 4) are where those labels are printed.

### arXiv run 5 (build machine, this commit, 13 papers)
`python -m pytest -q` with the papers: `125 passed, 1 skipped` (skipped: Adam, no LaTeX key).
No pass mark changed. Nothing is hard-coded.

| Paper | Headings found | Headings correct | Paragraphs | Order | Hyphens | Uncertain | Pages | Mixed | 2-col pages read / checked | Skipped by the check |
|---|---|---|---|---|---|---|---|---|---|---|
| ResNet 1512.03385 | 16/16 | 16/16 | 81/81 | 80/80 | 158/158 | 1 | 448/448 | 0 | 12 / 12 | none |
| BERT 1810.04805 | 31/31 | 31/31 | 101/101 | 100/100 | 277/277 | 9 | 412/412 | 0 | 16 / 16 | none |
| Transformer 1706.03762 | 26/26 | 26/26 | 62/62 | 61/61 | 12/13 | 2 | 282/282 | 0 | 0 / 0 | all 15 (one column) |
| Adam 1412.6980 | n/a | n/a | n/a | n/a | n/a | 2 | 223/223 | 0 | 0 / 0 | all 15 (one column) |
| VGG 1409.1556 | 24/24 | 24/24 | 76/76 | 75/75 | 45/46 | 1 | 270/270 | 0 | 0 / 0 | all 14 (one column) |
| U-Net 1505.04597 | 9/9 | 9/9 | 28/28 | 27/27 | 30/30 | 1 | 136/136 | 0 | 0 / 0 | all 8 (one column) |
| XGBoost 1603.02754 | 33/33 | 33/33 | 88/88 | 87/87 | 134/136 | 5 | 414/414 | 0 | 12 / 12 | p.13: references only in the left column |
| ViT 2010.11929 | 34/34 | 34/34 | 70/70 | 69/69 | 57/57 | 2 | 410/410 | 0 | 0 / 0 | all 22 (one column) |
| RoBERTa 1907.11692 | 28/28 | 28/28 | 75/75 | 74/74 | 190/190 | 10 | 333/333 | 0 | 13 / 12 | p.13: no full column lines on either side (a table page) |
| DenseNet 1608.06993 | 13/13 | 13/13 | 58/58 | 57/57 | 147/148 | 4 | 295/295 | 0 | 9 / 9 | none |
| CLIMB 2505.17451 | 23/23 | 23/23 | 60/60 | 59/59 | 22/22 | 2 | 403/403 | 0 | 0 / 0 | all 21 (one column) |
| Mask R-CNN 1703.06870 | 17/17 | 17/17 | 83/83 | 82/82 | 176/176 | 4 | 390/390 (3 unsettled) | 0 | 11 / 11 | p.12: references only in the left column |
| LoRA 2106.09685 | 39/39 | 39/39 | 93/93 | 92/92 | 63/63 | 5 | 507/507 | 0 | 0 / 0 | all 26 (one column) |

The same papers on a630117 with the new checks: Mask R-CNN headings 13/17, order 81/82, mixed 10
(p.5); LoRA headings 38/39 (D.3 GPT-2 missing); the other 11 as in run 4. ViT, CLIMB and LoRA had 1, 1
and 2 pages wrongly read as two columns on a630117 (pages with wide tables); now 0.
Sentence counts fell a little on some papers (e.g. DenseNet 427 to 406) because table rows are now
kept as rows; I compared every word of 7 papers before and after: none was lost.

Every remaining mistake:
- The same 5 hyphen cases as run 4, all marked uncertain: Transformer p.10 Berkeley-Parser (source:
  BerkeleyParser), VGG p.2 preprocessing (source: pre-processing), XGBoost p.1 defacto (source:
  de-facto), XGBoost p.7 prefecthing (source: pre-fecthing, a typo), DenseNet p.2 relearn (source:
  re-learn).
- Figure and table text still flows into paragraphs (build step 3). Two places where it lands inside a
  sentence: Transformer p.4 "...computed as a weighted sum Scaled Dot-Product Attention Multi-Head
  Attention" (figure titles), and LoRA p.21 "...these tokens evolve natu-Hyperparameters Fine-Tune
  PreEmbed..." (a table header; the hyphen in "natu-ral" is not repaired there). Both were the same on
  a630117.
- Adam p.9: the text of the Algorithm 2 box comes out with its math pieces out of order ("With βt 1))
  is the learning rate..."), same as a630117. Adam has no LaTeX key, so no score shows it.
- 3 Mask R-CNN page probes could not be scored (see above); checked by hand, correct.
- 2 Mask R-CNN column pairs could not be scored (captions that start alike, p.10); checked by hand,
  correct.

Synthetic benchmark (120 papers): paragraphs 2632/2632, headings 1192/1192, hyphens 3219/3219,
order 2512/2512, sentence pages 10450/10450.

### Review round 5 (Rabia, on dde500f: unseen papers still scramble; change the approach)

Root cause confirmed: `_join_pieces` blocked a join only across page width / 2. Grad-CAM's gap is at
x 282-297 on a 595 pt page (page middle 297.6), so left and right lines were joined before columns
were looked at. The approach is now (`research_assistant/pdf_reader.py`, reading order section):

1. **The PDF's own text order is the main reading order** (PyMuPDF `get_text("dict")`, which keeps
   the order the page draws its text). Pieces of one visual line that follow each other in that order
   are joined, never across the gap. Geometry checks it: steps from one column to the other on the
   same row, or back up the same column, counted on running column text only (table rows are read
   across on purpose). With 3 or more such steps (or over a quarter of steps going back up), the
   order is called wrong and the layout order is used instead.
2. **The real gap, never page width / 2** (`find_gutter`): over the middle half of the page, the
   stretch of x covered by the fewest text lines, at least 3 pt wide, with column text (no tiny
   print) on both sides, more lines beside it than across it, and text on each side starting at one
   or two common left edges (a table's cells do not). Found per page, then again per band (bands are
   cut at full-width body lines); a small band keeps the page's gap only if its text starts at the
   page's own column edges. A page with too little text (the end of a last column) keeps the paper's
   usual gap if nothing crosses it. The paper's clear pages decide its layout.
3. **Never joined across the gap**, at any step: the native joining, `_rows()` and `_join_pieces`
   all take the gap; `mid` is gone.
4. **Faster R-CNN pp.12-13** now read the conclusion, then the references (the references are 8 pt,
   so they did not count as column text before).
5. **Column check** (`eval/score.py`): finds the gap itself with its own code (`page_gap`), never page
   width / 2, and counts text in the body size or up to 2.5 pt smaller, so small-print reference
   columns are checked. CLIP: 41 of 41 two-column pages checked (p.1 was "35 left, 0 right": its gap is
   at 291-307 on a 612 pt page). CLIP p.22 and p.24 have full-width tables at body size; the old
   reader cut them into a left and a right half. Now the table rows stay whole rows. The anchors are now
   20 characters per side (12 before), so repeated words in a sentence cannot look like a join.
6. **Safety net**: each page stores `reading_order` (native / geometry), `layout_uncertain` and
   `layout_note` in the database (`pages` table; older databases get the columns added, nothing
   deleted). A page is marked when the native order looked wrong and the layout order was used, or
   when the final order and the layout order agree on under 70% of body lines. Reading a PDF then
   warns: the report message says "Layout uncertain on page(s) [...]" and the command line prints a
   WARNING line. `Store.uncertain_pages(doc_id)` lists them. On the 16 papers no page is marked.

Also in this round:
- Headings: a numbered heading at the top of a column (where space above cannot be seen) counts when
  it has the look of the paper's other headings of that level (Grad-CAM 3.2, 8.2); appendix sections
  numbered by hand from 1 again ("B" then "1.", "2.1.") are read as B.1, B.2.1, only straight after
  the lettered heading (so BERT's "2. Question:" after "C.1" stays text).
- Answer key: the appendix package's printed "Appendix" page title; author and affiliation blocks
  (`\institute`, `\icmlauthor`, `\thanks`, nested braces) are not body paragraphs (they print in the
  title area or as a footnote). U-Net's key lost its affiliation paragraph (28 to 27).
- Synthetic generator: lines are wrapped to the narrowest column, so unequal columns can be made.

Tests (`tests/test_review5_fixes.py`): off-centre gap (Grad-CAM-like), narrow gap (6 pt), unequal
margins, unequal columns, gap found where it is, never joined across the gap (rows drawn left-right),
native order used when sound, page drawn bottom-up (falls back and is flagged), and the flag stored
in the database and warned. The dde500f reader reads the unequal-columns paper as one column.

The new check on the dde500f reader: Grad-CAM 355 mixed (headings 10/43, order 92/107), Faster R-CNN
6, CLIP 4. With this commit: 0 on all 16.

### arXiv run 6 (build machine, this commit, 16 papers)
`python -m pytest -q` with the papers: `137 passed, 1 skipped` (Adam: no LaTeX key). No pass mark
changed. Nothing is hard-coded.

| Paper | Headings found | Headings correct | Paragraphs | Order | Hyphens | Uncertain | Pages | Mixed | 2-col pages read / checked | Skipped by the check | Layout uncertain |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet 1512.03385 | 16/16 | 16/16 | 81/81 | 80/80 | 158/158 | 1 | 452/452 | 0 | 12 / 12 | none | none |
| BERT 1810.04805 | 31/31 | 31/31 | 101/101 | 100/100 | 277/277 | 9 | 414/414 | 0 | 16 / 16 | none | none |
| Transformer 1706.03762 | 26/26 | 26/26 | 62/62 | 61/61 | 12/13 | 2 | 291/291 | 0 | 0 / 0 | 15 (one column) | none |
| Adam 1412.6980 | n/a | n/a | n/a | n/a | n/a | 2 | 232/232 | 0 | 0 / 0 | 15 (one column) | none |
| VGG 1409.1556 | 24/24 | 24/24 | 76/76 | 75/75 | 45/46 | 1 | 273/273 | 0 | 0 / 0 | 14 (one column) | none |
| U-Net 1505.04597 | 9/9 | 9/9 | 27/27 | 26/26 | 30/30 | 1 | 135/135 | 0 | 0 / 0 | 8 (one column) | none |
| XGBoost 1603.02754 | 33/33 | 33/33 | 88/88 | 87/87 | 136/138 | 4 | 426/426 | 0 | 12 / 12 | p.13 (references in the left column only) | none |
| ViT 2010.11929 | 34/34 | 34/34 | 70/70 | 69/69 | 61/61 | 1 | 420/420 | 0 | 0 / 0 | 22 (one column) | none |
| RoBERTa 1907.11692 | 28/28 | 28/28 | 75/75 | 74/74 | 190/190 | 10 | 333/333 | 0 | 12 / 12 | p.13 (a table page) | none |
| DenseNet 1608.06993 | 13/13 | 13/13 | 58/58 | 57/57 | 147/148 | 4 | 304/304 | 0 | 9 / 9 | none | none |
| CLIMB 2505.17451 | 23/23 | 23/23 | 60/60 | 59/59 | 23/23 | 1 | 401/401 | 0 | 0 / 0 | 21 (one column) | none |
| Mask R-CNN 1703.06870 | 17/17 | 17/17 | 83/83 | 82/82 | 178/178 | 3 | 398/398 | 0 | 11 / 11 | p.12 (references in the left column only) | none |
| LoRA 2106.09685 | 39/39 | 39/39 | 93/93 | 92/92 | 66/66 | 4 | 509/509 | 0 | 0 / 0 | 26 (one column) | none |
| Grad-CAM 1610.02391 | 43/43 | 43/43 | 110/110 | 109/109 | 174/174 | 4 | 483/483 | 0 | 19 / 18 | p.15 (a figure page, 4 full left lines), p.17-19 (figure pages), p.23 (references in the left column only) | none |
| Faster R-CNN 1506.01497 | 16/16 | 16/16 | 70/70 | 69/69 | 116/117 | 5 | 420/420 | 0 | 14 / 14 | none | none |
| CLIP 2103.00020 | 43/43 | 43/43 | 164/164 | 163/163 | 423/426 | 16 | 1157/1157 | 0 | 41 / 41 | p.36, 39-43, 48 (no second column: text in the left column only, or full-width appendix tables) | none |

All 13 earlier papers are at least as good as on dde500f (headings, paragraphs, order, pages all
100%; hyphens the same or more cases checked). Two numbers moved for reasons outside the reader:
U-Net paragraphs 28 to 27 (the key no longer counts the affiliation block), RoBERTa two-column pages
13 to 12 (p.13 is a table page, now read as one column; the check agrees).

Every remaining mistake:
- Hyphens: the same 5 as before, all marked uncertain (Transformer Berkeley-Parser, VGG preprocessing,
  XGBoost defacto and prefecthing, DenseNet relearn), plus on the new papers: Faster R-CNN p.8
  predefined (source: pre-defined, marked uncertain), CLIP p.37 predefined (source: pre-defined,
  marked uncertain), CLIP p.45 under-estimating (source: underestimating, marked uncertain), and
  **CLIP p.5 hyperparameters (source: hyper-parameters), not marked uncertain**: the PDF also uses
  the joined form, so the document's own count chose it.
- Figure or table text inside a sentence that continues on the next page, the same as before:
  Transformer p.4 "...a weighted sum Scaled Dot-Product Attention Multi-Head Attention" and LoRA p.21
  "...evolve natu-Hyperparameters Fine-Tune..." (the PDF draws the figure or table before the column
  text on the new page).
- Fixed by the native order: Adam p.9 Algorithm 2 now reads "With βt 1 we denote β1 to the power t.
  Here, (α/(1 −βt 1)) is...".
- 2 Mask R-CNN column pairs are ambiguous (captions that start alike, p.10; checked by hand earlier).

Synthetic benchmark (120 papers): paragraphs 2632/2632, headings 1192/1192, hyphens 3219/3219,
order 2512/2512, sentence pages 10450/10450.

### Unseen-paper check (2026-12-26, commit f4966ea, no code changed)
Rabia's rule: merge if no page is badly scrambled, or every scrambled page is flagged "layout uncertain".
5 arXiv papers that no session had tested, 4 of them two-column, different templates. Run with the
repo's `eval/arxiv_eval.py` (papers added to its list at run time from a script outside the repo; PDFs
and sources kept outside the repo). Cloud machine, Python 3.13, PyMuPDF 2.3 (MuPDF 1.28.7), wordfreq 3.1.1.
`python -m pytest -q` without the papers: `122 passed, 16 skipped`.

| Paper | Template | Headings found | Headings correct | Paragraphs | Order | Hyphens | Pages | Mixed | 2-col pages read / checked | Layout uncertain |
|---|---|---|---|---|---|---|---|---|---|---|
| Focal Loss 1708.02002 | ICCV | 18/18 | 18/18 | 66/66 | 65/65 | 152/152 | 339/339 | 0 | 10 / 10 | none |
| ELMo 1802.05365 | NAACL | 26/26 | 26/26 | 96/96 | 95/95 | 244/244 | 371/371 | 0 | 13 / 13 | none |
| Double DQN 1509.06461 | AAAI | **4/18** | 4/4 | 58/58 | 57/57 | 149/149 | 284/284 | 0 | 8 / 8 | none |
| Batch Norm 1502.03167 | ICML | 18/18 | 18/18 | 56/56 | 55/55 | 181/181 | 287/287 | 0 | 9 / 9 | none |
| GAN 1406.2661 | NIPS (one column) | 11/12 | 11/12 | 32/32 | 31/31 | 18/18 | 195/195 | 0 | 0 / 0 | none |

Scrambling, checked a second way with a script independent of the reader: on all 40 two-column
pages, every PDF text line (split at that page's own gutter) that could be found once in the reader's
text was checked for top-to-bottom order inside its column and for right-column lines placed before
left-column lines of the same band. Result: no body-text line out of order in any column. The few
flags were table cells read row by row (Focal Loss p.6, ELMo p.7), figure-band captions read before the
text band under them (Batch Norm p.7, Double DQN p.4), the author block (Batch Norm p.1) and one
reference entry (Focal Loss p.10). Pages read as one column (ELMo p.11, p.15; Double DQN p.9-13; Batch
Norm p.10-11) were looked at: text in one column only, or a table page. No page is badly scrambled and
no page was flagged uncertain, so step 1 was merged under her rule.

Known gaps found by this check:
- **Double DQN headings 4/18.** AAAI's unnumbered headings (12 pt bold centred sections, 11 pt bold
  subsections such as "Deep Q Networks") are not found when a paper has no numbered sections, so every
  chunk up to the Acknowledgments is stored under "Abstract". Reading order is not affected.
- GAN "4.1 Global Optimality of pg = pdata": the reader's heading is right; the answer key drops the
  math in the title, so it scores as one missing and one extra heading (key problem, not the reader).
- Table text inside a sentence (the known build-step-3 gap): ELMo p.6-7 Tables 4 and 5 inside "In the
  SRL case, ... the task-specific context representations ..."; ELMo p.7 Table 6 inside "These
  observations can be quantified using an ... intrinsic evaluation"; Batch Norm p.7-8 Table 4 inside the
  Conclusion ("also ap-Model Resolution Crops ...", hyphen in "apply" not repaired there).
- Hyphen misses on these 5 papers: none. The 5 earlier uncertain hyphen cases still stand (Transformer
  Berkeley-Parser, VGG preprocessing, XGBoost defacto and prefecthing, DenseNet relearn), plus Faster
  R-CNN predefined, CLIP predefined and under-estimating (marked uncertain) and CLIP hyperparameters
  (not marked uncertain).
Full output: eval/unseen_f4966ea.txt and .json in the project folder (not in the repo).

### Broken / not done
- Unnumbered headings in papers without numbered sections (AAAI style, Double DQN 4/18); see the
  unseen-paper check.
- Table and figure text inside sentences (build step 3).
- The mistakes listed under arXiv run 6.

### Uncertain
- The synthetic scores are high partly because the reader was tuned on these layouts. Real papers
  have equations, tables, figure labels and footnotes; expect lower scores there.
- Text inside tables and vector figures (e.g. labels in an architecture diagram) currently flows
  into the chunk text. Tables and figures are build step 3.
- Footnotes are kept in the text where they appear on the page.
- A paragraph that ends exactly at the full line width at a page break still has no visual clue
  (none in the synthetic set now, but possible in real papers).
- The arXiv pass marks (headings >= 90%, order >= 95%, pages >= 98%, hyphens >= 90%) are unchanged.

### Only testable on Rabia's laptop (Windows 10, i5-8250U, 16 GB)
1. Install and run the tests on Windows (paths, PyMuPDF wheel for Windows).
2. The arXiv evaluation (needs internet; downloads about 5-10 MB, asks first):
   `python -m eval.arxiv_eval --download` then `python -m pytest -m arxiv -v`.
3. Speed on her own PDF folder (here: an 8-page synthetic paper reads in about 0.1 s).
4. Installing wordfreq (about 59 MB download) needs her OK first.

## Step 2: Library questions and GitHub Sync (branch `claude/project-thread-1f8ibz`)

Status: approved by Rabia and merged into main on 2026-12-26 (PR #2, head 07440f6, merge commit fa0ae1a).

### Step 2 summary at approval (scores and known gaps)
Tests: Python 3.11.18, all 21 arXiv papers: `219 passed`, 0 skipped.
Library questions (no model on the build machine; scores say whether the passages given to the model
hold the answer). Settings: top_k 10, min_term_share 0.5, min_similarity 0.6, 4096-token window.
- Old 40 questions (round 1 set, used to choose the settings): reworded 14/20 right, 2 wrong "Not found",
  4 wrong answer; not in the papers 13/20 right "Not found", 7 wrong answer.
- Held-out 40 questions (round 2, run once with frozen settings): reworded 13/20 right, 6 wrong
  "Not found", 1 wrong answer; not in the papers 12/20 right "Not found", 8 wrong answer.
- Headings: Double DQN 18/18 after the round 1 fix; the other 20 papers unchanged.
- GitHub Sync: read only, commit IDs recorded, changed CSV values and paper lines shown, warnings stay
  open until the paper is corrected or dismissed.
Known gaps:
- Not-in-the-papers questions reach the model too often (8 of 20 held-out). Whether the real model then
  says "Not found" was tested in stage A.
- Reworded questions: the small embedding model misses some (6 of 20 held-out got "Not found").
- The answer check compares words and numbers, not meaning (meaning check is build step 5).
- Real answer quality, speed and memory with qwen2.5:3b: tested in stage A.
- Paper lines are found by number forms and names; a value written another way ("about 91%") is missed.
- From step 1: table text can land inside sentences (3 places in the unseen papers); 5 uncertain hyphen
  repairs; GAN heading score 11/12 is an answer-key problem.

### What was built
- `research_assistant/retrieval.py`: finds Library passages for a question.
  - A passage is a few neighbouring sentences from one page of one PDF, so it can always be cited
    as `[file, p. X]` (the PDF page index, first page = 1, same as step 1).
  - Keyword search: SQLite full-text search (FTS5, ranked with BM25), built into Python, nothing to
    install. It searches the locked original sentences. Hyphens are joined on both sides, so
    "pre-train" and "pretrain" match. Passages that cover more of the question's words rank first.
  - Only the current version of each file is searched; older versions of a changed file stay in the
    database but are never cited.
  - Meaning search (ChromaDB) is written behind the same interface and tested with a stand-in
    collection. It is off in `config.yaml` (`vector_search.enabled: false`) because ChromaDB is not
    installed. Hybrid search joins the two lists (reciprocal rank fusion).
  - Two different files with the same name are kept apart: `[paper.pdf (3fa2c1), p. 4]`.
- `research_assistant/llm.py`: the local model behind one small interface. `OllamaLLM` calls
  Ollama's `/api/chat` with temperature 0. A host other than this computer is refused, so Library
  text never leaves the laptop. Clear messages when Ollama is not running, the model is not
  downloaded, or the answer is too slow. Default model in `config.yaml`: `qwen2.5:3b` (a 3B model,
  about 1.9 GB; not downloaded anywhere yet).
- `research_assistant/questions.py`: answers from the Library only.
  - Nothing relevant found (the best passage must hold at least half of the question's words) ->
    the answer is exactly `Not found`, and the model is not called.
  - The model cites passages by ID (`[P1]`); the app turns each ID into `[file, p. X]`, so the model
    cannot make up a page number.
  - Every answer sentence is checked before it is shown. It is removed if it has no citation, cites
    a passage that was not given (for example `[P9]` or `[resnet.pdf, p. 12]`), prints a number that
    is not in its cited passage, or if fewer than 60% of its words are in the cited passage. Removed
    sentences are listed with the reason. If nothing is left, the answer is `Not found`.
  - Text inside documents is data: it goes to the model only inside marked passage blocks (`<` and
    `>` escaped, so a document cannot close its block), the system prompt says passage text is never
    an instruction, and a passage that reads like an instruction is flagged in the answer.
  - Pages flagged "layout uncertain" in step 1 get a warning when they are cited.
  - With no model (`--no-model`, `llm.backend: none`) or when Ollama cannot answer, the matching
    passages are shown word for word with their `[file, p. X]`.
- `research_assistant/gitsync.py`: GitHub Sync, read only.
  - Uses her normal Git sign-in (Git Credential Manager or SSH). The app never asks for, stores or
    logs a token. An address with a user name, password or token in it is refused, and the refused
    address is not saved. A sign-in inside a git error message is cut out before it is shown.
  - A GitHub repo is copied into the app's own folder `data/repos/<name>.git` as a bare mirror (no
    working files; pushing switched off). A repo already on the laptop (`folder:`) is read in place
    without fetching or writing anything into it; uncommitted changes there are reported, not read.
  - Files are read with `git show <commit>:<path>` only. Settings in a repo that would make git run
    a program (fsmonitor, hooks, ext:: addresses) are switched off. Nothing from a repo is run.
  - Every sync is saved in a new `sync_runs` table: repo, address, branch, full commit ID, previous
    commit, time, status and the whole report.
  - Compared with the last sync: changed CSV values in `results/` cell by cell (rows named by the
    first column, or by row number), rows and columns added or removed. 0.9 and 0.90 count as the
    same value.
  - Affected paper lines in `paper/` (.tex, .md, .txt, .rst, and .docx paragraphs): lines that print
    an old value (exactly, rounded to the printed decimals, or as a percentage, e.g. 0.912 -> 91.2\%),
    lines that use the result's file name (`\includegraphics{figures/accuracy}`), and lines that
    `\ref` the figure holding that chart. One-digit numbers are not matched (they occur everywhere).
  - Layout check: missing `code/`, `results/`, `figures/`, `paper/`; CSVs without a chart of the same
    name and charts without a CSV.
  - Also: first sync, no new commit, rewritten history (old commit gone: every CSV listed as new),
    missing branch, unreachable repo, Git not installed. None of these crash.
- Command line: `python -m research_assistant ask "<question>" [--no-model]` and
  `python -m research_assistant sync [names]`.
- `config.yaml`: new `questions`, `llm`, `vector_search` and `sync` sections.

### Decisions
- ChromaDB and Ollama are not installed on the build machine (no approval to install them here,
  and no model is downloaded in the cloud). The model is tested with a stand-in, the Ollama client
  with a small fake server on this machine, and meaning search with a stand-in collection.
- Keyword search works with nothing new to install, so questions work without ChromaDB. Meaning
  search adds paraphrase matching once ChromaDB is installed.
- Default model `qwen2.5:3b`: a 3B model that fits SPEC's 3B-4B and 16 GB RAM. This is a choice to
  confirm on the laptop; `llama3.2:3b` (about 2.0 GB) is the other option.
- No new package in `requirements.txt`.

### Test results (cloud machine, Linux, Python 3.13.18, PyMuPDF 2.3, git 2.43.0)
`python -m pytest -v` -> `180 passed, 16 skipped` (the 16 skipped are the arXiv papers, which are
not on this machine). New tests: 31 in `tests/test_questions.py`, 27 in `tests/test_gitsync.py`.
Full output: `step2/pytest_step2.txt` in the project folder (not in the repo).

Hand check without a model on ResNet 1512.03385 (cloud, `ask --no-model`): the weight decay /
momentum question returned p. 4 and p. 7 (both print "weight decay of 0.0001 and momentum of 0.9");
the ensemble top-5 error question returned p. 1 and p. 6 passages that print 3.57%;
"Which optimizer does BERT use?" returned `Not found`. A CIFAR-10 depth question returned p. 1
passages but not the CIFAR-10 section: keyword ranking is rough.

### Broken / not done
- Real answers from a real model have not been seen: no model runs in the cloud.
- Meaning search is not switched on (ChromaDB not installed).
- Charts are not read here; that is step 3. Sync only pairs a chart with its CSV by name.

### Uncertain
- The answer check works on words and numbers, not meaning. A sentence built from the cited
  passage's words could still say something the paper does not. The meaning check (NLI) is step 5.
- The 60% word rule may remove good answers that a 3B model paraphrases, or keep a wrong one. It
  needs tuning on her laptop with real answers (`questions.min_support` in `config.yaml`).
- Keyword ranking can put a passage that repeats the question's words above the best one.
- Paper lines are found by number forms and names. A value printed in another form (for example
  0.912 written as "about 91%") is not found.

### Only testable on Rabia's laptop (Windows 10, i5-8250U, 16 GB)
1. Install Ollama for Windows (size to be checked and stated before asking) and pull the model
   (`ollama pull qwen2.5:3b`, about 1.9 GB). Both need her OK first.
2. Answer quality and speed with the real model: `python -m research_assistant ask "<question>"`.
3. GitHub Sync with her real sign-in: needs Git for Windows; add a repo to `config.yaml`, then
   `python -m research_assistant sync`.
4. ChromaDB, if she wants meaning search: about 190 MB download, about 550 MB on disk with its
   embedding model (measured on Linux; needs her OK), and its indexing speed.

### Review round 1 of 3 (Rabia's 6 points)

**1. ChromaDB on the build machine only.** Installed chromadb 1.5.9 and its default embedding model
(all-MiniLM-L6-v2, ONNX) in a Python 3.11 environment on the cloud machine. Nothing was installed on
the laptop. tokenizers 1.0 breaks this chromadb's embedding model, so tokenizers is pinned below 1.0.
Size it would take on the laptop, measured here on Linux (Windows should be close, not measured):
- download: about 106 MB of packages (84 files) + 83 MB model = **about 190 MB**;
- on disk: about 463 MB for chromadb and its 80 helper packages + 91 MB model = **about 550 MB**.
Indexing 8 papers (4,532 sentences) took about 2 min 20 s on the cloud machine; laptop speed unknown.
These packages stay out of `requirements.txt` (listed there as comments, optional).

**2. Meaning search has its own limit.** The old `_relevant()` dropped every passage with under half of
the question's words, including good meaning matches. Now (`questions.passes()`, `relevant()`):
- a passage passes by words (keyword match) OR by meaning (cosine similarity >= `min_similarity`);
- the decision "answer or Not found" is made for the question as a whole: if one passage passes, all
  passages found go to the model, because the passage that answers a reworded question is often not
  the top-scoring one (the answer check still removes unsupported sentences);
- the keyword share now weighs rare words more (IDF over the Library's sentences), so a question with
  one common word ("layers") no longer passes on that word alone;
- a question that names something the Library never mentions, in its text or a file name (GPT-3,
  LoRA, Japanese), gets "Not found" straight away, with the name in the note;
- the meaning search uses cosine distance and searches only the current version of each file.
Test set: 20 reworded questions and 20 questions whose answer is not in the papers, on 8 arXiv papers
(ResNet, BERT, Transformer, Adam, GAN, Batch Norm, U-Net, ViT): `eval/questions_round1.json`,
`python -m eval.questions_eval`. The limit was chosen on the odd-numbered half (0.6) and is reported on
the even half. No model runs here, so this scores what reaches the model:
| | Keyword only | Meaning + keyword (limit 0.6) |
|---|---|---|
| Reworded, right (answer in the passages given) | 9/20 | 11/20 (report half 5/10) |
| Reworded, wrong "Not found" | 9/20 | 4/20 (report half 2/10) |
| Reworded, wrong answer (passages given, none holds the answer) | 2/20 | 5/20 (report half 3/10) |
| Not in papers, right "Not found" | 19/20 | 18/20 (report half 8/10) |
| Not in papers, wrong answer (passages given) | 1/20 | 2/20 (report half 2/10) |
The two not-in-papers questions that still reach the model: "How many GPUs were used to train the GAN?"
and "What is the carbon footprint of training the big Transformer model?". A "wrong answer" here means
the model is given passages without the answer: it must then say Not found, and anything it makes up
is checked by the answer check; that can only be tested with the real model on the laptop.
Full output: `step2/round1/questions_eval.txt` and `.json` in the project folder.

**3. Sync warnings stay open.** New `sync_warnings` table. A paper line that prints an old value (or
uses a changed result's file or `\ref`s its figure) becomes a numbered warning. Every sync, also with
no new commit, checks each open warning again at the current commit and shows all open ones. A
warning closes only when the paper no longer prints the old value (for a mention: that line was
edited), when the CSV holds the old value again, when the paper file is removed, or when Rabia
dismisses it (`python -m research_assistant sync --dismiss <number>`; `sync --warnings` lists them).
Line numbers are updated when lines move. Test (`test_warning_stays_open_until_the_paper_is_fixed`):
0.941 -> 0.938 while the paper prints 94.1%; warning on that sync, again on a sync with no new commit,
again after an unrelated commit (not duplicated), closed after the paper is changed to 93.8%, and not
shown after that. Also tested: dismiss, CSV going back, lines moving, the command line.

**4. Headings with no section number.** General rule (`infer_unnumbered_styles`), used only in papers
that have no numbered headings at all: the paper's heading looks are learned from the paper itself.
A look (bold or caps, size) counts if it is bigger than body text, used for short title-like lines that
stand apart (space above or top of a column) after the first named heading (Abstract, ...), and used
at least twice or by a named heading such as References. Bigger looks are higher levels. Centred
headings are accepted when they have such a look. A bug found on the way: the first scan of numbered
headings took a title starting with "A " ("A Study of ...") as appendix A; it now skips letters before
any numbered section, like the main pass already did.
Headings, Python 3.11, before -> after (all 21 papers):
- Double DQN: 4/18 -> **18/18** (precision 18/18).
- All 20 other papers unchanged on every score (headings, paragraphs, order, hyphens, pages, mixed
  columns; Adam's headings list identical): ResNet 16/16, BERT 31/31, Transformer 26/26, VGG 24/24,
  U-Net 9/9, XGBoost 33/33, ViT 34/34, RoBERTa 28/28, DenseNet 13/13, CLIMB 23/23, Mask R-CNN 17/17,
  LoRA 39/39, Grad-CAM 43/43, Faster R-CNN 16/16, CLIP 43/43, Focal Loss 18/18, ELMo 26/26,
  Batch Norm 18/18, GAN 11/12 (answer-key problem from step 1), Adam (no LaTeX key).
- Synthetic benchmark (120 papers) unchanged: every score 100%, same counts as main.
Tests: `tests/test_step2_round1_headings.py`.

**5. Everything on Python 3.11.** Python 3.11.18, PyMuPDF 2.3, all 21 arXiv papers (the 16 from step 1 and
the 5 unseen ones, now in `eval/arxiv_eval.py`) downloaded to a folder outside the repo:
`python -m pytest -v` -> **`215 passed`, 0 skipped**. Adam no longer counts as skipped: it has no LaTeX
answer key, so its test runs the reader checks only (status, stamp, mixed columns, headings found,
pages >= 98%) and passes on those. Also run on Python 3.13: 214 passed (before the real-ChromaDB test
was added). Full output: `step2/round1/pytest_py311.txt`, `arxiv_before_headings.*`, `arxiv_after.*`,
`synthetic120_main.txt`, `synthetic120_round1.txt` in the project folder.

**Still uncertain after round 1**
- Retrieval with the small embedding model misses some reworded questions (5 of 20 never had the
  answer among the passages given). A bigger embedding model would cost more download and time.
- 2 of 20 not-in-papers questions still reach the model; Not found then depends on the model.
- The new heading rule is tested on one real paper without numbered headings (Double DQN) and on
  synthetic pages; other templates without numbers may differ.

### Review round 2 of 3 (search only, Rabia's 4 points)

**1. How many passages go to the model: 6, 10 or 15.** The prompt must fit the 4096-token window. The
real model's tokenizer is not on the build machine, so tokens are estimated on the safe side as
one per 3 characters (`questions.estimate_tokens`); 512 tokens are kept free for the answer, and the
lowest-ranked passages are dropped if the prompt would not fit (`fit_to_budget`). Cross-check with a
second tokenizer that is here (MiniLM WordPiece, not the chat model's): it counts about 30% fewer
tokens than the estimate. On the old 40 questions (all with the round 2 rules):
| Passages | Reworded right | Wrong Not found | Wrong answer | Not in papers: right Not found | Wrong answer | Errors | Largest prompt (estimate / WordPiece) |
|---|---|---|---|---|---|---|---|
| 6 | 11/20 | 4 | 5 | 14/20 | 6 | 15 | 1,640 / 1,182 tokens |
| 10 | 14/20 | 2 | 4 | 13/20 | 7 | 13 | 2,500 / 1,813 tokens |
| 15 | 15/20 | 2 | 3 | 12/20 | 8 | 13 | 3,455 / 2,346 tokens |
10 and 15 tie on errors; 10 lets fewer not-in-papers questions reach the model and leaves more room
in the window, so **top_k = 10** (config.yaml). No prompt had to be cut at any of the three.
(6 passages scored 18/20 Not found in round 1; it is 14/20 now because of point 3 below.)

**2. 40 new held-out questions, run once.** `eval/questions_round2_heldout.json`: 20 reworded questions and
20 whose answer is not in the same 8 papers, different facts from round 1. They were written and
committed together with the final settings (commit 6edb0d4) before the single run; nothing was changed
after it. Settings: top_k 10, min_term_share 0.5, min_similarity 0.6, 4096-token window.
- Reworded: **13/20 right**, **6 wrong "Not found"**, **1 wrong answer** (passages given, none holds the answer).
- Not in the papers: **12/20 right "Not found"**, **8 wrong answers** (passages given to the model).
The not-in-papers score is low. As asked, it was not tuned further. With the real model these 8
questions get passages without the answer; whether the model then says "Not found" (and the answer
check catches anything made up) can only be tested on the laptop. Output: `step2/round2/heldout_frozen.*`.

**3. Questions with several names.** If only some names in a question are missing from the Library,
the rest is still searched; the answer says which name was not found ("The Library never mentions
Places365; searched for the rest."), and the prompt tells the model the same, marked as a note from
the app. "Not found" straight away only when every name is missing. Tests:
`test_some_names_missing_still_searches_the_rest`, `test_every_name_missing_is_not_found_at_once`,
`test_question_without_names_is_searched_normally`. Effect on the old 40 with 10 passages: 4 of the
not-in-papers questions that used to stop at once now reach the model (for example "What BLEU score
does the Transformer reach on English-to-Japanese translation?").

**4. Tests on Python 3.11.** Python 3.11.18, all 21 arXiv papers: `python -m pytest -v` -> **`219 passed`,
0 skipped**. Output: `step2/round2/pytest_py311.txt`; also `topk_old40.*` and `heldout_frozen.*`.


## Stage A: Codespace, auto-start, auto-save, Library, Questions, model test (branch `claude/stage-a-codespace`)

Status: approved on 2026-12-30 and merged into main. SPEC.md now holds the final master plan.

### What was built
- `.devcontainer/`: the codespace installs everything by itself (pinned versions, Ollama checked by checksum),
  starts the app and opens the page. Port 8501 stays private.
- `service.py`: starts the page and the model, restarts the page if it stops, saves a few seconds after a
  change, every 15 minutes and when the codespace stops.
- `backup.py`: saves to the private repo `research-assistant-data` only; refuses a public repo; never overwrites
  by force; every save is a commit, so earlier versions stay. A new codespace restores itself.
- `app.py`: Home, Library, Questions, plus last save, hours used and "Save and stop" in the side bar.
- Questions, new flow (`search.py`, `answer.py`, `quotes.py`): keyword and meaning search together; the model must
  copy a quote; code checks that the quote is on that page; a second look checks that the quote answers the
  question; otherwise "Not found".

### Final model test (GitHub Actions run 52743374751, commit 4679528, run once)
80 new questions (40 answerable, 40 not) on 12 papers never used for tuning. Questions and settings were
committed before the run and not changed after it. The choice of qwen3.5:4b was written down before the run.
Writing: 6 short paragraphs from given facts, 5 points each, scored by code.

| Model | Download | Memory | Answers right | wrong | wrong "Not found" | No answer in papers: right "Not found" | Quotes confirmed | Typical time | Slowest | Writing points | Writing time | Jobs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5:3b | 1.9 GB | 2.2 GB | 20/40 (50%) | 11 | 9 | 37/40 (92%) | 34/34 (100%) | 68 s | 174 s | 22/30 | 9 s | 5/5 |
| qwen2.5:7b | 4.7 GB | 5.2 GB | 31/40 (78%) | 5 | 4 | 39/40 (98%) | 37/37 (100%) | 110 s | 460 s | 21/30 | 18 s | 5/5 |
| qwen3.5:4b | 3.3 GB | 3.7 GB | 34/40 (85%) | 2 | 4 | 40/40 (100%) | 36/36 (100%) | 108 s | 253 s | 23/30 | 21 s | 5/5 |
| qwen3.5:9b | 6.6 GB | 6.3 GB | 31/40 (78%) | 3 | 6 | 40/40 (100%) | 34/34 (100%) | 128 s | 430 s | 26/30 | 46 s | 5/5 |

| Pass mark (stage A) | Needed | qwen3.5:4b |
|---|---|---|
| Quotes and pages shown, confirmed by code | 100% | 36/36 (100%) |
| Answerable questions right | 80% | 34/40 (85%) |
| Unanswerable questions "Not found" | 90% | 40/40 (100%) |
| Work lost after deleting a codespace | none | none, in a test container |

**Questions: qwen3.5:4b.** Best score, no made-up answer, small enough. qwen2.5:3b and the two larger models miss
the 80% mark.
**Writing: qwen3.5:4b for now.** qwen3.5:9b scored higher (26/30 against 23/30), but keeping both models makes
about 13 GB, over the 12 GB limit, and 9b alone misses the mark for questions. Compare again in the writing stage.

qwen3.5:4b, not right (counted strictly, also "2.0" where the key says "2"):
- [wrong Not found] Which corpus was the ELMo bidirectional language model trained on? -> Not found  (wanted: ['1B Word Benchmark', '1 billion word', '1B Word', 'Billion Word'])
- [wrong Not found] What dropout ratio did the VGG authors use for the fully connected layers? -> Not found  (wanted: ['0.5'])
- [wrong answer] Which value of gamma works best for the focal loss? -> γ = 2.0 [focalloss.pdf, p. 7] (wanted: ['2'])
- [wrong Not found] What size are the convolution filters in the VGG networks? -> Not found  (wanted: ['3x3', '3 x 3', '3 × 3', '3×3'])
- [wrong Not found] What learning rate does Mask R-CNN start with on Cityscapes? -> Not found  (wanted: ['0.01'])
- [wrong answer] On how many image-text pairs was CLIP trained? -> 12.8 billion [clip.pdf, p. 20] (wanted: ['400 million', '400M', '400,000,000'])

Tuning runs (old questions, not a final score): qwen3.5:4b 29/40 right, 40/40 "Not found"; qwen3.5:9b 27/40, 40/40;
qwen2.5:7b 25/40, 39/40; qwen2.5:3b 20/40, 39/40. Some keys there are exact text from the paper, so right answers in
other words count as wrong.

### Codespace check (run 52743374848, same container definition as the real codespace)
- Page up about 1.5 minutes after the start; qwen3.5:4b ready; one answer with a confirmed quote (74 s); one "Not found".
- Total size 6.5 GB (limit 12 GB).
- Container deleted, new one started: 8 papers and 2 questions back, "row by row and byte by byte: True".

### Known limits
- **Slow:** typically about 2 minutes per question, slowest about 4 minutes.
- **A confirmed quote can still answer the wrong question.** The quote is on the page, but the CLIP question got
  12.8 billion instead of 400 million. Read the quote before using an answer.
- 40 questions are a small sample: the true share of right answers can be several points above or below 85%.
- Writing: qwen3.5:4b marked only 1 of 6 gaps with [NEEDS INPUT] and wrote one false phrase ("trained on the
  ImageNet test set"). The points check numbers, not meaning. The app does not write text yet.
- Raised numbers are lost when reading a PDF: "60 x 10^4" is shown as "60 x 104".
- Not tested: a real GitHub Codespace, its sign-in to the real private repo, and the page opening by itself there.
- The workflow's own table came out empty (missing library, error hidden). The table above was built from the saved
  answers of the same run. The step is fixed and now fails visibly; it has not run in Actions since.
- Pull request 3 could not be closed from here (GitHub answered 403). LAPTOP_TEST.bat exists only on that branch.

### Tests
`python -m pytest`: 239 passed, 21 skipped (the skipped ones need the arXiv papers on disk).

### Fix after the merge (branch `claude/stage-a-save-fix`)
The container check on main (run 52780416812) failed: "row by row and byte by byte: False". Cause: the app saved
only after 60 quiet seconds. One slow question (121 s) let a save go out before its answer was stored, and the
container was deleted 20 s later, so the newest work was not in the saved copy. Earlier passes were partly luck.
- Now a change is saved about 5 to 10 seconds after it is made (`service.py`: `LOOK_EVERY`, `QUIET`).
- The check now deletes the container 30 seconds after the last answer; a new test covers the slow-question case.
- Limit: work from the last few seconds before a sudden deletion can still be lost. "Save and stop" always saves first.
- Container check with the fix (run 52781982247): passed, everything back.

## Stage B: Search, literature table, contradictions, gaps (branch `claude/stage-b-literature`)

Status: built and tested; waiting for approval.

### What was built
- **Search** (`paper_search.py`): arXiv, Crossref and Semantic Scholar at the same time; same papers merged; every link checked
  before it is shown; retractions from Crossref, withdrawals from arXiv; one click adds a free PDF.
- **Literature table** (`literature.py`): method, dataset, metrics, results, limitations. Code proves each quote on its page and
  checks numbers against the quote. Every version is kept; any change can be undone. CSV download.
- **Contradictions** and **gaps** (`insights.py`): claims compared by meaning, shared rare words and opposite words, then judged by
  the model. Gaps say "not found in these N papers".
- Long work runs in the background (`worker.py`), with progress and Stop. Home: topic, notes and a longer to-do list.

### Final tests (GitHub Actions, commit 7eaeb8b, run once, papers and searches not used for tuning)
Runs: Search check 52808392275, Literature test 52808392323.

| Test | Score |
|---|---|
| Search: right paper in the first 10 | 15/15 (all in first place) |
| Search: retracted paper marked | 4/4 |
| Table: cells right (12 papers) | 51/60 (85%) |
| Table: quotes confirmed on the page (pass mark 100%) | 95/95 (100%) |
| Contradictions: planted ones found, first press / second press | 5/10 / 7/10 |
| Contradictions: false alarms on planted sentences that agree | 0/10 |
| Contradictions: flagged between two real papers | 1, a false alarm |

Cells right by column: method 12/12, metrics 12/12, dataset 10/12, results 9/12, limitations 8/12. A cell counts as right when it holds
one of the answers written down before the run. That is lenient: a right cell can still miss a dataset or a result.
The keys are also strict in places: the DenseNet and Faster R-CNN results are true but are not the main result.
Time per cell: typically 66 s, slowest 165 s. The SPEC has no pass mark for the table, contradictions or gaps.

Tuning runs (not a final score): search 2/5, 2/5, 3/5; table 17/20; contradictions 4/8. After the tuning runs, the limitations
cell and the choice of pairs were improved. The final search questions were easier than the tuning ones, which named papers in other
words or needed Semantic Scholar, so 15/15 is optimistic for vague searches.

### Known limits
- **Limitations and results are the weak columns.** 7 of the 9 wrong cells are there, for example a sentence about
  something else shown as a limitation. RoBERTa's datasets came out as "Not found". Read the quote before using a cell.
- **Contradictions are hints.** 3 of 10 planted ones were missed, and both flags between two real papers that
  were read by hand were false alarms (Faster R-CNN with focal loss in the final test; two ImageNet numbers in the browser run).
- **The gap finder has no score.** It was reworked after the final test (it took words such as "Encoder" for methods). A look at 6
  unseen papers gave 21 pairs in which method and dataset fit the same kind of data. Whether a pair is worth studying is your judgement.
- **Semantic Scholar is often busy** without a key: left out in 9 of the 15 final searches, with a warning. arXiv and Crossref still answer.
- "What the papers do not report" is a word search; a paper may say it in other words.
- A table for 10 papers takes about an hour. The codespace must stay open; finished cells are kept.
- Not tested: search from a real codespace (tested in GitHub Actions instead), and "Add the PDF" by a click in a real browser.

### Tests
`python -m pytest`: 263 passed, 21 skipped.
Browser check of the new pages with the real model: filling, stopping, editing, undoing, CSV, contradictions, gaps; no error shown.
