# Progress

Build order is in SPEC.md. Each step stops for Rabia's approval.

## Step 1: Core and PDF reader (branch `claude/step-1-core-pdf-reader-3gql9v`)

Status: built, waiting for approval. The arXiv check could not run here (see below).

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
`python -m pytest -v` -> `65 passed, 3 skipped`. The 3 skipped tests are the arXiv papers.

`python -m eval.synthetic_eval --papers 80` (synthetic papers with an exact answer key; 60 laid out
by the test factory, 20 by MuPDF's own HTML layout engine with justified text):
- paragraphs exactly right: 1746/1748 (99.9%)
- headings exactly right: 788/788
- line-end hyphens right: 2190/2190
- reading order (adjacent paragraphs): 1668/1668
- sentence page numbers vs raw page text: 6920/6920

### Broken / not done
- arXiv check NOT run: this cloud machine is not allowed to reach arxiv.org (proxy refused it).
  So there are no measured numbers on 1512.03385, 1810.04805, 1706.03762 yet.
- Branch not pushed: GitHub refused access (Claude GitHub App not connected for this repo).

### Uncertain
- The synthetic scores are high partly because the reader was tuned on these layouts. Real papers
  have equations, tables, figure labels and footnotes; expect lower scores there.
- Text inside tables and vector figures (e.g. labels in an architecture diagram) currently flows
  into the chunk text. Tables and figures are build step 3.
- Footnotes are kept in the text where they appear on the page.
- 2 of 1748 synthetic paragraphs were wrongly joined across a page break when the paragraph ended
  exactly at the full line width; there is no visual clue in that case.
- The arXiv test thresholds (headings >= 90%, order >= 95%, pages >= 98%, hyphens >= 90%) are first
  guesses and have never run.

### Only testable on Rabia's laptop (Windows 10, i5-8250U, 16 GB)
1. Install and run the tests on Windows (paths, PyMuPDF wheel for Windows).
2. The arXiv evaluation (needs internet; downloads about 5-10 MB, asks first):
   `python -m eval.arxiv_eval --download` then `python -m pytest -m arxiv -v`.
3. Speed on her own PDF folder (here: an 8-page synthetic paper reads in about 0.1 s).
