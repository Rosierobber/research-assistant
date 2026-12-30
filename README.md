# Research assistant

An AI research assistant for one person. It runs in GitHub Codespaces, so nothing is installed on your laptop. It uses
free tools only. The plan is in `SPEC.md`; what is done, with test scores, is in `PROGRESS.md`.

## First time (once)

1. Make the private repo for your saves: open
   [this link](https://github.com/new?name=research-assistant-data&visibility=private), check that **Private** is chosen,
   and press **Create repository**. The name must be `research-assistant-data`.
2. Open the app: [start a codespace](https://codespaces.new/Rosierobber/research-assistant). When GitHub asks for access
   to `research-assistant-data`, press **Authorize**. Then press **Create codespace**.
3. Wait. The page opens by itself after a few minutes, and shows how far the language model download is.

## Every day

- Open your codespace again from [github.com/codespaces](https://github.com/codespaces). The page opens by itself. If it
  does not, open the **Ports** tab at the bottom and press the globe next to "Research assistant".
- **Home**: write your topic and notes, and see what is done and what is next.
- **Search**: finds papers in arXiv, Crossref and Semantic Scholar. Only your search words are sent out. Every link is checked
  first, and papers known to be retracted are marked in red. One click adds a free PDF to your Library.
- **Library**: add PDFs. **Questions**: ask. Every answer has a quote, and code has checked that the quote is on that
  page. If your papers do not state it, the answer is "Not found".
- **Literature**: a table of method, dataset, metrics, results and limitations, each with a quote and its page. You can change
  any cell and undo it. Next to it: possible contradictions between papers, and gaps ("not found in these N papers"). This
  takes one to two minutes per cell and runs in the background; keep the codespace open.
- Your work is saved to your private repo every 15 minutes, a few seconds after each change, and with **Save now**. A
  new codespace gets everything back.
- When you finish, press **Save and stop** and follow the link. The side bar shows the hours used this month.

This public repo holds code only. Papers, drafts, results and keys never go here.

## How it works

```mermaid
flowchart TD
  A[Topic and my notes] --> B[Search real papers]
  B --> C[Read PDFs and images]
  C --> D[Literature table, contradictions, gaps]
  D --> E[Code and Kaggle results from GitHub]
  E --> F[Fact sheet: every number has a source]
  F --> G[Write one section]
  G --> H{Check numbers, claims, figures, similarity}
  H -- problem, max 3 tries --> G
  H -- still failing --> I[Flag for me]
  H -- pass --> J[I edit and approve]
  I --> J
  J --> K{More sections?}
  K -- yes --> G
  K -- no --> L[Full final check]
  L -- problem --> I
  L -- pass --> M[Export Word, LaTeX and report]
```

Built so far: stage A (codespace, saving, Library, Questions) and stage B (search, literature table, contradictions, gaps). The other stages are listed in `SPEC.md`.

## For developers

- `.devcontainer/` installs (`install.sh`) and starts (`start.sh`) everything.
- `research_assistant/service.py` runs the page (`app.py`), Ollama, saving and the hours counter.
- `research_assistant/answer.py` is the question flow, `quotes.py` the proof that a quote is on its page, `search.py` the
  search, `backup.py` saving and restoring.
- `python -m pytest` runs the tests. GitHub Actions also builds the real container (`codespace.yml`) and compares
  language models (`model-test.yml`, started by a change to `eval/model_test_request.json`).
- Command line: `python -m research_assistant read | ask | sync`.
