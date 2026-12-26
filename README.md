# Research assistant (offline)

Offline Windows research app. The plan is in `SPEC.md`; progress is in `PROGRESS.md`.
This public repo holds code only: no papers, results, writing samples, voice notes, databases,
models or keys (see `.gitignore`).

## Setup (Windows, Python 3.11)
```
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
```

## Read PDFs into the Library
```
python -m research_assistant read "C:\path\to\papers"
```
The database goes to `data/library.sqlite` (set in `config.yaml`). PDFs are only read, never changed.

## Ask the Library (step 2)
```
python -m research_assistant ask "What weight decay does ResNet use?"
python -m research_assistant ask --no-model "What weight decay does ResNet use?"
```
Every answer sentence ends with `[file, p. X]` (PDF page index, first page = 1). If the Library has
nothing that fits, the answer is `Not found`. `--no-model` (or `llm: backend: none`) shows the matching
passages word for word. The model runs only on this computer through Ollama.

## GitHub Sync (step 2, read only)
List paper repos in `config.yaml` under `sync: repos:` (plain address, never a token), then:
```
python -m research_assistant sync
```
Git uses your normal sign-in. The app keeps its own read-only copy in `data/repos/`, records the
commit ID, and shows changed CSV values in `results/` and the paper lines in `paper/` that print an
old value or use the changed result. It never changes your files.

A paper line that still prints an old value stays as an open warning on every sync until the paper is
corrected. `sync --warnings` lists them; `sync --dismiss <number>` closes one by hand.

## Laptop test (Windows)
Double-click `LAPTOP_TEST.bat`. It checks Python 3.11, Git and Ollama, shows what it will download
(about 2.2 GB) and asks Y or N first, then asks 20 questions with the real model and writes
`laptop_test_result.txt`. Run it again to continue where it stopped. It works only inside this folder
(the language model itself is kept by Ollama in its own model folder).
