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
