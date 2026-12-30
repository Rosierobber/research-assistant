"""Checks a real container made from .devcontainer. Run by .github/workflows/codespace.yml.

    python -m eval.codespace_check first     add papers, ask the real model, save
    python -m eval.codespace_check second    in a new container: is everything back?
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import time
import urllib.request

from eval.get_papers import get
from research_assistant import history
from research_assistant.answer import ask_library
from research_assistant.backup import _tables
from research_assistant.config import load_config
from research_assistant.ingest import ingest_paths
from research_assistant.llm import make_llm
from research_assistant.search import open_search
from research_assistant.service import Status, make_backup, read_save_record
from research_assistant.store import Store

CFG = load_config("config.yaml")


def wait(part: str, minutes: float) -> str:
    end = time.time() + minutes * 60
    while time.time() < end:
        s = Status(CFG.data_dir / "status.json").read().get(part, {})
        if s.get("state") == "ready":
            return s["text"]
        time.sleep(3)
    raise SystemExit(f"FAILED: {part} was not ready after {minutes} minutes: {s}")


def fingerprint() -> str:
    """Every row of every table, and every PDF."""
    h = hashlib.sha256()
    conn = sqlite3.connect(CFG.database)
    for t in sorted(_tables(conn)):
        for row in sorted(map(repr, conn.execute(f'SELECT * FROM "{t}"'))):
            h.update(f"{t}{row}".encode())
    for f in sorted(CFG.papers_dir.glob("*.pdf")):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


def main() -> None:
    with urllib.request.urlopen("http://127.0.0.1:8501/_stcore/health") as r:
        print("page:", r.read().decode())
    print("restore:", wait("restore", 2))
    if sys.argv[1] == "first":
        start = time.time()
        print("model:", wait("model", 20), f"after {time.time() - start:.0f} s")
        get(CFG.papers_dir, ["tuning"])
        with Store(CFG.database) as store:
            for r in ingest_paths(store, [CFG.papers_dir], CFG.pdf):
                print(r.line())
            search, note = open_search(store, CFG.path(CFG.vector_search["path"]))
            assert not note, note
            search.index.refresh()
            for q in ("What weight decay and momentum does the ResNet paper use?", "How many layers does GPT-3 have?"):
                a = ask_library(q, store, search, make_llm(CFG.llm), CFG.answers)
                history.add(store, a)
                print("---", q, f"({a.seconds} s)\n" + a.render())
            assert a.status == "not_found"
        # the service saves by itself about a minute after the last change
        end = time.time() + 300
        while time.time() < end and not (make_backup(CFG).work / "manifest.json").exists():
            time.sleep(5)
        time.sleep(20)
        print("auto-save:", read_save_record(CFG))
        assert read_save_record(CFG).get("saved_at") and not read_save_record(CFG).get("problem")
        with open("/private/fingerprint.json", "w") as fh:
            json.dump(fingerprint(), fh)
    else:
        with open("/private/fingerprint.json") as fh:
            same = json.load(fh) == fingerprint()
        print("everything is back, row by row and byte by byte:", same)
        if not same:
            raise SystemExit("FAILED: work was lost")
        with Store(CFG.database) as store:
            search, note = open_search(store, CFG.path(CFG.vector_search["path"]))
            print("search index rebuilt for", search.index.refresh(), "papers;", history.count(store), "questions kept")


if __name__ == "__main__":
    main()
