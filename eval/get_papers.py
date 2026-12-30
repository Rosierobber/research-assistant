"""Download the public test papers: python -m eval.get_papers FOLDER [tuning] [final]"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path


def get(folder: Path, sets: list[str]) -> None:
    listing = json.loads(Path(__file__).with_name("papers.json").read_text(encoding="utf-8"))
    folder.mkdir(parents=True, exist_ok=True)
    for s in sets or ["tuning", "final"]:
        for name, aid in listing[s].items():
            target = folder / f"{name}.pdf"
            if target.exists():
                continue
            url = f"https://storage.googleapis.com/arxiv-dataset/arxiv/arxiv/pdf/{aid.split('.')[0]}/{aid}.pdf"
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
            if not data.startswith(b"%PDF"):
                raise RuntimeError(f"{url} did not give a PDF")
            target.write_bytes(data)


if __name__ == "__main__":
    get(Path(sys.argv[1]), sys.argv[2:])
