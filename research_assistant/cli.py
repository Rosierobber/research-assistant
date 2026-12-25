"""Command line: python -m research_assistant read <files or folders>"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from .config import load_config
from .ingest import ingest_paths
from .store import Store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="research_assistant", description="Offline research assistant")
    parser.add_argument("--config", default="config.yaml", help="path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    rd = sub.add_parser("read", help="read PDFs into the Library")
    rd.add_argument("paths", nargs="*", help="PDF files or folders (default: library_folders in config)")
    rd.add_argument("--force", action="store_true", help="read again even if the file has not changed")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.command == "read":
        paths = args.paths or [str(f) for f in cfg.library_folders]
        if not paths:
            print("No files given and no library_folders in config.yaml.")
            return 2
        with Store(cfg.database) as store:
            reports = ingest_paths(store, paths, cfg.pdf, force=args.force)
        for r in reports:
            print(r.line())
            if r.layout_uncertain_pages:
                print(f"  WARNING: layout uncertain on page(s) {r.layout_uncertain_pages} of {r.path}; "
                      "the reading order there may be wrong. Check those pages before using them.")
        counts = Counter(r.status for r in reports)
        print("Summary: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
        print(f"Database: {Path(cfg.database)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
