"""Command line: python -m research_assistant read | ask | sync"""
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
    ak = sub.add_parser("ask", help="answer a question from the Library, with [file, p. X]")
    ak.add_argument("question", help="the question, in quotes")
    ak.add_argument("--no-model", action="store_true", help="show matching passages only, without the model")
    sy = sub.add_parser("sync", help="read paper repos from GitHub (read only)")
    sy.add_argument("names", nargs="*", help="repo names from config.yaml (default: all)")
    sy.add_argument("--dismiss", type=int, metavar="NUMBER", help="close an open warning by its number")
    sy.add_argument("--warnings", action="store_true", help="list open warnings without syncing")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.command == "ask":
        return _ask(cfg, args.question, args.no_model)
    if args.command == "sync":
        return _sync(cfg, args.names, args.dismiss, args.warnings)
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


def _ask(cfg, question: str, no_model: bool) -> int:
    from .answer import ask_library
    from .llm import make_llm
    from .questions import ask
    from .retrieval import KeywordRetriever
    from .search import open_search

    with Store(cfg.database) as store:
        if no_model or make_llm(cfg.llm) is None:
            print(ask(question, KeywordRetriever(store), None, cfg.questions).render())
            return 0
        search, note = open_search(store, cfg.path(cfg.vector_search["path"]), bool(cfg.vector_search.get("enabled")))
        if note:
            print("Note:", note)
        if search.index is not None:
            search.index.refresh()
        settings = dict(cfg.answers, context_tokens=int(cfg.llm["context_tokens"]), folders=(cfg.papers_dir,))
        answer = ask_library(question, store, search, make_llm(cfg.llm), settings)
    print(answer.render())
    return 1 if answer.status == "error" else 0


def _sync(cfg, names: list[str], dismiss: int | None = None, list_only: bool = False) -> int:
    from .gitsync import SyncError, dismiss_warning, open_warnings, repos_from_config, sync_repo

    if dismiss is not None:
        with Store(cfg.database) as store:
            ok = dismiss_warning(store, dismiss)
        print(f"Warning #{dismiss} dismissed." if ok else f"No open warning #{dismiss}.")
        return 0 if ok else 2
    if list_only:
        with Store(cfg.database) as store:
            ws = open_warnings(store)
        if not ws:
            print("No open warnings.")
        for w in ws:
            where = "; ".join(f"line {n}: {t}" for n, t in w["current_lines"]) or w["line_text"]
            print(f"#{w['warning_id']} [{w['repo_name']}] {w['paper_file']} {where}\n  - {w['reason']}")
        return 0

    try:
        repos = repos_from_config(cfg.sync)
    except SyncError as exc:
        print(exc)
        return 2
    if names:
        unknown = [n for n in names if n not in {r.name for r in repos}]
        if unknown:
            print(f"Not in config.yaml: {', '.join(unknown)}")
            return 2
        repos = [r for r in repos if r.name in names]
    if not repos:
        print("No repos in config.yaml (sync: repos:).")
        return 2
    failed = 0
    with Store(cfg.database) as store:
        for repo in repos:
            report = sync_repo(store, repo, cfg.path(cfg.sync.get("cache_dir", "data/repos")))
            print(report.render())
            failed += report.status == "error"
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
