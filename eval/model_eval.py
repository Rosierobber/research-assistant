"""Ask real models real questions and score the answers, exactly as the app does it.

    python -m eval.model_eval --papers DIR --work DIR --questions FILE --models qwen2.5:3b ... --out DIR

- Answerable question: right only if the answer text itself holds the key (one of the accepted
  spellings) and the quote comes from the right paper.
- Question without an answer in the papers: right only if the app says "Not found".
- Every quote shown is checked again here against the PDF file, without the app's code.
Each answer is saved as soon as it is there, so a stopped run goes on where it was.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import unicodedata
from pathlib import Path

from research_assistant.answer import ask_library
from research_assistant.ingest import ingest_paths
from research_assistant.llm import OllamaLLM
from research_assistant.search import open_search
from research_assistant.store import Store


def plain(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().replace("\u2212", "-").replace(",", "")
    return re.sub(r"\s+", " ", text)


def has_key(answer: str, keys: list[str]) -> bool:
    """The key as a whole word or number: 4 is not found in 40, 0.4 or 4.5."""
    a = plain(answer)
    a2 = a.replace("-", " ")
    for k in keys:
        k1 = plain(k)
        for text, key in ((a, k1), (a2, k1.replace("-", " "))):
            if re.search(r"(?<![\w.])" + re.escape(key) + r"(?![\w]|\.\d)", text):
                return True
    return False


def quote_on_page(pdf: Path, page: int, quote: str) -> bool:
    import pymupdf
    keep = lambda t: re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", t).lower())
    with pymupdf.open(str(pdf)) as doc:
        here = keep(doc[page - 1].get_text())
        after = keep(doc[page].get_text()) if page < doc.page_count else ""
    q = keep(quote)
    return q in here or any(q[:i] in here and q[i:] in after for i in range(8, len(q) - 7))


def items(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = [dict(q=x["q"], keys=x.get("keys") or [x["key"]], file=x["file"]) for x in data["answerable"]]
    return out + [dict(q=q, keys=None, file=None) for q in data["unanswerable"]]


def grade(item: dict, ans, papers: Path) -> dict:
    shown = ans.status == "answered"
    ok_quote = quote_on_page(papers / ans.file_name, ans.page, ans.quote) if shown else None
    if ans.status == "error":
        result = "error"
    elif item["keys"] is None:
        result = "right" if not shown else "made up an answer"
    elif not shown:
        result = "wrong Not found"
    else:
        result = "right" if has_key(ans.text, item["keys"]) and ans.file_name == item["file"] else "wrong answer"
    return dict(question=item["q"], answerable=item["keys"] is not None, keys=item["keys"], file=item["file"],
                result=result, status=ans.status, answer=ans.text, quote=ans.quote, source=ans.label,
                quote_confirmed=ok_quote, seconds=ans.seconds, trace=ans.trace)


def summary(rows: list[dict]) -> dict:
    a, u = [r for r in rows if r["answerable"]], [r for r in rows if not r["answerable"]]
    shown = [r for r in rows if r["quote_confirmed"] is not None]
    secs = [r["seconds"] for r in rows if r["seconds"] > 0.5]
    return {"answerable": len(a), "answerable_right": sum(r["result"] == "right" for r in a),
            "answerable_not_found": sum(r["result"] == "wrong Not found" for r in a),
            "answerable_wrong": sum(r["result"] == "wrong answer" for r in a),
            "unanswerable": len(u), "unanswerable_right": sum(r["result"] == "right" for r in u),
            "quotes_shown": len(shown), "quotes_confirmed": sum(r["quote_confirmed"] for r in shown),
            "errors": sum(r["result"] == "error" for r in rows),
            "seconds_typical": round(statistics.median(secs), 1) if secs else 0,
            "seconds_slowest": round(max(secs), 1) if secs else 0}


def run_model(model: str, qs: list[dict], store: Store, search, papers: Path, out: Path, settings: dict) -> list[dict]:
    log = out / f"answers_{re.sub(r'[^A-Za-z0-9.]', '_', model)}.jsonl"
    rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    done = {r["question"] for r in rows}
    llm = OllamaLLM(model=model, timeout_seconds=900)
    for item in qs:
        if item["q"] in done:
            continue
        row = grade(item, ask_library(item["q"], store, search, llm, settings), papers)
        rows.append(row)
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{model} {len(rows)}/{len(qs)} [{row['result']}] {row['seconds']}s {row['question'][:70]} -> "
              f"{row['answer'][:90]}", flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--questions", required=True, type=Path, nargs="+")
    ap.add_argument("--models", required=True, nargs="+")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--every", type=int, default=1, help="use every n-th question (tuning only)")
    ap.add_argument("--set", nargs="*", default=[], help="settings, e.g. passages=6 double_check=0 (tuning only)")
    args = ap.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    settings = {k: int(v) for k, v in (s.split("=") for s in args.set)}
    qs = [q for f in args.questions for q in items(f)][:: args.every]
    with Store(args.work / "library.sqlite") as store:
        for r in ingest_paths(store, [args.papers]):
            if r.status not in ("ok", "unchanged", "duplicate"):
                print(r.line())
        search, note = open_search(store, args.work / "index")
        if note:
            print("WARNING:", note)
        if search.index:
            print("papers indexed now:", search.index.refresh())
        result = {}
        for model in args.models:
            result[model] = summary(run_model(model, qs, store, search, args.papers, args.out, settings))
            (args.out / "summary.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
            print(model, result[model], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
