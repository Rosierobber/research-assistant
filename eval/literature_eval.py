"""Test of the literature table, contradictions and gaps with the real model.

    python -m eval.literature_eval tuning|final table 0 4       part 0 of 4 of the papers
    python -m eval.literature_eval tuning|final contradictions
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

from eval.get_papers import get
from eval.model_eval import quote_on_page
from research_assistant import insights, literature
from research_assistant.config import load_config
from research_assistant.ingest import ingest_paths
from research_assistant.llm import make_llm
from research_assistant.search import open_search
from research_assistant.store import Store
from research_assistant.textmatch import compact

KEYS = json.loads(Path(__file__).with_name("literature_questions.json").read_text(encoding="utf-8"))


def right(cell, key: dict) -> bool:
    if cell.status == "not_found":
        return key["none_ok"]
    text = compact(" ".join(f"{p.value} {p.quote}" for p in cell.points))
    return cell.status == "found" and any(compact(k) in text for k in key["keys"])


def run_table(part: str, store: Store, search, llm, papers: Path, i: int, n: int) -> None:
    ids = {r["file_name"][:-4]: r["doc_id"] for r in store.conn.execute("SELECT * FROM documents")}
    ok = shown = proven = total = 0
    secs, by = [], {f: [0, 0] for f in literature.FIELDS}
    for name in sorted(KEYS[part])[i::n]:
        for f in literature.FIELDS:
            c = literature.fill_cell(store, search, llm, ids[name], f)
            literature.save_cell(store, c)
            good = right(c, KEYS[part][name][f])
            ok, total = ok + good, total + 1
            by[f][0] += good
            by[f][1] += 1
            secs.append(c.seconds)
            print(f"{'RIGHT' if good else 'WRONG'} | {name} | {f} | {c.status} | {c.seconds} s {c.note}", flush=True)
            for p in c.points:
                shown += 1
                real = quote_on_page(papers / f"{name}.pdf", p.page, p.quote)
                proven += real
                print(f"     {'' if real else 'QUOTE NOT ON PAGE '}{p.value} | {p.pages} | {p.quote[:220]}", flush=True)
    print("TABLE", json.dumps(dict(right=ok, cells=total, by=by, quotes=shown, quotes_on_page=proven,
                                   typical_seconds=statistics.median(secs), slowest=max(secs))))
    if n == 1:
        for x in insights.find_gaps(store, llm):
            print("GAP", x["method"], "|", x["dataset"])


def planted_pdf(part: str, target: Path) -> None:
    import pymupdf
    with pymupdf.open() as doc:
        lines = [s for _, s in KEYS["planted_" + part]]
        for k in range(0, len(lines), 7):
            page = doc.new_page()
            y = 80
            if k == 0:
                page.insert_text((60, 60), "Short Notes on Earlier Findings", fontsize=18)
                y = 110
            for s in lines[k:k + 7]:
                page.insert_textbox((60, y, 540, y + 60), s, fontsize=11)
                y += 75
        doc.save(str(target))


def run_contradictions(part: str, store: Store, search, llm, papers: Path) -> None:
    truth = {compact(s): bool(x) for x, s in KEYS["planted_" + part]}
    for press in (1, 2):
        start = time.time()
        n = insights.find_contradictions(store, search.index.embed, llm)
        pairs = insights.pairs_now(store)
        flagged = [p for p in pairs if p["verdict"] == "contradict"]
        hit, false, others = set(), set(), []
        for p in flagged:
            planted = [compact(s["quote"]) for s in p["sides"] if compact(s["quote"]) in truth]
            if not planted:
                others.append(p)
            for q in planted:
                (hit if truth[q] else false).add(q)
        seen = {compact(s["quote"]) for p in pairs for s in p["sides"]} & set(truth)
        print("CONTRADICTIONS", json.dumps(dict(
            press=press, compared=n, planted_found=len(hit), planted=sum(truth.values()), planted_compared=sum(truth[q] for q in seen),
            false_alarms=len(false), controls=len(truth) - sum(truth.values()), flagged_between_real_papers=len(others),
            minutes=round((time.time() - start) / 60, 1))), flush=True)
    ids = {r["doc_id"]: r["file_name"] for r in store.conn.execute("SELECT * FROM documents")}
    for p in pairs:
        print(p["verdict"], p["similarity"], "|", p.get("a_says"), "|", p.get("b_says"))
        for s in p["sides"]:
            real = quote_on_page(papers / ids[s["paper"]], s["page"], s["quote"])
            print(f"     {'' if real else 'QUOTE NOT ON PAGE '}{ids[s['paper']]} {s['pages']} | {s['quote'][:260]}")


def main() -> None:
    part, what = sys.argv[1:3]
    cfg = load_config("config.yaml")
    work = Path("literature_work")
    papers = work / f"papers_{part}"
    get(papers, [part])
    if what == "contradictions":
        planted_pdf(part, papers / "planted.pdf")
    with Store(work / f"{part}_{what}.sqlite") as store:
        for r in ingest_paths(store, [papers], cfg.pdf):
            assert r.status in ("ok", "unchanged"), r.line()
        search, note = open_search(store, work / f"index_{part}_{what}")
        assert search.index is not None, note
        search.index.refresh()
        insights.prepare(store)
        llm = make_llm(cfg.llm)
        if what == "table":
            run_table(part, store, search, llm, papers, *map(int, sys.argv[3:5]))
        else:
            run_contradictions(part, store, search, llm, papers)


if __name__ == "__main__":
    main()
