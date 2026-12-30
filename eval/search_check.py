"""Live check of paper search against the real services: python -m eval.search_check tuning|final"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from research_assistant import paper_search as ps


def main(part: str) -> None:
    data = json.loads(Path(__file__).with_name("search_questions.json").read_text(encoding="utf-8"))
    hits = shown = left = 0
    busy: dict[str, int] = {}
    slow = []
    for item in data[part]:
        start = time.time()
        f = ps.find_papers(item["q"])
        slow.append(time.time() - start)
        at = next((i for i, r in enumerate(f.records[:10], 1) if r.doi in item["want"] or r.arxiv_id in item["want"]), 0)
        hits, shown, left = hits + bool(at), shown + len(f.records), left + f.left_out
        for p in f.problems:
            busy[p.split(" was left")[0][:60]] = busy.get(p.split(" was left")[0][:60], 0) + 1
        print(f"{'FOUND at ' + str(at) if at else 'MISSING'} | {item['q']} | {len(f.records)} records, {f.left_out} left out, "
              f"{slow[-1]:.0f} s | {f.problems}", flush=True)
        for r in f.records[:3]:
            print("     ", r.title[:80], "|", r.year, "|", r.url, "|", r.found_in, "|", r.retraction)
        time.sleep(3)
    marked = 0
    for item in data[part + "_retracted"]:
        f = ps.find_papers(item["q"])
        r = next((r for r in f.records if r.doi == item["doi"]), None)
        marked += bool(r and r.retraction == ps.RETRACTED)
        print("RETRACTED PAPER:", item["q"][:60], "->", (r.retraction, r.retraction_note) if r else "not in the results", f.problems)
        time.sleep(3)
    pdf = ps.get_pdf(ps.Record("x", pdf_url="https://arxiv.org/pdf/1505.04597"))
    print("PDF download:", len(pdf), "bytes")
    print(f"SUMMARY {part}: right paper in the first 10: {hits}/{len(data[part])}; retracted papers marked: {marked}/"
          f"{len(data[part + '_retracted'])}; records shown {shown}, left out for a dead link {left}; "
          f"typical time {sorted(slow)[len(slow) // 2]:.0f} s; services left out: {busy}")


if __name__ == "__main__":
    main(sys.argv[1])
