"""Joins the results of all jobs into one table."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def build(folder: Path) -> str:
    from eval.model_eval import summary
    by: dict[str, list[dict]] = {}
    for f in sorted(folder.rglob("result.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        by.setdefault(r["job"]["variant"], []).append(r)
    lines = ["| Model | Download | Memory | Answers right | wrong | wrong \"Not found\" | No answer in papers: right "
             "\"Not found\" | Quotes confirmed | Typical time | Slowest | Writing points | Writing time | Jobs |",
             "|" + "---|" * 13]
    detail = []
    for name, parts in by.items():
        rows = [x for p in parts for x in p["rows"]]
        s = summary(rows)
        w = next((p["writing"] for p in parts if p.get("writing")), [])
        points = f"{sum(x['total'] for x in w)}/{5 * len(w)}" if w else "-"
        secs = f"{sum(x['seconds'] for x in w) / len(w):.0f} s" if w else "-"
        share = lambda a, b: f"{a}/{b} ({100 * a / b:.0f}%)" if b else "-"
        lines.append(f"| {name} | {parts[0]['model_bytes'] / 1e9:.1f} GB | {max(p['memory_bytes'] for p in parts) / 1e9:.1f} GB "
                     f"| {share(s['answerable_right'], s['answerable'])} | {s['answerable_wrong']} | {s['answerable_not_found']} "
                     f"| {share(s['unanswerable_right'], s['unanswerable'])} | {share(s['quotes_confirmed'], s['quotes_shown'])} "
                     f"| {s['seconds_typical']:.0f} s | {s['seconds_slowest']:.0f} s | {points} | {secs} "
                     f"| {len(parts)}/{parts[0]['job']['shards']} |")
        detail.append(f"\n### {name}: not right")
        detail += [f"- [{x['result']}] {x['question']} -> {x['answer'][:160]} {x['source']} (wanted: {x['keys']})"
                   for x in rows if x["result"] != "right"]
    return "\n".join(lines + detail)


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
