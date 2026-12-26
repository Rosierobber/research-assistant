"""Score Library questions on a labelled question set (step 2 review round 1).

Without a model (none runs on the build machine) this scores the part that decides between an
answer and "Not found": which passages reach the model.
- answerable question: right if a kept passage prints the key phrase; "wrong Not found" if no
  passage is kept; "wrong answer" if passages are kept but none prints the key.
- unanswerable question: right if no passage is kept ("Not found"); "wrong answer" otherwise.
The similarity limit is chosen on one half of the questions (odd numbers) and reported on the
other half (even numbers), so the reported numbers are not tuned on themselves.

    python -m eval.questions_eval --db lib.sqlite --chroma chroma_dir --questions eval/questions_round1.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_assistant.questions import DEFAULTS, relevant
from research_assistant.retrieval import (HybridRetriever, KeywordRetriever, VectorRetriever, label_passages,
                                          open_chroma_collection)
from research_assistant.store import Store
from research_assistant.textmatch import contains


def run(retriever, qs: dict, min_term_share: float, min_similarity: float, top_k: int, cache: dict) -> list[dict]:
    rows = []
    items = [(q["q"], q["key"], q["file"]) for q in qs["answerable"]] + [(q, None, None) for q in qs["unanswerable"]]
    for n, (q, key, fname) in enumerate(items, 1):
        if q not in cache:
            missing = retriever.missing_names(q) if hasattr(retriever, "missing_names") else []
            cache[q] = (missing, [] if missing else retriever.search(q, top_k))
        missing, found = cache[q]
        kept = relevant(q, found, min_term_share, min_similarity)
        label_passages(kept)
        if key is None:
            result = "right" if not kept else "wrong answer"
        elif not kept:
            result = "wrong Not found"
        else:
            result = "right" if any(contains(p.text, key) and p.file_name == fname for p in kept) else "wrong answer"
        rows.append({"n": n, "question": q, "answerable": key is not None, "key": key, "result": result,
                     "library_never_mentions": missing,
                     "kept": [{"label": p.label, "similarity": p.similarity, "found_by": sorted(p.found_by),
                               "has_key": bool(key and contains(p.text, key))} for p in kept]})
    return rows


def tally(rows: list[dict]) -> dict:
    a = [r for r in rows if r["answerable"]]
    u = [r for r in rows if not r["answerable"]]
    return {
        "answerable": len(a), "answerable_right": sum(r["result"] == "right" for r in a),
        "answerable_wrong_not_found": sum(r["result"] == "wrong Not found" for r in a),
        "answerable_wrong_answer": sum(r["result"] == "wrong answer" for r in a),
        "unanswerable": len(u), "unanswerable_right_not_found": sum(r["result"] == "right" for r in u),
        "unanswerable_wrong_answer": sum(r["result"] == "wrong answer" for r in u),
    }


def errors(t: dict) -> int:
    return t["answerable_wrong_not_found"] + t["answerable_wrong_answer"] + t["unanswerable_wrong_answer"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--chroma", required=True)
    ap.add_argument("--questions", default=str(Path(__file__).with_name("questions_round1.json")))
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    qs = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    top_k = int(DEFAULTS["top_k"])
    share = float(DEFAULTS["min_term_share"])
    out: dict = {}
    with Store(args.db) as store:
        kw = KeywordRetriever(store)
        vec = VectorRetriever(store, open_chroma_collection(args.chroma))
        hybrid = HybridRetriever([kw, vec])
        kw_cache: dict = {}
        hy_cache: dict = {}
        half = {"tune": lambda r: r["n"] % 2 == 1, "report": lambda r: r["n"] % 2 == 0}

        def split(rows):
            return {h: tally([r for r in rows if f(r)]) for h, f in half.items()}

        out["keyword_only"] = split(run(kw, qs, share, 2.0, top_k, kw_cache))
        out["hybrid_old_rule_words_only"] = split(run(hybrid, qs, share, 2.0, top_k, hy_cache))
        grid = [round(0.30 + 0.025 * i, 3) for i in range(17)]   # 0.30 ... 0.70
        sweep = {}
        for t in grid:
            rows = run(hybrid, qs, share, t, top_k, hy_cache)
            sweep[t] = split(rows)
        best = min(grid, key=lambda t: (errors(sweep[t]["tune"]), sweep[t]["tune"]["unanswerable_wrong_answer"], t))
        out["similarity_sweep"] = {str(t): v for t, v in sweep.items()}
        out["chosen_min_similarity"] = best
        final = run(hybrid, qs, share, best, top_k, hy_cache)
        out["chosen"] = split(final)
        out["chosen_all"] = tally(final)
        out["rows"] = final
    for name in ("keyword_only", "hybrid_old_rule_words_only"):
        print(f"{name}: report half {out[name]['report']}  tune half {out[name]['tune']}")
    print(f"chosen min_similarity (on the tune half): {best}")
    print(f"report half: {out['chosen']['report']}")
    print(f"tune half:   {out['chosen']['tune']}")
    for r in final:
        if r["result"] != "right":
            print(f"  [{r['result']}] q{r['n']}: {r['question']}  kept={[(k['label'], round(k['similarity'] or 0, 3)) for k in r['kept']]}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
