"""Score Library questions on a labelled question set (step 2 review rounds 1 and 2).

Without a model (none runs on the build machine) this scores the part that decides between an
answer and "Not found": which passages reach the model. It follows ask() step by step: names the
Library never mentions, the keyword / meaning limits, the passage count (top_k) and the 4096-token
window.
- answerable question: right if a passage given to the model prints the key phrase (in the right
  file); "wrong Not found" if no passage is given; "wrong answer" if passages are given but none
  prints the key.
- unanswerable question: right if no passage is given ("Not found"); "wrong answer" otherwise.

Modes:
    --tune          round 1: choose min_similarity on the odd half, report on the even half
    --top-k 6 10 15 round 2: compare passage counts with the current settings, all questions
    --frozen        round 2: one run with the current settings, nothing chosen (held-out questions)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_assistant.questions import (DEFAULTS, SYSTEM_PROMPT, build_prompt, estimate_tokens, fit_to_budget,
                                          relevant)
from research_assistant.retrieval import (HybridRetriever, KeywordRetriever, VectorRetriever, label_passages,
                                          name_like_terms, open_chroma_collection)
from research_assistant.store import Store
from research_assistant.textmatch import contains


def items_of(qs: dict) -> list[tuple[str, str | None, str | None]]:
    return [(q["q"], q["key"], q["file"]) for q in qs["answerable"]] + [(q, None, None) for q in qs["unanswerable"]]


def run(retriever, qs: dict, cfg: dict, cache: dict, count_tokens=None) -> list[dict]:
    rows = []
    for n, (q, key, fname) in enumerate(items_of(qs), 1):
        ck = (q, int(cfg["top_k"]))
        if ck not in cache:
            missing = retriever.missing_names(q) if hasattr(retriever, "missing_names") else []
            every_name_missing = bool(missing) and len(missing) >= len(name_like_terms(q))
            cache[ck] = (missing, every_name_missing, [] if every_name_missing else retriever.search(q, int(cfg["top_k"])))
        missing, all_missing, found = cache[ck]
        kept = relevant(q, found, float(cfg["min_term_share"]), float(cfg["min_similarity"]))
        before_budget = len(kept)
        kept = fit_to_budget(q, kept, int(cfg["context_tokens"]), int(cfg["reply_tokens"]), missing)
        label_passages(kept)
        prompt_tokens = 0
        other_tokens = None
        if kept:
            prompt = SYSTEM_PROMPT + "\n" + build_prompt(q, kept, missing)
            prompt_tokens = estimate_tokens(prompt)
            other_tokens = count_tokens(prompt) if count_tokens else None
        if key is None:
            result = "right" if not kept else "wrong answer"
        elif not kept:
            result = "wrong Not found"
        else:
            result = "right" if any(contains(p.text, key) and p.file_name == fname for p in kept) else "wrong answer"
        rows.append({"n": n, "question": q, "answerable": key is not None, "key": key, "result": result,
                     "library_never_mentions": missing, "every_name_missing": all_missing,
                     "passages_given": len(kept), "dropped_for_token_limit": before_budget - len(kept),
                     "prompt_tokens_estimate": prompt_tokens, "prompt_tokens_wordpiece": other_tokens,
                     "kept": [{"label": p.label, "similarity": p.similarity, "found_by": sorted(p.found_by),
                               "has_key": bool(key and contains(p.text, key))} for p in kept]})
    return rows


def tally(rows: list[dict]) -> dict:
    a = [r for r in rows if r["answerable"]]
    u = [r for r in rows if not r["answerable"]]
    toks = [r["prompt_tokens_estimate"] for r in rows if r["passages_given"]]
    return {
        "answerable": len(a), "answerable_right": sum(r["result"] == "right" for r in a),
        "answerable_wrong_not_found": sum(r["result"] == "wrong Not found" for r in a),
        "answerable_wrong_answer": sum(r["result"] == "wrong answer" for r in a),
        "unanswerable": len(u), "unanswerable_right_not_found": sum(r["result"] == "right" for r in u),
        "unanswerable_wrong_answer": sum(r["result"] == "wrong answer" for r in u),
        "max_prompt_tokens_estimate": max(toks, default=0),
        "questions_with_passages_dropped_for_token_limit": sum(1 for r in rows if r["dropped_for_token_limit"]),
    }


def errors(t: dict) -> int:
    return t["answerable_wrong_not_found"] + t["answerable_wrong_answer"] + t["unanswerable_wrong_answer"]


def _wordpiece_counter():
    """Second, independent count with the MiniLM WordPiece tokenizer that ChromaDB downloaded
    (not the chat model's tokenizer; a cross-check of the 3-characters rule only)."""
    try:
        from tokenizers import Tokenizer  # installed with chromadb
        path = Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2" / "onnx" / "tokenizer.json"
        tok = Tokenizer.from_file(str(path))
        tok.no_truncation()
        return lambda text: len(tok.encode(text).ids)
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--chroma", required=True)
    ap.add_argument("--questions", default=str(Path(__file__).with_name("questions_round1.json")))
    ap.add_argument("--json")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tune", action="store_true")
    mode.add_argument("--top-k", nargs="+", type=int)
    mode.add_argument("--frozen", action="store_true")
    args = ap.parse_args(argv)
    qs = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    cfg = dict(DEFAULTS)
    out: dict = {"settings": {k: cfg[k] for k in ("top_k", "min_term_share", "min_similarity",
                                                  "context_tokens", "reply_tokens")}}
    count = _wordpiece_counter()
    with Store(args.db) as store:
        kw = KeywordRetriever(store)
        hybrid = HybridRetriever([kw, VectorRetriever(store, open_chroma_collection(args.chroma))])
        cache: dict = {}
        if args.tune:
            half = {"tune": lambda r: r["n"] % 2 == 1, "report": lambda r: r["n"] % 2 == 0}
            split = lambda rows: {h: tally([r for r in rows if f(r)]) for h, f in half.items()}
            grid = [round(0.30 + 0.025 * i, 3) for i in range(17)]
            sweep = {t: split(run(hybrid, qs, dict(cfg, min_similarity=t), cache)) for t in grid}
            best = min(grid, key=lambda t: (errors(sweep[t]["tune"]), sweep[t]["tune"]["unanswerable_wrong_answer"], t))
            out.update(similarity_sweep={str(t): v for t, v in sweep.items()}, chosen_min_similarity=best)
            final = run(hybrid, qs, dict(cfg, min_similarity=best), cache, count)
            out.update(chosen=split(final), chosen_all=tally(final), rows=final)
            print(f"chosen min_similarity: {best}; report half {out['chosen']['report']}")
        elif args.top_k:
            out["by_top_k"] = {}
            for k in args.top_k:
                rows = run(hybrid, qs, dict(cfg, top_k=k), cache, count)
                t = tally(rows)
                t["max_prompt_tokens_wordpiece"] = max((r["prompt_tokens_wordpiece"] or 0 for r in rows), default=0)
                out["by_top_k"][str(k)] = {"tally": t, "errors": errors(t), "rows": rows}
                print(f"top_k={k}: errors={errors(t)} {t}")
            best = min(args.top_k, key=lambda k: (out["by_top_k"][str(k)]["errors"],
                                                 out["by_top_k"][str(k)]["tally"]["unanswerable_wrong_answer"], k))
            out["best_top_k"] = best
            print(f"best top_k on these questions: {best}")
            final = out["by_top_k"][str(best)]["rows"]
        else:
            final = run(hybrid, qs, cfg, cache, count)
            out.update(tally=tally(final), rows=final)
            print(f"frozen run, settings {out['settings']}")
            print(f"result: {out['tally']}")
    for r in final:
        if r["result"] != "right" or r["library_never_mentions"]:
            print(f"  [{r['result']}] q{r['n']}: {r['question']}  missing={r['library_never_mentions']} "
                  f"kept={[(k['label'], round(k['similarity'] or 0, 3)) for k in r['kept']]}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
