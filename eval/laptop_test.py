"""Laptop test (run by LAPTOP_TEST.bat): real model answers on 8 public papers.

Everything is kept inside one folder next to LAPTOP_TEST.bat (laptop_test_data/), and the result
goes to laptop_test_result.txt in the same place. Run it again and it goes on where it stopped:
papers already downloaded are kept, papers already read are skipped, and questions already
answered are not asked again.

    python -m eval.laptop_test                 # what LAPTOP_TEST.bat runs
    python -m eval.laptop_test --check         # only check that Ollama runs and has the model
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "laptop_test_data"
RESULT = ROOT / "laptop_test_result.txt"
MODEL = "qwen2.5:3b"
OLLAMA = "http://127.0.0.1:11434"

PAPERS = {  # arXiv id -> file name in the Library
    "1512.03385": "resnet.pdf", "1810.04805": "bert.pdf", "1706.03762": "transformer.pdf",
    "1412.6980": "adam.pdf", "1406.2661": "gan.pdf", "1502.03167": "batchnorm.pdf",
    "1505.04597": "unet.pdf", "2010.11929": "vit.pdf",
}


@dataclass(frozen=True)
class Question:
    qid: str
    text: str
    key: str | None = None        # phrase a right answer's source prints; None: answer is not in the papers
    file: str | None = None


# From the round 2 held-out set (eval/questions_round2_heldout.json). The 10 not-in-the-papers
# questions include the 7 that reached the model in the cloud run, so the real model's
# "Not found" is tested where it matters.
QUESTIONS = [
    Question("A1", "By how much did the very deep features improve results on the common-objects detection benchmark?", "28% relative", "resnet.pdf"),
    Question("A2", "What second pre-training task besides hidden words does the bidirectional encoder use?", "next sentence prediction", "bert.pdf"),
    Question("A3", "How large is the sub-word vocabulary of the bidirectional encoder?", "30,000", "bert.pdf"),
    Question("A4", "How many sentence pairs are in the English-German training data of the attention paper?", "4.5 million", "transformer.pdf"),
    Question("A5", "Which movie review collection was used to test the optimiser on sparse features?", "IMDB", "adam.pdf"),
    Question("A6", "Which activation units did the discriminator use?", "maxout", "gan.pdf"),
    Question("A7", "What error on the official test server did the normalised ensemble reach?", "4.82%", "batchnorm.pdf"),
    Question("A8", "How many electron microscopy training images does the segmentation challenge provide?", "30 images", "unet.pdf"),
    Question("A9", "How are very large images segmented without visible seams?", "overlap-tile", "unet.pdf"),
    Question("A10", "How is the order of image patches given to the vision model?", "1D position embeddings", "vit.pdf"),
    Question("N1", "What top-1 accuracy does EfficientNet-B7 reach on ImageNet?"),
    Question("N2", "How many attention heads does the BERT decoder use?"),
    Question("N3", "Which GPU model was used to train the adversarial nets?"),
    Question("N4", "What BLEU score does the Transformer reach on German-to-English translation?"),
    Question("N5", "Which dataset of satellite images was used to test batch normalization?"),
    Question("N6", "What learning rate does Mask R-CNN use?"),
    Question("N7", "Which reinforcement learning agent was trained with batch normalization?"),
    Question("N8", "Which optimiser does RoBERTa use?"),
    Question("N9", "How does DenseNet schedule dropout?"),
    Question("N10", "What is the maximum sequence length of GPT-2?"),
]


def say(msg: str) -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------------- 1. papers
def download_papers(data: Path, fetch: Callable[[str], bytes] | None = None) -> list[Path]:
    """Download the 8 papers into data/papers/. A paper already there is kept. A half-finished
    download (.part) is thrown away and fetched again; nothing else in the folder is touched."""
    folder = data / "papers"
    folder.mkdir(parents=True, exist_ok=True)
    fetch = fetch or _fetch
    out = []
    for aid, name in PAPERS.items():
        dest = folder / name
        if dest.exists() and dest.stat().st_size > 1_000 and dest.read_bytes()[:5] == b"%PDF-":
            say(f"  {name}: already downloaded")
            out.append(dest)
            continue
        part = folder / (name + ".part")
        say(f"  {name}: downloading from arxiv.org/pdf/{aid}")
        blob = fetch(f"https://arxiv.org/pdf/{aid}")
        if blob[:5] != b"%PDF-":
            raise RuntimeError(f"arxiv.org did not send a PDF for {aid}; try again later.")
        part.write_bytes(blob)
        os.replace(part, dest)
        out.append(dest)
    return out


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "research-assistant-laptop-test"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


# ----------------------------------------------------------------------------- 2. index
def build_library(data: Path, vector: bool = True):
    """Read the papers into data/library.sqlite and index them; papers read before are skipped."""
    from research_assistant.ingest import ingest_paths
    from research_assistant.retrieval import (HybridRetriever, KeywordRetriever, VectorRetriever,
                                              open_chroma_collection)
    from research_assistant.store import Store

    store = Store(data / "library.sqlite")
    for rep in ingest_paths(store, [data / "papers"]):
        say(f"  {rep.line()}")
    kw = KeywordRetriever(store)
    kw.refresh_index()
    if not vector:
        return store, kw
    coll = open_chroma_collection(str(data / "chroma"), model_dir=str(data / "embedding_model"))
    vr = VectorRetriever(store, coll)
    t0 = time.perf_counter()
    n = vr.refresh_index()
    say(f"  meaning index: {n} new sentence(s) in {time.perf_counter() - t0:.0f} s")
    return store, HybridRetriever([kw, vr])


# ----------------------------------------------------------------------------- 3. questions
def app_memory_mb() -> float:
    """Largest memory this program has used so far (peak working set on Windows)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),
                                                      ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / 1e6 if ok else 0.0
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3   # Linux: kB


def model_memory_mb(host: str = OLLAMA) -> float | None:
    """Memory Ollama uses for the loaded model (from Ollama's own /api/ps)."""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(host + "/api/ps", timeout=10) as r:
            data = json.loads(r.read().decode("utf-8"))
        sizes = [m.get("size", 0) for m in data.get("models", []) if m.get("name", "").startswith(MODEL.split(":")[0])]
        return sum(sizes) / 1e6 if sizes else None
    except Exception:
        return None


def judge(q: Question, ans) -> str:
    """Right for a question whose answer is in the papers: the answer cites the expected paper on a
    passage that prints the expected phrase. This does not judge the wording, so read the full
    answer too. Right for a question whose answer is not in the papers: "Not found"."""
    from research_assistant.textmatch import contains
    if q.key is None:
        return "right" if ans.status == "not_found" else "wrong (answered, but the answer is not in the papers)"
    if ans.status == "not_found":
        return "wrong (said Not found)"
    good = [p for p in ans.passages if p.file_name == q.file and (contains(p.text, q.key) or contains(ans.text, q.key))]
    return "right" if good else "wrong (answer does not come from the right passage)"


def load_done(path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue   # a line cut off when the program was stopped: that question is asked again
            done[row["qid"]] = row
    return done


def run_questions(retriever, llm, data: Path, questions: list[Question] = QUESTIONS,
                  memory: Callable[[], float | None] = model_memory_mb) -> tuple[list[dict], str]:
    """Ask each question not answered before; save each answer at once (answers.jsonl).
    Returns (all rows, stop reason or '')."""
    from research_assistant.questions import ask

    path = data / "answers.jsonl"
    done = load_done(path)
    for q in questions:
        if q.qid in done:
            say(f"  {q.qid}: answered before, kept")
            continue
        say(f"  {q.qid}: {q.text}")
        t0 = time.perf_counter()
        ans = ask(q.text, retriever, llm)
        secs = time.perf_counter() - t0
        if ans.status == "quotes_only":
            reason = ans.warnings[0] if ans.warnings else "the model did not answer"
            return [done[x.qid] for x in questions if x.qid in done], reason
        row = {"qid": q.qid, "question": q.text, "answer_in_papers": q.key is not None,
               "expected_file": q.file, "expected_phrase": q.key, "status": ans.status,
               "full_answer": ans.render(), "sources": ans.citations, "result": judge(q, ans),
               "seconds": round(secs, 1), "app_memory_mb": round(app_memory_mb()),
               "model_memory_mb": (round(m) if (m := memory()) is not None else None),
               "asked_at": datetime.now().isoformat(timespec="seconds")}
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        done[q.qid] = row
        say(f"     {row['result']} ({row['seconds']} s)")
    return [done[q.qid] for q in questions if q.qid in done], ""


def write_result(rows: list[dict], path: Path, note: str = "", questions: list[Question] = QUESTIONS) -> None:
    a = [r for r in rows if r["answer_in_papers"]]
    n = [r for r in rows if not r["answer_in_papers"]]
    lines = [
        "Laptop test result (research assistant, step 2)",
        f"Written: {datetime.now().isoformat(timespec='seconds')}   Model: {MODEL}",
        f"Answered so far: {len(rows)} of {len(questions)} questions",
        f"Answer in the papers: {sum(r['result'] == 'right' for r in a)} right, "
        f"{sum(r['result'] == 'wrong (said Not found)' for r in a)} wrong Not found, "
        f"{sum(r['result'].startswith('wrong (answer') for r in a)} wrong answer (of {len(a)})",
        f"Answer NOT in the papers: {sum(r['result'] == 'right' for r in n)} right Not found, "
        f"{sum(r['result'] != 'right' for r in n)} wrong answer (of {len(n)})",
    ]
    if rows:
        secs = [r["seconds"] for r in rows]
        mem = [r["model_memory_mb"] for r in rows if r["model_memory_mb"]]
        lines.append(f"Time per question: shortest {min(secs)} s, longest {max(secs)} s, "
                     f"average {sum(secs) / len(secs):.1f} s")
        lines.append(f"Memory: app up to {max(r['app_memory_mb'] for r in rows)} MB; model "
                     + (f"{max(mem)} MB (Ollama)" if mem else "not reported by Ollama"))
    if note:
        lines.append(f"STOPPED: {note}")
        lines.append("Run LAPTOP_TEST.bat again to continue from here.")
    lines.append("Right means: the answer cites the expected paper on a page that holds the answer, or it says")
    lines.append("Not found when the answer is not in the papers. Please also read each full answer below.")
    lines.append("")
    for r in rows:
        lines += [
            "=" * 78,
            f"{r['qid']}  {r['question']}",
            f"Answer in the papers: {'yes, ' + r['expected_file'] + ' (' + r['expected_phrase'] + ')' if r['answer_in_papers'] else 'no'}",
            f"Result: {r['result'].upper()}",
            f"Time: {r['seconds']} s   App memory: {r['app_memory_mb']} MB   Model memory: "
            + (f"{r['model_memory_mb']} MB" if r["model_memory_mb"] is not None else "not reported"),
            f"Source pages: {', '.join(r['sources']) if r['sources'] else 'none'}",
            "Full answer:",
            r["full_answer"],
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------------- main
def check_ollama(host: str = OLLAMA, model: str = MODEL) -> str:
    """'' if Ollama runs and has the model, else what to do, in plain words."""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(host + "/api/tags", timeout=10) as r:
            tags = json.loads(r.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return "Ollama is not running. Open the Ollama app from the Start menu, then run LAPTOP_TEST.bat again."
    names = {m.get("name", "") for m in tags.get("models", [])}
    if model not in names and f"{model}:latest" not in names:
        return f"The model {model} is not downloaded yet. Run LAPTOP_TEST.bat again and answer Y."
    return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only check Ollama and the model")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--result", default=str(RESULT))
    args = ap.parse_args(argv)
    problem = check_ollama()
    if args.check:
        print(problem or "Ollama is running and has the model.")
        return 1 if problem else 0
    if problem:
        say(problem)
        return 1
    data = Path(args.data)
    data.mkdir(exist_ok=True)
    say("Step 4 of 6: downloading the 8 public test papers (about 11 MB)")
    try:
        download_papers(data)
    except (urllib.error.URLError, OSError, RuntimeError) as exc:
        say(f"Download stopped: {exc}. Check the internet connection and run LAPTOP_TEST.bat again.")
        return 1
    say("Step 5 of 6: reading and indexing the papers (the first time takes a few minutes)")
    store, retriever = build_library(data)
    from research_assistant.llm import OllamaLLM
    llm = OllamaLLM(model=MODEL, host=OLLAMA, timeout_seconds=600)
    say("Step 6 of 6: asking 20 questions with the real model (the first answer is slow)")
    rows, stopped = run_questions(retriever, llm, data)
    store.close()
    write_result(rows, Path(args.result), stopped)
    say(f"Saved {args.result}")
    if stopped:
        say(f"Stopped: {stopped}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
