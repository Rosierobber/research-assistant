"""One job of the model test workflow. Reads the job from the environment variable JOB."""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from eval import get_papers, model_eval, writing_eval
from research_assistant.llm import OllamaLLM
from research_assistant.search import open_search
from research_assistant.ingest import ingest_paths
from research_assistant.service import OLLAMA_ENV, ollama_get, pull_model
from research_assistant.store import Store

HOST = "http://127.0.0.1:11434"


def main() -> None:
    job = json.loads(os.environ["JOB"])
    out, work = Path("model_test_out"), Path("model_test_work")
    out.mkdir(exist_ok=True)
    subprocess.Popen(["ollama", "serve"], stdout=open(out / "ollama.log", "wb"), stderr=subprocess.STDOUT,
                     env={**os.environ, **OLLAMA_ENV})
    while ollama_get(HOST, "/api/version") is None:
        time.sleep(1)
    for attempt in range(5):
        try:
            pull_model(HOST, job["model"], lambda t: None)
            break
        except (OSError, RuntimeError) as exc:
            print("download problem:", exc, flush=True)
            time.sleep(20)
    size = next((m["size"] for m in ollama_get(HOST, "/api/tags")["models"] if m["name"] == job["model"]), 0)
    papers = work / "papers"
    get_papers.get(papers, job["papers"])
    qs = [q for f in job["questions"] for q in model_eval.items(Path(f))][job["shard"]::job["shards"]]
    settings = {k: int(v) for k, v in (s.split("=") for s in job["settings"])}
    with Store(work / "library.sqlite") as store:
        ingest_paths(store, [papers])
        search, note = open_search(store, work / "index")
        assert search.index is not None, note
        search.index.refresh()
        rows = model_eval.run_model(job["model"], qs, store, search, papers, out, settings)
    loaded = (ollama_get(HOST, "/api/ps") or {}).get("models") or [{}]
    result = dict(job=job, rows=rows, model_bytes=size, memory_bytes=loaded[0].get("size", 0))
    if job["writing"]:
        result["writing"] = writing_eval.run(OllamaLLM(model=job["model"], timeout_seconds=900))
    for r in rows:                     # the job log then holds everything, also without the artifact
        if r["result"] != "right":
            print("NOT RIGHT", json.dumps(r, ensure_ascii=False), flush=True)
    print("SUMMARY", job["id"], json.dumps(model_eval.summary(rows)), flush=True)
    (out / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
