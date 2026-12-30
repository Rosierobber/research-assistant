"""Finds the Library passages for a question: word search, meaning search and paper titles together.

A search passage is three neighbouring sentences of one page. Each is stored in ChromaDB twice: as
printed, and with its paper's title and section in front, so "the U-shaped network" can lead to the
U-Net paper. What the model reads is the same passage with a little more text around it.
If ChromaDB or its small model is missing, word search still works and the page says so.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Callable

from .retrieval import (KeywordRetriever, Passage, _uncertain_pages, current_documents, label_passages, query_terms,
                        term_in_text)
from .store import Store

STEP, SIZE = 2, 3                 # a passage starts at every 2nd sentence and holds 3
DOC_WEIGHT = 0.2                  # how much the paper's own title and opening count
RRF = 20                          # joins the ranked lists


def open_client(path: str | Path) -> Any:
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


class MeaningIndex:
    """The ChromaDB side. Rebuilt by itself when it does not match the Library."""

    def __init__(self, store: Store, folder: str | Path, embed: Callable[[list[str]], list[list[float]]]):
        self.store, self.embed = store, embed
        store.conn.execute("CREATE TABLE IF NOT EXISTS passage_vec_done (doc_id TEXT PRIMARY KEY, n INTEGER NOT NULL)")
        store.conn.commit()
        Path(folder).mkdir(parents=True, exist_ok=True)
        self.client = open_client(folder)
        self.passages = self._collection("passages")
        self.papers = self._collection("papers")
        want = store.conn.execute("SELECT coalesce(sum(n), 0) FROM passage_vec_done").fetchone()[0]
        if self.passages.count() != want:            # restored or damaged: build again
            for name in ("passages", "papers"):
                self.client.delete_collection(name)
            self.passages, self.papers = self._collection("passages"), self._collection("papers")
            store.conn.execute("DELETE FROM passage_vec_done")
            store.conn.commit()

    def _collection(self, name: str) -> Any:
        return self.client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"}, embedding_function=None)

    def todo(self) -> list[str]:
        done = {r[0] for r in self.store.conn.execute("SELECT doc_id FROM passage_vec_done")}
        return [d for d in current_documents(self.store) if d not in done]

    def refresh(self, progress: Callable[[int, int], None] | None = None) -> int:
        todo = self.todo()
        for k, doc_id in enumerate(todo):
            if progress:
                progress(k, len(todo))
            self._add(doc_id)
        if progress and todo:
            progress(len(todo), len(todo))
        return len(todo)

    def _add(self, doc_id: str) -> None:
        sents = self.store.sentences(doc_id)
        title = paper_title(self.store, doc_id)
        ids, texts, metas = [], [], []
        for i in range(0, len(sents), STEP):
            first = sents[i]
            part = " ".join(s["original_text"] for s in sents[i:i + SIZE] if s["page"] == first["page"])
            meta = {"doc_id": doc_id, "at": int(first["sent_index"])}
            ids += [f"{doc_id}:{first['sent_index']}:a", f"{doc_id}:{first['sent_index']}:b"]
            texts += [part, f"{title}. {first['section']}: {part}"]
            metas += [dict(meta, kind="a"), dict(meta, kind="b")]
        if ids:
            vectors = self.embed(texts)
            for i in range(0, len(ids), 1000):
                self.passages.upsert(ids=ids[i:i + 1000], embeddings=vectors[i:i + 1000], metadatas=metas[i:i + 1000])
            opening = (title + ". " + " ".join(s["original_text"] for s in sents[:12]))[:900]
            tv, ov = self.embed([title or opening, opening])
            self.papers.upsert(ids=[f"{doc_id}:t", f"{doc_id}:o"], embeddings=[tv, ov],
                               metadatas=[{"doc_id": doc_id}] * 2)
        with self.store.conn:
            self.store.conn.execute("INSERT OR REPLACE INTO passage_vec_done(doc_id, n) VALUES (?, ?)",
                                    (doc_id, len(ids)))

    def search(self, question: str, docs: list[str], n: int = 40) -> list[tuple[str, int]]:
        """(document, first sentence) of the closest passages, best first."""
        if not docs or not self.passages.count():
            return []
        q = self.embed([question])
        near = self.papers.query(query_embeddings=q, n_results=min(self.papers.count(), 2 * len(docs) + 20),
                                 where={"doc_id": {"$in": docs}})
        doc_sim: dict[str, float] = {}
        for m, d in zip(near["metadatas"][0], near["distances"][0]):
            doc_sim[m["doc_id"]] = max(doc_sim.get(m["doc_id"], 0.0), 1.0 - d)
        found: dict[tuple[str, int], dict[str, float]] = {}
        floor = {}
        for kind in "ab":
            res = self.passages.query(query_embeddings=q, n_results=n * 2,
                                      where={"$and": [{"kind": kind}, {"doc_id": {"$in": docs}}]})
            for m, d in zip(res["metadatas"][0], res["distances"][0]):
                found.setdefault((m["doc_id"], m["at"]), {})[kind] = 1.0 - d
                floor[kind] = 1.0 - d
        def score(key: tuple[str, int]) -> float:
            sims = found[key]
            return (sum(sims.get(k, floor.get(k, 0.0)) for k in "ab") / 2 + DOC_WEIGHT * doc_sim.get(key[0], 0.0))
        return sorted(found, key=lambda key: -score(key))[:n]


def paper_title(store: Store, doc_id: str) -> str:
    r = store.conn.execute("SELECT title, file_name FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
    return (r["title"] or Path(r["file_name"]).stem) if r else ""


class LibrarySearch:
    """`before`/`after`: sentences added on each side of a found passage for the model to read."""

    def __init__(self, store: Store, index: MeaningIndex | None = None, before: int = 1, after: int = 1):
        self.store, self.index, self.before, self.after = store, index, before, after
        self.keyword = KeywordRetriever(store)

    def missing_names(self, question: str) -> list[str]:
        titles = " ".join(paper_title(self.store, d) for d in current_documents(self.store))
        return [n for n in self.keyword.missing_names(question) if not term_in_text(n, titles)]

    def _ranked(self, question: str, docs: list[str]) -> list[list[tuple[str, int]]]:
        order = {}
        for p in self.keyword.search(question, 40):
            row = self.store.conn.execute("SELECT min(sent_index) FROM sentences WHERE sentence_id IN (%s)"
                                          % ",".join("?" * len(p.sentence_ids)), p.sentence_ids).fetchone()
            order[(p.doc_id, row[0])] = None
        lists = [list(order)]
        if self.index is not None:
            lists.append(self.index.search(question, docs))
        return lists

    def search(self, question: str, k: int, also: str = "", skip: set[str] | None = None) -> list[Passage]:
        """The k best passages. `also`: the question in other words. `skip`: sentence IDs already read."""
        names = current_documents(self.store)
        if not names or not question.strip():
            return []
        lists = self._ranked(question, list(names))
        if also:
            lists += self._ranked(also, list(names))
        score: dict[tuple[str, int], float] = {}
        for ranked in lists:
            for r, key in enumerate(ranked):
                near = next((x for x in ((key[0], key[1] + d) for d in (0, -1, 1)) if x in score), key)
                score[near] = score.get(near, 0.0) + 1.0 / (RRF + r)
        used = set(skip or ())
        out: list[Passage] = []
        terms = query_terms(question)
        for doc_id, at in sorted(score, key=lambda x: -score[x]):
            page = self.store.conn.execute("SELECT page FROM sentences WHERE doc_id = ? AND sent_index = ?",
                                           (doc_id, at)).fetchone()
            if page is None:
                continue
            rows = self.store.conn.execute(
                "SELECT sentence_id, original_text, sent_index FROM sentences WHERE doc_id = ? AND page = ? "
                "AND sent_index BETWEEN ? AND ? ORDER BY sent_index",
                (doc_id, page[0], at - self.before, at + SIZE - 1 + self.after)).fetchall()
            core = [r for r in rows if at <= r["sent_index"] < at + SIZE]
            if core and all(r["sentence_id"] in used for r in core):
                continue
            rows = [r for r in rows if r["sentence_id"] not in used]
            used |= {r["sentence_id"] for r in rows}
            text = " ".join(r["original_text"] for r in rows)
            if len(text) < 30:
                continue
            out.append(Passage(doc_id, names[doc_id], page[0], [r["sentence_id"] for r in rows], text,
                               score[(doc_id, at)], [t for t in terms if term_in_text(t, text)]))
            if len(out) == k:
                break
        unsure = _uncertain_pages(self.store, (p.doc_id for p in out))
        for p in out:
            p.layout_uncertain = (p.doc_id, p.page) in unsure
        label_passages(out)
        return out


def open_search(store: Store, folder: str | Path, enabled: bool = True) -> tuple[LibrarySearch, str]:
    """The best search this machine can do, and a message when meaning search is off."""
    if not enabled:
        return LibrarySearch(store), ""
    try:
        from .embedder import Embedder
        embed = Embedder()
        try:
            index = MeaningIndex(store, folder, embed)
        except Exception:                 # damaged index files: they only hold derived data, so start again
            shutil.rmtree(folder, ignore_errors=True)
            store.conn.execute("DROP TABLE IF EXISTS passage_vec_done")
            index = MeaningIndex(store, folder, embed)
        return LibrarySearch(store, index), ""
    except Exception as exc:
        return LibrarySearch(store), f"Meaning search is off, so only word search is used. {exc}"
