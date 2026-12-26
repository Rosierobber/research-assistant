"""Find Library passages for a question.

A passage is a few neighbouring sentences from one page of one PDF, so it
can always be cited as [file, p. X]. Only the current version of each file
is searched (older versions of a changed file stay in the database but are
never cited).

Two ways to search sit behind one interface:
- KeywordRetriever: SQLite full-text search (FTS5, built into Python).
  Works offline with nothing to install.
- VectorRetriever: meaning-based search through a ChromaDB collection.
  ChromaDB is not installed yet; the class takes the collection from the
  caller, so it is tested here with a stand-in and switched on in
  config.yaml once ChromaDB is installed on the laptop.
HybridRetriever joins the two lists.
"""
from __future__ import annotations

import math
import re
import sqlite3
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol

from .store import Store
from .textmatch import compact

STOPWORDS = set("""
a about above after again against all also am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having
he her here hers him his how i if in into is it its itself just me more most my no nor not now of off on
once only or other our ours out over own same she should so some such than that the their theirs them
then there these they this those through to too under until up very was we were what when where which
while who whom why will with would you your yours paper papers library show tell find give explain
describe mention mentioned say says said used using use according please list
""".split())

_WORD = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")


def join_hyphens(text: str) -> str:
    """pre-training -> pretraining, so a hyphen repaired either way still matches."""
    return re.sub(r"(?<=[A-Za-z0-9])-(?=[A-Za-z0-9])", "", text)


def query_terms(question: str) -> list[str]:
    """Content words of a question, lower case, hyphens joined, in order, no repeats."""
    out: list[str] = []
    for w in _WORD.findall(join_hyphens(question)):
        t = w.lower().replace("'", "")
        if len(t) < 2 and not t.isdigit():
            continue
        if t in STOPWORDS or t in out:
            continue
        out.append(t)
    return out


def _stem(word: str) -> str:
    w = word.lower()
    for suf in ("ations", "ation", "ings", "ing", "ies", "es", "ed", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def term_in_text(term: str, text: str) -> bool:
    """Same test the scorer and the answer checker use: hyphen- and case-proof, simple word forms."""
    words = {_stem(w) for w in _WORD.findall(join_hyphens(text).lower())}
    return _stem(term) in words or compact(term) in compact(text) and len(compact(term)) >= 5


@dataclass
class Passage:
    doc_id: str
    file_name: str
    page: int
    sentence_ids: list[str]
    text: str
    score: float = 0.0
    terms_matched: list[str] = field(default_factory=list)
    layout_uncertain: bool = False
    label: str = ""        # "[file, p. X]", set by label_passages()
    similarity: float | None = None   # meaning search only: cosine similarity of the best sentence (0-1)
    term_share: float | None = None   # share of the question's words in this passage, rare words weigh more
    found_by: set[str] = field(default_factory=set)   # "keyword" and/or "meaning"


class Retriever(Protocol):
    def search(self, question: str, k: int) -> list[Passage]: ...


# --------------------------------------------------------------------------- shared helpers
def current_documents(store: Store) -> dict[str, str]:
    """doc_id -> file name, for the version of each file path that was read last."""
    rows = store.conn.execute(
        "SELECT DISTINCT d.doc_id, d.file_name FROM files f JOIN documents d ON d.doc_id = f.doc_id"
    ).fetchall()
    return {r["doc_id"]: r["file_name"] for r in rows}


def label_passages(passages: list[Passage]) -> None:
    """[file, p. X]. Two different files with the same name get a short ID so they never mix."""
    names: dict[str, set[str]] = {}
    for p in passages:
        names.setdefault(p.file_name, set()).add(p.doc_id)
    for p in passages:
        name = p.file_name if len(names[p.file_name]) == 1 else f"{p.file_name} ({p.doc_id[:6]})"
        p.label = f"[{name}, p. {p.page}]"


def _uncertain_pages(store: Store, doc_ids: Iterable[str]) -> set[tuple[str, int]]:
    ids = list(set(doc_ids))
    if not ids:
        return set()
    q = ",".join("?" * len(ids))
    rows = store.conn.execute(
        f"SELECT doc_id, page FROM pages WHERE layout_uncertain = 1 AND doc_id IN ({q})", ids).fetchall()
    return {(r["doc_id"], r["page"]) for r in rows}


def window(store: Store, sentence_id: str, size: int) -> tuple[sqlite3.Row, list[sqlite3.Row]]:
    """The hit sentence plus up to `size` neighbours on each side, same document and same page."""
    hit = store.conn.execute("SELECT * FROM sentences WHERE sentence_id = ?", (sentence_id,)).fetchone()
    rows = store.conn.execute(
        "SELECT * FROM sentences WHERE doc_id = ? AND page = ? AND sent_index BETWEEN ? AND ? "
        "ORDER BY sent_index", (hit["doc_id"], hit["page"], hit["sent_index"] - size,
                                 hit["sent_index"] + size)).fetchall()
    return hit, rows


def build_passages(store: Store, hits: list[tuple[str, float]], terms: list[str], size: int,
                   names: dict[str, str], similarities: dict[str, float] | None = None,
                   found_by: str = "keyword") -> list[Passage]:
    """Turn sentence hits (best first) into passages, merging hits whose windows overlap.
    `similarities` (meaning search) gives each hit sentence's cosine similarity to the question."""
    sims = similarities or {}
    passages: list[Passage] = []
    seen_sentences: dict[str, Passage] = {}
    for sid, score in hits:
        if sid in seen_sentences:
            continue
        hit, rows = window(store, sid, size)
        if hit is None or hit["doc_id"] not in names:
            continue
        overlap = next((seen_sentences[r["sentence_id"]] for r in rows if r["sentence_id"] in seen_sentences), None)
        if overlap is not None:
            # extend the earlier passage instead of making a second one
            have = set(overlap.sentence_ids)
            merged = sorted({*have, *(r["sentence_id"] for r in rows)},
                            key=lambda s: store.conn.execute(
                                "SELECT sent_index FROM sentences WHERE sentence_id = ?", (s,)).fetchone()[0])
            overlap.sentence_ids = merged
            if sid in sims:
                overlap.similarity = max(overlap.similarity or 0.0, sims[sid])
            for r in rows:
                seen_sentences[r["sentence_id"]] = overlap
            continue
        p = Passage(doc_id=hit["doc_id"], file_name=names[hit["doc_id"]], page=hit["page"],
                    sentence_ids=[r["sentence_id"] for r in rows], text="", score=score,
                    similarity=sims.get(sid), found_by={found_by})
        passages.append(p)
        for r in rows:
            seen_sentences[r["sentence_id"]] = p
    unsure = _uncertain_pages(store, (p.doc_id for p in passages))
    for p in passages:
        q = ",".join("?" * len(p.sentence_ids))
        rows = store.conn.execute(
            f"SELECT original_text FROM sentences WHERE sentence_id IN ({q}) ORDER BY sent_index",
            p.sentence_ids).fetchall()
        p.text = " ".join(r["original_text"] for r in rows)
        p.terms_matched = [t for t in terms if term_in_text(t, p.text)]
        p.layout_uncertain = (p.doc_id, p.page) in unsure
    return passages


_NAME_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[-.][A-Za-z0-9]+)*")


def name_like_terms(question: str) -> list[str]:
    """Words in a question that name a specific thing: they hold a digit (GPT-3, Places365, T5),
    a capital after the first letter (LoRA, YOLOv3, BLEU), or start with a capital but are not the
    first word (Japanese, AlphaGo). Plain words are not names."""
    out = []
    tokens = _NAME_TOKEN.findall(question)
    for k, tok in enumerate(tokens):
        core = tok.strip(".")
        if len(core) < 2 or core.lower() in STOPWORDS:
            continue
        has_digit = any(c.isdigit() for c in core) and any(c.isalpha() for c in core)
        inner_cap = any(c.isupper() for c in core[1:])
        capitalised = core[0].isupper() and k > 0
        if has_digit or inner_cap or capitalised:
            if core not in out:
                out.append(core)
    return out


# --------------------------------------------------------------------------- keyword search
FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS sentence_fts USING fts5(
    sentence_id UNINDEXED, body, tokenize = 'porter unicode61');
CREATE TABLE IF NOT EXISTS sentence_fts_done (sentence_id TEXT PRIMARY KEY);
"""


class KeywordRetriever:
    """Full-text search over the locked original sentences (SQLite FTS5, ranked with BM25)."""

    def __init__(self, store: Store, window_sentences: int = 1, max_hits: int = 60):
        self.store = store
        self.window_sentences = window_sentences
        self.max_hits = max_hits
        store.conn.executescript(FTS_SCHEMA)

    def refresh_index(self) -> int:
        """Add sentences read since the last search. Returns how many were added."""
        conn = self.store.conn
        rows = conn.execute(
            "SELECT s.sentence_id, s.original_text FROM sentences s "
            "LEFT JOIN sentence_fts_done d ON d.sentence_id = s.sentence_id WHERE d.sentence_id IS NULL"
        ).fetchall()
        with conn:
            conn.executemany("INSERT INTO sentence_fts(sentence_id, body) VALUES (?, ?)",
                             [(r["sentence_id"], join_hyphens(r["original_text"])) for r in rows])
            conn.executemany("INSERT INTO sentence_fts_done(sentence_id) VALUES (?)",
                             [(r["sentence_id"],) for r in rows])
        return len(rows)

    def _sentence_count(self, term: str) -> int:
        t = join_hyphens(term).replace('"', "")
        if not t.strip():
            return 0
        row = self.store.conn.execute(
            "SELECT count(*) FROM sentence_fts WHERE sentence_fts MATCH ?", ['"' + t + '"']).fetchone()
        return int(row[0])

    def term_weights(self, terms: list[str]) -> dict[str, float]:
        """Rare words weigh more (inverse document frequency over all sentences in the Library).
        A word the Library never uses gets the highest weight."""
        self.refresh_index()
        n = self.store.conn.execute("SELECT count(*) FROM sentence_fts_done").fetchone()[0]
        return {t: math.log((n + 1) / (self._sentence_count(t) + 1)) + 1.0 for t in terms}

    def missing_names(self, question: str) -> list[str]:
        """Names in the question (GPT-3, LoRA, Japanese) that occur nowhere in the Library, neither
        in its text nor in a file name. A question about something the Library never mentions
        cannot be answered from it."""
        self.refresh_index()
        files = [compact(Path(n).stem) for n in current_documents(self.store).values()]
        return [t for t in name_like_terms(question)
                if self._sentence_count(t) == 0 and not any(compact(t) and compact(t) in f for f in files)]

    def search(self, question: str, k: int) -> list[Passage]:
        self.refresh_index()
        terms = query_terms(question)
        if not terms:
            return []
        names = current_documents(self.store)
        if not names:
            return []
        match = " OR ".join('"' + t.replace('"', "") + '"' for t in terms)
        q = ",".join("?" * len(names))
        rows = self.store.conn.execute(
            f"SELECT f.sentence_id, bm25(sentence_fts) AS rank FROM sentence_fts f "
            f"JOIN sentences s ON s.sentence_id = f.sentence_id "
            f"WHERE sentence_fts MATCH ? AND s.doc_id IN ({q}) ORDER BY rank LIMIT ?",
            [match, *names.keys(), self.max_hits]).fetchall()
        hits = [(r["sentence_id"], -float(r["rank"])) for r in rows]   # bm25: lower is better
        passages = build_passages(self.store, hits, terms, self.window_sentences, names)
        weights = self.term_weights(terms)
        total = sum(weights.values()) or 1.0
        for p in passages:
            # a word of the question that names the file ("resnet" for resnet.pdf) counts as found
            stem = compact(Path(p.file_name).stem)
            p.terms_matched += [t for t in terms if t not in p.terms_matched and len(t) >= 3 and compact(t) in stem]
            p.term_share = sum(weights[t] for t in p.terms_matched) / total
        # passages that cover more of the question's (rare) words come first, then BM25
        passages.sort(key=lambda p: (-(p.term_share or 0.0), -p.score))
        return passages[:k]


# --------------------------------------------------------------------------- meaning search
class VectorRetriever:
    """Meaning-based search through a ChromaDB collection (or anything with the same two calls).

    `collection` needs `upsert(ids=, documents=, metadatas=)` and
    `query(query_texts=, n_results=)` like chromadb's Collection. Each item is
    one sentence, with metadata doc_id and page, so every result can be cited.
    """

    def __init__(self, store: Store, collection: Any, window_sentences: int = 1):
        self.store = store
        self.collection = collection
        self.window_sentences = window_sentences
        store.conn.execute("CREATE TABLE IF NOT EXISTS sentence_vec_done (sentence_id TEXT PRIMARY KEY)")
        store.conn.commit()

    def refresh_index(self, batch: int = 256) -> int:
        conn = self.store.conn
        rows = conn.execute(
            "SELECT s.sentence_id, s.doc_id, s.page, s.original_text FROM sentences s "
            "LEFT JOIN sentence_vec_done d ON d.sentence_id = s.sentence_id WHERE d.sentence_id IS NULL"
        ).fetchall()
        for i in range(0, len(rows), batch):
            part = rows[i:i + batch]
            self.collection.upsert(ids=[r["sentence_id"] for r in part],
                                   documents=[r["original_text"] for r in part],
                                   metadatas=[{"doc_id": r["doc_id"], "page": int(r["page"])} for r in part])
            with conn:
                conn.executemany("INSERT INTO sentence_vec_done(sentence_id) VALUES (?)",
                                 [(r["sentence_id"],) for r in part])
        return len(rows)

    def search(self, question: str, k: int) -> list[Passage]:
        self.refresh_index()
        names = current_documents(self.store)
        if not names or not question.strip():
            return []
        res = self.collection.query(query_texts=[question], n_results=max(k * 4, 10),
                                    where={"doc_id": {"$in": list(names)}})
        ids = (res.get("ids") or [[]])[0]
        dists = (res.get("distances") or [[None] * len(ids)])[0]
        # the collection uses cosine distance (1 - cosine similarity)
        sims = {sid: max(0.0, 1.0 - float(d)) for sid, d in zip(ids, dists) if d is not None}
        hits = [(sid, sims.get(sid, 0.0)) for sid in ids]
        passages = build_passages(self.store, hits, query_terms(question), self.window_sentences, names,
                                  similarities=sims, found_by="meaning")
        passages.sort(key=lambda p: -(p.similarity or 0.0))
        return passages[:k]


def open_chroma_collection(path: str, name: str = "library_sentences", model_dir: str | None = None) -> Any:
    """Open (or make) the ChromaDB store on disk. Needs chromadb installed (ask Rabia first).
    `model_dir`: keep ChromaDB's small embedding model in this folder instead of the user's
    home folder (the laptop test keeps everything inside its own folder)."""
    try:
        import chromadb  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise RuntimeError("Meaning search needs ChromaDB, which is not installed. "
                           "Set vector_search.enabled: false in config.yaml, or install it after approval.") from exc
    from chromadb.config import Settings  # type: ignore
    client = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
    kwargs: dict = {}
    if model_dir:
        from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2  # type: ignore

        class _LocalMiniLM(ONNXMiniLM_L6_V2):
            DOWNLOAD_PATH = Path(model_dir) / ONNXMiniLM_L6_V2.MODEL_NAME

        kwargs["embedding_function"] = _LocalMiniLM()
    # cosine distance, so 1 - distance is the cosine similarity used by questions.min_similarity
    return client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"}, **kwargs)


class HybridRetriever:
    """Joins several result lists with reciprocal rank fusion; a passage found by both ranks first."""

    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60):
        self.retrievers = retrievers
        self.rrf_k = rrf_k

    def missing_names(self, question: str) -> list[str]:
        for r in self.retrievers:
            if hasattr(r, "missing_names"):
                return r.missing_names(question)
        return []

    def search(self, question: str, k: int) -> list[Passage]:
        scores: dict[tuple, float] = {}
        best: dict[tuple, Passage] = {}
        for r in self.retrievers:
            for rank, p in enumerate(r.search(question, k * 2)):
                key = (p.doc_id, p.page, p.sentence_ids[0] if p.sentence_ids else "")
                scores[key] = scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank + 1)
                if key not in best:
                    best[key] = p
                else:
                    b = best[key]
                    if len(p.terms_matched) > len(b.terms_matched):
                        b.terms_matched = p.terms_matched
                    if p.similarity is not None:
                        b.similarity = max(b.similarity or 0.0, p.similarity)
                    if p.term_share is not None:
                        b.term_share = max(b.term_share or 0.0, p.term_share)
                    b.found_by |= p.found_by
        order = sorted(scores, key=lambda key: -scores[key])
        out = []
        for key in order[:k]:
            p = best[key]
            p.score = scores[key]
            out.append(p)
        return out
