"""Finds papers in arXiv, Crossref and Semantic Scholar. Read-only; no account and no key.

- Every record comes from one of these three services. Nothing is made up or filled in by a model.
- The same paper found in several places becomes one record.
- A link is shown only when it was just checked: a DOI must be registered at doi.org, any other
  address must open. Records whose link fails are left out, and the page says how many.
- Retractions come from Crossref (which includes the Retraction Watch list) and from "withdrawn" notes
  on arXiv. Without a DOI the status is "not known", never "fine".
Only the typed search words are sent out. Text from papers, notes and drafts is not.
"""
from __future__ import annotations

import hashlib
import html
import json
import math
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from typing import Callable

from .backup import now
from .retrieval import STOPWORDS
from .store import Store

AGENT = "research-assistant/1.0"
MAX_PDF = 80_000_000
RETRACTED, CLEAR, UNKNOWN = "retracted", "no retraction known", "not known"
_KINDS = {"journal-article", "proceedings-article", "posted-content", "book-chapter", "book", "monograph", "report",
          "dissertation"}


class SearchProblem(RuntimeError):
    """One service could not be used. The message is for the user."""


@dataclass
class Record:
    title: str
    authors: list[str] = field(default_factory=list)
    year: int = 0
    venue: str = ""
    abstract: str = ""
    doi: str = ""
    arxiv_id: str = ""
    url: str = ""                 # the checked link
    pdf_url: str = ""
    citations: int | None = None
    found_in: list[str] = field(default_factory=list)
    retraction: str = UNKNOWN
    retraction_note: str = ""

    @property
    def key(self) -> str:
        base = self.doi or self.arxiv_id or f"{plain(self.title)}{self.year}"
        return hashlib.sha256(base.lower().encode()).hexdigest()[:16]


@dataclass
class Found:
    records: list[Record]
    problems: list[str] = field(default_factory=list)
    left_out: int = 0             # records without a working link


# --------------------------------------------------------------------------- internet
def fetch(url: str, timeout: float = 25, limit: int = 20_000_000) -> tuple[int, bytes]:
    """(status, body). Status 0: no connection."""
    req = urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(limit + 1)
    except urllib.error.HTTPError as exc:
        return exc.code, b""
    except (OSError, ValueError):
        return 0, b""


Fetch = Callable[..., "tuple[int, bytes]"]


def _ask(get: Fetch, url: str, name: str, tries: int = 3, wait: float = 3.0, grow: bool = True) -> bytes:
    code = 0
    for i in range(tries):
        code, body = get(url)
        if code == 200:
            return body
        if code not in (0, 429, 500, 502, 503, 504):
            break
        if i + 1 < tries:
            time.sleep(wait * (i + 1) if grow else wait)
    why = {0: "it cannot be reached", 429: "it is busy (too many searches)"}.get(code, f"it answered with error {code}")
    raise SearchProblem(f"{name} was left out: {why}. The results come from the other services. Try again in a few minutes.")


# --------------------------------------------------------------------------- text helpers
def plain(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", text)


def clean(text: str | None) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", html.unescape(text or "")))
    return re.sub(r"\s+", " ", text).strip()


def clean_doi(doi: str | None) -> str:
    d = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", (doi or "").strip(), flags=re.I).lower()
    return d if re.fullmatch(r"10\.\d{4,9}/\S+", d) else ""


def _arxiv_of(doi: str) -> str:
    m = re.fullmatch(r"10\.48550/arxiv\.(.+)", doi, re.I)
    return re.sub(r"v\d+$", "", m.group(1)) if m else ""


def words_of(query: str) -> list[str]:
    out = []
    for w in re.findall(r"[^\W_]+(?:-[^\W_]+)*", query):
        if w.lower() not in STOPWORDS and w not in out:
            out.append(w)
    return out[:12]


# --------------------------------------------------------------------------- the three services
def search_arxiv(query: str, n: int = 20, get: Fetch = fetch, wait: float = 3.0) -> list[Record]:
    words = words_of(query)
    phrase = re.sub(r'["()\\:]', " ", query).strip()
    tries = [f'ti:"{phrase}"', " AND ".join(f"all:{w}" for w in words)]
    if len(words) > 4:                     # a long question: its longest words
        tries.append(" AND ".join(f"all:{w}" for w in sorted(words, key=len, reverse=True)[:4]))
    out: dict[str, Record] = {}
    for i, q in enumerate(t for t in tries if t):
        if i:
            time.sleep(wait)               # arXiv asks for 3 seconds between requests
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {"search_query": q, "start": 0, "max_results": n, "sortBy": "relevance"})
        for r in read_arxiv(_ask(get, url, "arXiv", wait=wait)):
            out.setdefault(r.arxiv_id, r)
        if len(out) >= n:
            break
    return list(out.values())[:n]


def read_arxiv(body: bytes) -> list[Record]:
    a = "{http://www.w3.org/2005/Atom}"
    x = "{http://arxiv.org/schemas/atom}"
    try:
        root = ET.fromstring(body)
    except ET.ParseError as exc:
        raise SearchProblem("arXiv was left out: its answer could not be read. Try again in a few minutes.") from exc
    out = []
    for e in root.findall(f"{a}entry"):
        m = re.search(r"arxiv\.org/abs/(.+?)(v\d+)?$", (e.findtext(f"{a}id") or "").strip())
        title = clean(e.findtext(f"{a}title"))
        if not m or not title:
            continue
        note = clean(e.findtext(f"{x}comment"))
        gone = bool(re.search(r"\bwithdrawn\b", note + " " + clean(e.findtext(f"{a}summary"))[:200], re.I))
        out.append(Record(
            title=title, authors=[clean(n.findtext(f"{a}name")) for n in e.findall(f"{a}author")],
            year=int((e.findtext(f"{a}published") or "0")[:4] or 0), venue=clean(e.findtext(f"{x}journal_ref")) or "arXiv",
            abstract=clean(e.findtext(f"{a}summary")), doi=clean_doi(e.findtext(f"{x}doi")), arxiv_id=m.group(1),
            url=f"https://arxiv.org/abs/{m.group(1)}", pdf_url=f"https://arxiv.org/pdf/{m.group(1)}", found_in=["arXiv"],
            retraction=RETRACTED if gone else UNKNOWN,
            retraction_note="arXiv says this paper was withdrawn." if gone else ""))
    return out


def search_crossref(query: str, n: int = 20, get: Fetch = fetch, wait: float = 3.0) -> list[Record]:
    def ask(**params) -> list[Record]:
        url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
        items = _items(_ask(get, url, "Crossref", wait=wait), "Crossref", "message", "items")
        return [r for r in map(read_crossref, items) if r]

    out = ask(**{"query.bibliographic": query, "rows": n})
    # the best known papers whose title holds the search words; Crossref's own order often hides them
    want = {plain(w) for w in words_of(query)}
    if len(want) > 1:
        known = ask(**{"query.title": query, "rows": 40, "sort": "is-referenced-by-count", "order": "desc"})
        have = {r.doi for r in out}
        out += [r for r in known if r.doi not in have
                and len(want & {plain(w) for w in words_of(r.title)}) >= 0.6 * len(want)]
    return out


def _items(body: bytes, name: str, *path: str) -> list[dict]:
    try:
        data = json.loads(body)
        for p in path:
            data = data.get(p) or {}
        return [x for x in data or [] if isinstance(x, dict)]
    except (ValueError, AttributeError, TypeError) as exc:
        raise SearchProblem(f"{name} was left out: its answer could not be read. Try again in a few minutes.") from exc


def read_crossref(item: dict) -> Record | None:
    title, doi = clean(" ".join(item.get("title") or [])), clean_doi(item.get("DOI"))
    if not title or not doi or item.get("type") not in _KINDS:
        return None
    date = ((item.get("issued") or {}).get("date-parts") or [[0]])[0]
    names = [clean(f"{a.get('given', '')} {a.get('family', '')}") or clean(a.get("name")) for a in item.get("author") or []]
    state, note = crossref_retraction(item)
    return Record(title=title, authors=[x for x in names if x], year=int(date[0] or 0) if date else 0,
                  venue=clean(" ".join((item.get("container-title") or [])[:1])), abstract=clean(item.get("abstract")),
                  doi=doi, arxiv_id=_arxiv_of(doi), url=f"https://doi.org/{doi}",
                  citations=item.get("is-referenced-by-count"), found_in=["Crossref"], retraction=state, retraction_note=note)


def crossref_retraction(item: dict) -> tuple[str, str]:
    for u in item.get("updated-by") or []:
        kind = str(u.get("type", "")).lower().replace("_", " ")
        if kind in ("retraction", "withdrawal", "removal", "partial retraction"):
            date = ((u.get("updated") or {}).get("date-parts") or [[""]])[0]
            when = f" on {'-'.join(f'{int(d):02d}' for d in date)}" if date and date[0] else ""
            return RETRACTED, f"Crossref lists a {kind}{when}: https://doi.org/{clean_doi(u.get('DOI'))}".rstrip(": ")
    if re.match(r"\W*(retracted|withdrawn)\b", clean(" ".join(item.get("title") or [])), re.I):
        return RETRACTED, "The title itself says it is retracted or withdrawn."
    return CLEAR, ""


def search_semantic_scholar(query: str, n: int = 20, get: Fetch = fetch, wait: float = 3.0) -> list[Record]:
    url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode({
        "query": query.replace("-", " "), "limit": n,
        "fields": "title,authors,year,venue,abstract,externalIds,url,openAccessPdf,citationCount"})
    out = []
    for p in _items(_ask(get, url, "Semantic Scholar", tries=12, wait=wait * 0.7, grow=False), "Semantic Scholar", "data"):
        ids, title = p.get("externalIds") or {}, clean(p.get("title"))
        if not title:
            continue
        doi = clean_doi(ids.get("DOI"))
        ax = str(ids.get("ArXiv") or "") or _arxiv_of(doi)
        out.append(Record(
            title=title, authors=[clean(a.get("name")) for a in p.get("authors") or []], year=int(p.get("year") or 0),
            venue=clean(p.get("venue")), abstract=clean(p.get("abstract")), doi=doi, arxiv_id=ax,
            url=f"https://doi.org/{doi}" if doi else f"https://arxiv.org/abs/{ax}" if ax else str(p.get("url") or ""),
            pdf_url=f"https://arxiv.org/pdf/{ax}" if ax else str((p.get("openAccessPdf") or {}).get("url") or ""),
            citations=p.get("citationCount"), found_in=["Semantic Scholar"]))
    return out


# --------------------------------------------------------------------------- one list
def same_paper(a: Record, b: Record) -> bool:
    if a.doi and a.doi == b.doi or a.arxiv_id and a.arxiv_id == b.arxiv_id:
        return True
    if len(plain(a.title)) < 15 or plain(a.title) != plain(b.title):
        return False
    first = [plain(r.authors[0].split()[-1]) if r.authors and r.authors[0].split() else "" for r in (a, b)]
    return first[0] == first[1] and (not a.year or not b.year or abs(a.year - b.year) <= 3)


def join(a: Record, b: Record) -> None:
    """Adds to `a` what only `b` knows."""
    preprint = lambda r: not r.doi or r.doi.startswith("10.48550/")
    if preprint(a) and not preprint(b):    # the published version is the better reference
        a.doi, a.url, a.venue, a.year = b.doi, b.url, b.venue or a.venue, b.year or a.year
    for f in ("doi", "arxiv_id", "abstract", "pdf_url", "venue", "year", "url", "authors"):
        if not getattr(a, f):
            setattr(a, f, getattr(b, f))
    if a.arxiv_id:
        a.pdf_url = f"https://arxiv.org/pdf/{a.arxiv_id}"
    a.citations = max((c for c in (a.citations, b.citations) if c is not None), default=None)
    a.found_in += [s for s in b.found_in if s not in a.found_in]
    if a.retraction != RETRACTED and b.retraction != UNKNOWN:
        a.retraction, a.retraction_note = b.retraction, b.retraction_note


def merge(lists: list[list[Record]], query: str) -> list[Record]:
    """Best first: high in several lists, and a title close to the search words."""
    out: list[Record] = []
    score: list[float] = []
    q = plain(query)
    want = {w.lower() for w in words_of(query)}
    for records in lists:
        for rank, r in enumerate(records):
            at = next((i for i, have in enumerate(out) if same_paper(have, r)), None)
            if at is None:
                out.append(r)
                have = {w.lower() for w in words_of(r.title)}
                close = 0.05 * len(want & have) / (len(want) or 1)
                score.append(close + (0.2 if SequenceMatcher(None, q, plain(r.title)).ratio() > 0.92 else 0))
                at = len(out) - 1
            else:
                join(out[at], r)
            score[at] += 1 / (20 + rank)
    for i, r in enumerate(out):            # a much cited paper before one with a copied title
        score[i] += 0.015 * math.log10(1 + (r.citations or 0))
    return [out[i] for i in sorted(range(len(out)), key=lambda i: -score[i])]


def link_works(r: Record, get: Fetch = fetch) -> bool:
    """A DOI must be registered (publishers often block programs, so the page itself is not opened)."""
    if r.doi:
        code, body = get(f"https://doi.org/api/handles/{urllib.parse.quote(r.doi)}")
        try:
            if code == 200 and json.loads(body).get("responseCode") == 1:
                r.url = f"https://doi.org/{r.doi}"
                return True
        except (ValueError, AttributeError):
            pass
    if r.arxiv_id:
        code, _ = get(f"https://arxiv.org/abs/{r.arxiv_id}")
        if code == 200:
            r.url = f"https://arxiv.org/abs/{r.arxiv_id}"
            return True
        return False
    if r.doi or not r.url.startswith("https://"):
        return False
    return get(r.url)[0] in (200, 202)


def check_retractions(records: list[Record], get: Fetch = fetch) -> str:
    """Asks Crossref about every DOI that did not come from Crossref. Returns a problem, or ""."""
    todo = {r.doi: r for r in records if r.doi and r.retraction == UNKNOWN and not r.doi.startswith("10.48550/")}
    if not todo:
        return ""
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode(
        {"filter": ",".join(f"doi:{d}" for d in todo), "rows": len(todo)})
    try:
        for item in _items(_ask(get, url, "Crossref"), "Crossref", "message", "items"):
            r = todo.get(clean_doi(item.get("DOI")))
            if r:
                r.retraction, r.retraction_note = crossref_retraction(item)
    except SearchProblem:
        return "Retractions could not be checked for some papers. They are marked 'not known'."
    return ""


def find_papers(query: str, n: int = 20, get: Fetch = fetch, wait: float = 3.0, year_from: int = 0) -> Found:
    """Never raises for a service problem: `problems` says what was left out."""
    query = " ".join(query.split())[:300]
    if not words_of(query):
        return Found([], ["Please type at least one search word."])
    problems: list[str] = []

    def run(f) -> list[Record]:
        try:
            return f(query, n, get, wait)
        except SearchProblem as exc:
            problems.append(str(exc))
        except Exception as exc:
            problems.append(f"{f.__name__.removeprefix('search_')} was left out ({type(exc).__name__}). Try again later.")
        return []

    with ThreadPoolExecutor(3) as pool:
        lists = list(pool.map(run, (search_semantic_scholar, search_arxiv, search_crossref)))
    if len(problems) == 3:
        return Found([], ["No search service can be reached. Check the internet connection and try again.", *problems])
    records = [r for r in merge(lists, query) if not year_from or r.year >= year_from][:n + 5]
    note = check_retractions(records, get)
    if note:
        problems.append(note)
    with ThreadPoolExecutor(5) as pool:
        ok = list(pool.map(lambda r: link_works(r, get), records))
    return Found([r for r, good in zip(records, ok) if good][:n], problems, ok.count(False))


def get_pdf(r: Record, get: Fetch = fetch) -> bytes:
    if not r.pdf_url.startswith("https://"):
        raise SearchProblem("No free PDF is known for this paper. Open the link, download the PDF if you may, and add it "
                            "on the Library page.")
    code, data = get(r.pdf_url, timeout=90, limit=MAX_PDF)
    if code != 200 or b"%PDF" not in data[:1024] or len(data) > MAX_PDF:
        raise SearchProblem("The PDF could not be downloaded by the app (some sites only allow a person). Open the link, "
                            "download it, and add it on the Library page.")
    return data


# --------------------------------------------------------------------------- kept with the Library
SCHEMA = """
CREATE TABLE IF NOT EXISTS search_log (id TEXT PRIMARY KEY, at TEXT NOT NULL, query TEXT NOT NULL,
    records TEXT NOT NULL, problems TEXT NOT NULL, left_out INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS paper_records (paper TEXT PRIMARY KEY, at TEXT NOT NULL, record TEXT NOT NULL);
"""       # paper_records: the record behind a Library PDF; `paper` is the document's ID


def prepare(store: Store) -> None:
    store.conn.executescript(SCHEMA)


def remember(store: Store, query: str, found: Found) -> None:
    import uuid
    with store.conn:
        store.conn.execute("INSERT INTO search_log VALUES (?,?,?,?,?,?)", (
            uuid.uuid4().hex, now(), query, json.dumps([asdict(r) for r in found.records], ensure_ascii=False),
            json.dumps(found.problems), found.left_out))


def searches(store: Store, n: int = 20) -> list[dict]:
    rows = store.conn.execute("SELECT * FROM search_log ORDER BY at DESC, rowid DESC LIMIT ?", (n,)).fetchall()
    return [dict(id=r["id"], at=r["at"], query=r["query"], found=Found(
        [Record(**x) for x in json.loads(r["records"])], json.loads(r["problems"]), r["left_out"])) for r in rows]


def link_to_library(store: Store, doc_id: str, r: Record) -> None:
    with store.conn:
        store.conn.execute("INSERT INTO paper_records VALUES (?,?,?) ON CONFLICT(paper) DO UPDATE SET "
                           "at = excluded.at, record = excluded.record", (doc_id, now(), json.dumps(asdict(r), ensure_ascii=False)))


def library_records(store: Store) -> dict[str, Record]:
    return {r["paper"]: Record(**json.loads(r["record"])) for r in store.conn.execute("SELECT * FROM paper_records")}
