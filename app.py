"""The page the user sees. Started by research_assistant/service.py."""
from __future__ import annotations

import hashlib
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

from research_assistant import history, insights, literature, paper_search
from research_assistant.answer import ask_library
from research_assistant.config import load_config
from research_assistant.hours import HoursCounter
from research_assistant.ingest import ingest_file
from research_assistant.llm import make_llm
from research_assistant.quotes import find_pdf
from research_assistant.retrieval import current_documents
from research_assistant.search import open_search, paper_title
from research_assistant.service import Status, read_save_record, save_now
from research_assistant.store import Store
from research_assistant.worker import Worker

ROOT = Path(__file__).resolve().parent
CFG = load_config(ROOT / "config.yaml")
STATUS = Status(CFG.data_dir / "status.json")
PAGES = ["Home", "Search", "Library", "Questions", "Literature"]
FOLDERS = (CFG.papers_dir,)


@st.cache_resource
def shared() -> dict:
    """One search index and one lock for the whole app: ChromaDB must be used by one task at a time."""
    return {"lock": threading.Lock(), "search_note": "", "worker": Worker()}


def ago(stamp: str) -> str:
    if not stamp:
        return "never"
    minutes = int((datetime.now(timezone.utc) - datetime.fromisoformat(stamp)).total_seconds() // 60)
    if minutes < 1:
        return "just now"
    if minutes < 60:
        return f"{minutes} min ago"
    return f"{minutes // 60} h ago" if minutes < 1440 else f"{minutes // 1440} day(s) ago"


# --------------------------------------------------------------------------- side bar: save, hours, stop
def do_save(reason: str) -> bool:
    with st.spinner("Saving to your private repo..."):
        r = save_now(CFG, reason)
    (st.success if r.ok else st.error)(r.message)
    return r.ok


@st.fragment(run_every=20)
def live_status() -> None:
    record = read_save_record(CFG)
    st.markdown(f"**Last saved:** {ago(record.get('saved_at', ''))}")
    if record.get("problem"):
        st.error("Not saved. " + record["problem"])
    h = HoursCounter(CFG.data_dir / "usage").this_month()
    st.markdown(f"**Hours this month:** {h['hours']} of about {h['free_hours']} free")
    if h["left"] < 5:
        st.warning(f"About {h['left']} free hours are left this month.")
    busy_note()
    model = STATUS.read().get("model", {})
    if model.get("state") == "working":
        st.info("Language model: " + model.get("text", ""))
    elif model.get("state") == "problem":
        st.error(model.get("text", ""))


def busy_note() -> None:
    """What the background is doing, on every page."""
    w = shared()["worker"].state
    if w.running:
        st.progress(w.done / w.total if w.total else 0.0, f"{w.name}: {w.text}")


def sidebar() -> str:
    with st.sidebar:
        st.title("Research assistant")
        page = st.radio("Go to", PAGES, key="page", label_visibility="collapsed")
        st.divider()
        live_status()
        if st.button("Save now", width="stretch"):
            do_save("Save now")
        st.divider()
        st.markdown("**Finished for today?** Save, then stop the codespace so it does not use up your free hours.")
        if st.button("Save and stop", width="stretch"):
            if do_save("before stopping"):
                st.link_button("Open GitHub to stop it", "https://github.com/codespaces", width="stretch")
                st.caption("Next to the green 'Active' codespace, press the three dots, then 'Stop codespace'. "
                           "If you forget, GitHub stops it by itself after about 30 minutes without use.")
        st.caption("Hours are counted by this app. The exact number is on "
                   "[GitHub's billing page](https://github.com/settings/billing).")
    return page


# --------------------------------------------------------------------------- pages
def home(store: Store) -> None:
    st.header("Home")
    status = STATUS.read()
    papers = len(current_documents(store))
    asked = history.count(store)
    record = read_save_record(CFG)
    ready = status.get("model", {}).get("state") == "ready"
    lit = literature.table(store)
    cells = sum(len(c) for c in lit.values())
    found_any = bool(paper_search.searches(store, 1))
    mine = insights.project(store)
    with st.expander("My topic and notes", expanded=not mine["topic"]):
        with st.form("topic"):
            topic = st.text_input("Topic", mine["topic"], placeholder="Short text classification with small models")
            notes = st.text_area("Notes", mine["notes"], placeholder="What I want to find out, ideas, things to remember")
            if st.form_submit_button("Keep"):
                insights.save_project(store, topic, notes)
                st.rerun()
    steps = [
        ("problem" if record.get("problem") else "done" if record.get("saved_at") else "next",
         "Automatic saving", record.get("problem") or "Your work is saved to your private repo seconds after each change."),
        ("done" if ready else "problem" if status.get("model", {}).get("state") == "problem" else "next",
         "Language model", status.get("model", {}).get("text", "") if not ready else "Ready."),
        ("done" if mine["topic"] else "next", "Topic and notes", mine["topic"] or "Write your topic above."),
        ("done" if found_any else "next", "Search papers", "Go to Search to find more." if found_any
         else "Go to Search. It looks in arXiv, Crossref and Semantic Scholar."),
        ("done" if papers else "next", "Add papers", f"{papers} paper(s) in your Library." if papers
         else "Go to Library and add your PDFs."),
        ("done" if asked else "next", "Ask questions", f"{asked} question(s) asked." if asked
         else "Go to Questions. Every answer comes with a quote and its page."),
        ("done" if papers and not literature.todo(store) else "next", "Literature table",
         f"{cells} of {papers * len(literature.FIELDS)} cells filled." if papers else "Add papers first. Then go to Literature."),
        ("done" if insights.gaps_now(store) and insights.pairs_now(store) else "next", "Contradictions and gaps",
         "On the Literature page, after the table."),
    ]
    for state, name, text in steps:
        icon = {"done": ":material/check_circle:", "next": ":material/arrow_forward:", "problem": ":material/error:"}[state]
        with st.container(border=True):
            st.markdown(f"{icon} **{name}** ({state})")
            st.write(text)
    st.caption("Coming in the next stages: GitHub results, image reader, fact sheet, writer, checker and export.")


def safe_name(name: str) -> str:
    stem = re.sub(r"[^\w .()-]", "_", Path(name).stem).strip(" .") or "paper"
    return stem[:120] + ".pdf"


def plain_reason(status: str) -> str:
    return {"encrypted": "It is locked with a password. Open it, save a copy without the password, and add that.",
            "empty": "It has no text and no pictures. Check that it is the right file.",
            }.get(status, "The file is damaged or is not a real PDF. Download it again and add the new copy.")


def add_files(store: Store, uploads: list) -> None:
    CFG.papers_dir.mkdir(parents=True, exist_ok=True)
    bar = st.progress(0.0, "Reading")
    for i, up in enumerate(uploads):
        bar.progress(i / len(uploads), f"Reading {up.name}")
        data = up.getvalue()
        target = CFG.papers_dir / safe_name(up.name)
        n = 2
        while target.exists() and target.read_bytes() != data:      # never replace another paper
            target = CFG.papers_dir / f"{Path(safe_name(up.name)).stem} ({n}).pdf"
            n += 1
        target.write_bytes(data)
        try:
            r = ingest_file(store, target, CFG.pdf)
        except Exception as exc:
            st.error(f"{up.name}: could not be read ({type(exc).__name__}: {exc}). The other files are not affected.")
            continue
        if r.status == "ok":
            st.success(f"{up.name}: {r.pages} pages read.")
        elif r.status in ("unchanged", "duplicate"):
            st.info(f"{up.name}: already in your Library.")
        elif r.sentences:
            st.warning(f"{up.name}: {r.message}")
        elif r.status == "scanned":
            st.warning(f"{up.name}: this is a scan (pictures of pages), so its text cannot be read yet. It is kept; the "
                       "image reader comes in stage C. If you can, add a version with real text.")
        else:
            store.forget_path(str(target.resolve()))
            target.unlink(missing_ok=True)
            st.error(f"{up.name}: not added. {plain_reason(r.status)}")
        if r.layout_uncertain_pages:
            st.warning(f"{up.name}: the reading order may be wrong on page(s) "
                       f"{', '.join(map(str, r.layout_uncertain_pages))}. Check them before you use them.")
    bar.progress(1.0, "Preparing the search")
    prepare_search(store, lambda k, n: bar.progress(k / n if n else 1.0, f"Preparing the search: paper {k} of {n}"))
    bar.empty()


# --------------------------------------------------------------------------- search
def show_status(r) -> None:
    if r.retraction == paper_search.RETRACTED:
        st.error(f"RETRACTED. Do not use this paper as evidence. {r.retraction_note}")
    elif r.retraction == paper_search.CLEAR:
        st.caption(f"[Link]({r.url}) checked. No retraction is known to Crossref.")
    else:
        st.caption(f"[Link]({r.url}) checked. Whether it was retracted is not known (no publisher record).")


def add_found(store: Store, r) -> None:
    """Downloads the free PDF and reads it into the Library."""
    try:
        with st.spinner("Downloading the PDF"):
            data = paper_search.get_pdf(r)
    except paper_search.SearchProblem as exc:
        st.warning(str(exc))
        return

    class Upload:
        name = f"{re.sub(r'[^A-Za-z0-9 -]', '', r.title)[:80].strip() or 'paper'}.pdf"

        def getvalue(self) -> bytes:
            return data

    add_files(store, [Upload()])
    doc_id = hashlib.sha256(data).hexdigest()
    if doc_id in current_documents(store):
        paper_search.link_to_library(store, doc_id, r)


def search_page(store: Store) -> None:
    st.header("Search")
    st.caption("Looks in arXiv, Crossref and Semantic Scholar. Only your search words are sent to them.")
    with st.form("find"):
        q = st.text_input("What are you looking for?", st.session_state.pop("next_search", "") or insights.project(store)["topic"],
                          placeholder="graph neural networks for traffic prediction")
        year = st.number_input("Only from this year on (0 = all years)", 0, 2100, 0)
        go = st.form_submit_button("Search", type="primary")
    if go and q.strip():
        with st.spinner("Searching and checking every link. This takes up to a minute."):
            found = paper_search.find_papers(q, year_from=int(year))
        paper_search.remember(store, q, found)
    past = paper_search.searches(store)
    if not past:
        return
    at = 0
    if len(past) > 1:
        at = st.selectbox("Show", range(len(past)), format_func=lambda i: f"{past[i]['query']} ({ago(past[i]['at'])})",
                          key=f"past{len(past)}{past[0]['id'][:6]}")
    f = past[at]["found"]
    for p in f.problems:
        st.warning(p)
    if f.left_out:
        st.info(f"{f.left_out} record(s) are not shown because their link does not work.")
    if not f.records:
        st.info("Nothing found. Try fewer or other words.")
    here = {r.key for r in paper_search.library_records(store).values()}
    for r in f.records:
        with st.container(border=True):
            st.markdown(f"**{r.title}**".replace("$", r"\$"))
            who = ", ".join(r.authors[:4]) + (" and others" if len(r.authors) > 4 else "")
            st.write(" · ".join(x for x in (who, str(r.year or ""), r.venue, f"cited {r.citations} times" if r.citations else "",
                                            "found in " + ", ".join(r.found_in)) if x))
            show_status(r)
            if r.abstract and st.checkbox("Show the abstract", key=f"abs{at}{r.key}"):
                st.text(r.abstract)
            if r.key in here:
                st.caption(":material/check: In your Library")
            elif r.pdf_url:
                if st.button("Add the PDF to my Library", key=f"add{at}{r.key}"):
                    add_found(store, r)
            else:
                st.caption("No free PDF is known. Open the link; if you can download the PDF, add it on the Library page.")


def prepare_search(store: Store, progress=None):
    box = shared()
    with box["lock"]:
        search, note = open_search(store, CFG.path(CFG.vector_search["path"]), bool(CFG.vector_search.get("enabled")))
        if search.index is not None:
            search.index.refresh(progress)
        box["search_note"] = note
    return search


def show_page(store: Store, doc_id: str, page: int, quote: str = "") -> None:
    """A picture of the PDF page, with the quote marked."""
    pdf = find_pdf(store, doc_id, (CFG.papers_dir,))
    if pdf is None:
        st.warning("The PDF file is not in this codespace, so the page cannot be shown.")
        return
    import pymupdf
    with pymupdf.open(str(pdf)) as doc:
        pg = doc[page - 1]
        words = quote.split()
        for i in range(0, len(words), 6):
            piece = " ".join(words[i:i + 6])
            if len(piece) > 12:
                for rect in pg.search_for(piece)[:2]:
                    pg.draw_rect(rect, color=None, fill=(1, 0.85, 0.2), fill_opacity=0.4)
        st.image(pg.get_pixmap(dpi=110).tobytes("png"), caption=f"{pdf.name}, page {page}")


def library(store: Store) -> None:
    st.header("Library")
    with st.form("add", clear_on_submit=True):
        ups = st.file_uploader("Add PDFs", type=["pdf"], accept_multiple_files=True)
        go = st.form_submit_button("Add to Library", type="primary")
    if go and ups:
        add_files(store, ups)
    elif go:
        st.info("Choose one or more PDFs first.")
    docs = store.conn.execute(
        "SELECT DISTINCT d.* FROM documents d JOIN files f ON f.doc_id = d.doc_id ORDER BY d.read_at DESC").fetchall()
    if not docs:
        st.info("No papers yet. Drop PDFs above, or find some on the Search page.")
    known = paper_search.library_records(store)
    for d in docs:
        with st.expander(f"{d['title'] or d['file_name']}"):
            st.write(f"File: {d['file_name']}. Pages: {d['page_count']}. {d['message']}")
            if d["doc_id"] in known:
                show_status(known[d["doc_id"]])
            unsure = [r["page"] for r in store.uncertain_pages(d["doc_id"])]
            if unsure:
                st.warning(f"Reading order may be wrong on page(s) {', '.join(map(str, unsure))}.")
            seen: list[str] = []
            for c in store.chunks(d["doc_id"]):
                line = f"p. {c['page_start']}: {c['section_number']} {c['section']}".replace("  ", " ")
                if c["section"] not in seen:
                    seen.append(c["section"])
                    st.text(line)
            if d["page_count"] and st.checkbox("Show a page", key="show" + d["doc_id"]):
                n = st.number_input("Page", 1, d["page_count"], key="n" + d["doc_id"])
                show_page(store, d["doc_id"], int(n))


def show_answer(store: Store, a, key: str) -> None:
    if a["status"] == "error":
        st.error(a["text"])
        return
    if a["status"] == "not_found":
        st.markdown("**Not found**")
        st.write("Your papers do not seem to state this. Try naming the paper, or use other words.")
    else:
        st.markdown(f"**{a['text']}**")
        with st.container(border=True):
            st.text(a["quote"])
            st.caption(f":material/verified: On this page: {a['title'] or a['file_name']}, {a['pages']}")
        if st.checkbox("Show the page", key="page" + key):
            show_page(store, a["doc_id"], a["page"], a["quote"])
    for n in a["notes"]:
        st.info(n)


def questions(store: Store) -> None:
    st.header("Questions")
    if not current_documents(store):
        st.info("Your Library is empty. Add a PDF on the Library page first.")
        return
    state = STATUS.read().get("model", {})
    ready = state.get("state") == "ready"
    if not ready:
        st.warning("The language model is not ready yet. " + state.get("text", ""))
    with st.form("ask"):
        q = st.text_input("Ask your papers", placeholder="What learning rate does the BERT paper use?")
        go = st.form_submit_button("Ask", type="primary", disabled=not ready)
    if go and q.strip():
        start = time.time()
        with st.status("Working. This can take a minute or two.", expanded=True) as box:
            say = lambda t: box.write(f"{t} ({time.time() - start:.0f} s)")
            if shared()["worker"].state.running:
                say("Waiting for the background work to finish its current step (up to two minutes)")
            search = prepare_search(store)
            with shared()["lock"]:
                a = ask_library(q, store, search, make_llm(CFG.llm),
                                dict(CFG.answers, context_tokens=CFG.llm["context_tokens"], folders=(CFG.papers_dir,)), say)
            history.add(store, a)
            box.update(label=f"Done in {a.seconds:.0f} seconds", state="complete", expanded=False)
        if shared()["search_note"]:
            st.warning(shared()["search_note"])
    rows = history.latest(store, 30)
    for i, a in enumerate(rows):
        if i == 0:
            st.subheader(a["question"])
            show_answer(store, a, a["id"])
            if len(rows) > 1:
                st.divider()
                st.caption("Earlier questions")
        else:
            with st.expander(a["question"]):
                show_answer(store, a, a["id"])


# --------------------------------------------------------------------------- literature
def start_work(name: str, work) -> None:
    """`work(store, search, llm, say, stop)` runs in the background with its own database connection."""
    def run(say, stop) -> str:
        with Store(CFG.database) as own:
            search = prepare_search(own)
            return work(own, search, make_llm(CFG.llm), say, stop)
    if not shared()["worker"].start(name, run):
        st.warning("Something else is still running. Wait for it, or press Stop.")


@st.fragment(run_every=5)
def show_work() -> None:
    w = shared()["worker"]
    s = w.state
    if s.running:
        st.session_state["was_running"] = True
        st.progress(s.done / s.total if s.total else 0.0, f"{s.name}: step {min(s.done + 1, s.total or 1)} of {s.total or '?'}. {s.text}")
        st.caption("You can use other pages meanwhile. Keep the codespace open. Finished steps are already saved.")
        if st.button("Stop"):
            w.stop()
        return
    if st.session_state.pop("was_running", False):
        st.rerun()                     # show the new results on the whole page
    if s.problem:
        st.error(f"{s.name} stopped. {s.problem} What is finished is kept. Press the button again to go on.")
    elif s.message:
        st.success(s.message)


def model_ready() -> bool:
    state = STATUS.read().get("model", {})
    if state.get("state") != "ready":
        st.warning("The language model is not ready yet. " + state.get("text", ""))
        return False
    return True


def show_quote(store: Store, doc_id: str, quote: str, page: int, pages: str, key: str) -> None:
    with st.container(border=True):
        st.text(quote)
        st.caption(f":material/verified: On this page: {paper_title(store, doc_id)}, {pages}")
        if st.checkbox("Show the page", key="lp" + key):
            show_page(store, doc_id, page, quote)


def tab_table(store: Store, ready: bool) -> None:
    lit = literature.table(store)
    left = literature.todo(store)
    running = shared()["worker"].state.running
    if left:
        st.write(f"{len(left)} cell(s) are empty. The app reads about one cell per minute or two "
                 f"(together about {max(1, round(len(left) * 1.5))} minutes), in the background.")
        if st.button("Fill the table", type="primary", disabled=not ready or running):
            def work(own, search, llm, say, stop) -> str:
                n = literature.fill_table(own, search, llm, say, stop, dict(context_tokens=CFG.llm["context_tokens"]), FOLDERS,
                                          shared()["lock"])
                return f"{n} cell(s) filled."
            start_work("Filling the table", work)
            st.rerun()
    text = lambda c: "" if c is None else "Not found" if c.status == "not_found" else "Problem" if c.status == "error" else \
        "\n\n".join(f"{p.value} ({p.pages})" if p.pages else f"{p.value} (my own words)" for p in c.points)
    esc = lambda t: re.sub(r"([\\`*_{}\[\]<>$|~#])", r"\\\1", t)
    if any(lit.values()):
        st.table([{"paper": esc(paper_title(store, d))[:120], **{f: esc(text(cells.get(f))) for f in literature.FIELDS}}
                  for d, cells in lit.items()])
        st.download_button("Download as a spreadsheet file (CSV)", literature.as_csv(store).encode("utf-8-sig"), "literature_table.csv")
        st.subheader("Quotes and corrections")
    for d, cells in lit.items():
        if not cells:
            continue
        with st.expander(paper_title(store, d)):
            for f in literature.FIELDS:
                c = cells.get(f)
                if c is None:
                    continue
                st.markdown(f"**{f.capitalize()}**" + (" (changed by you)" if c.made_by == "me" else ""))
                if c.status == "error":
                    st.error(c.note)
                elif c.status == "not_found":
                    st.write("Not found. The paper may not say it, or says it in words the app did not recognise.")
                for i, p in enumerate(c.points):
                    if p.quote and p.value == p.quote:
                        pass
                    else:
                        st.text(p.value)
                    if p.quote:
                        show_quote(store, d, p.quote, p.page, p.pages, f"{d[:12]}{f}{i}")
                    else:
                        st.caption("Your own words, without a quote.")
                key = f"{d[:12]}{f}{c.at}"
                if st.checkbox("Change this", key="ch" + key):
                    new = st.text_area("One point per line. A line you leave as it is keeps its quote.",
                                       "\n".join(p.value for p in c.points), key="tx" + key)
                    a, b = st.columns(2)
                    if a.button("Keep my change", key="ok" + key):
                        literature.change(store, d, f, new.splitlines())
                        st.rerun()
                    if len(literature.versions(store, d, f)) > 1 and b.button("Undo the last change", key="un" + key):
                        literature.undo(store, d, f)
                        st.rerun()


def tab_contradictions(store: Store, ready: bool) -> None:
    st.write("The app looks for sentences of two papers that speak about the same thing, and asks the language model whether they "
             "contradict each other. It is a hint, not a judgement. Read both pages before you use it.")
    if len(current_documents(store)) < 2:
        st.info("This needs at least two papers in your Library.")
        return
    pairs = insights.pairs_now(store)
    if st.button("Look for contradictions" if not pairs else "Look at more pairs", type="primary",
                 disabled=not ready or shared()["worker"].state.running):
        def work(own, search, llm, say, stop) -> str:
            if search.index is None:
                return "Meaning search is off, so claims cannot be compared. Restart the codespace and try again."
            n = insights.find_contradictions(own, search.index.embed, llm, folders=FOLDERS, say=say, stop=stop, lock=shared()["lock"])
            return f"{n} new pair(s) compared." if n else "There are no more pairs to compare."
        start_work("Looking for contradictions", work)
        st.rerun()
    found = [p for p in pairs if p["verdict"] == "contradict"]
    if pairs:
        st.write(f"{len(pairs)} pair(s) compared, {len(found)} possible contradiction(s).")
    for p in found:
        with st.container(border=True):
            st.markdown("**Contradiction, confirmed by you**" if p["made_by"] == "me" else "**Possible contradiction**")
            for i, s in enumerate(p["sides"]):
                show_quote(store, s["paper"], s["quote"], s["page"], s["pages"], f"{p['pair'][:20]}{i}")
            st.caption(f"The app's reading: one says \"{p.get('a_says', '')}\", the other \"{p.get('b_says', '')}\".")
            a, b = st.columns(2)
            if p["made_by"] != "me" and a.button("Yes, they contradict", key="y" + p["pair"]):
                insights.decide(store, p["pair"], "contradict")
                st.rerun()
            if b.button("No contradiction", key="n" + p["pair"]):
                insights.decide(store, p["pair"], "different")
                st.rerun()
    no = [p for p in pairs if p["verdict"] == "different" and p["made_by"] == "me"]
    if no:
        with st.expander(f"Dismissed by you ({len(no)})"):
            for p in no:
                st.text(" / ".join(s["quote"][:150] for s in p["sides"]))
                if st.button("Bring back", key="b" + p["pair"]):
                    insights.decide(store, p["pair"], "contradict")
                    st.rerun()


def names_of(store: Store, docs: list[str]) -> str:
    return "; ".join(paper_title(store, d)[:70] for d in docs)


def tab_gaps(store: Store, ready: bool) -> None:
    n = len(current_documents(store))
    st.write(f"A gap here means: not found in these {n} papers. It does not mean that nobody has done it. Use Search to check.")
    st.subheader("Methods and datasets never seen together")
    g = insights.gaps_now(store)
    if not any("method" in c and "dataset" in c for c in literature.table(store).values()):
        st.info("Fill the table first. This part uses its method and dataset cells.")
    elif st.button("Look for gaps" if not g else "Look again", type="primary", disabled=not ready or shared()["worker"].state.running):
        def work(own, search, llm, say, stop) -> str:
            say(0, 1, "Comparing methods and datasets")
            with shared()["lock"]:
                return f"{len(insights.find_gaps(own, llm, FOLDERS))} gap(s) found."
        start_work("Looking for gaps", work)
        st.rerun()
    if g:
        if not g["current"]:
            st.warning("Your Library has changed since then. Press Look again.")
        if not g["pairs"]:
            st.write("None found.")
        for i, x in enumerate(g["pairs"]):
            a, b = st.columns([4, 1])
            a.text(f"Not found in these {g['n']} papers: {x['method']} on {x['dataset']} ({x['kind']})")
            if b.button("Search", key=f"gs{i}"):
                st.session_state["next_search"] = f"{x['method']} {x['dataset']}"
                st.session_state["go_to"] = "Search"
                st.rerun()
        if g["pairs"]:
            st.caption("Checked by code: no page of these papers has both names. That the method fits this kind of data is the model's guess.")
    st.subheader("What the authors leave open")
    points = insights.open_points(store)
    if not points:
        st.info("Nothing yet. This comes from the limitations cells of the table.")
    for i, (d, p) in enumerate(points):
        with st.expander(f"{p.value[:140]} ({paper_title(store, d)[:50]})"):
            if p.quote:
                show_quote(store, d, p.quote, p.page, p.pages, f"op{i}")
            else:
                st.caption("Your own words, without a quote.")
    st.subheader("What the papers do not report")
    total, missing = insights.not_reported(store, FOLDERS)
    st.caption("A word search over the full text, without the references. A paper may say it in other words.")
    for what, docs in missing:
        with st.expander(f"Not found in {len(docs)} of {total} papers: {what}"):
            for d in docs:
                st.text(paper_title(store, d))


def literature_page(store: Store) -> None:
    st.header("Literature")
    if not current_documents(store):
        st.info("Your Library is empty. Add papers on the Search or Library page first.")
        return
    ready = model_ready()
    show_work()
    a, b, c = st.tabs(["Table", "Contradictions", "Gaps"])
    with a:
        tab_table(store, ready)
    with b:
        tab_contradictions(store, ready)
    with c:
        tab_gaps(store, ready)


def main() -> None:
    st.set_page_config(page_title="Research assistant", page_icon=":material/menu_book:", layout="wide" if st.session_state.get("page") == "Literature" else "centered")
    if "go_to" in st.session_state:        # set by a button on another page
        st.session_state["page"] = st.session_state.pop("go_to")
    page = sidebar()
    restore = STATUS.read().get("restore", {})
    if restore.get("state") in ("waiting", "working"):
        st.info("Restoring your saved work. This page continues by itself.")
        time.sleep(1.5)
        st.rerun()
    if restore.get("state") == "problem":
        st.error("Your saved work could not be checked. " + restore.get("text", ""))
    with Store(CFG.database) as store:
        history.prepare(store)
        paper_search.prepare(store)
        insights.prepare(store)
        {"Home": home, "Search": search_page, "Library": library, "Questions": questions,
         "Literature": literature_page}[page](store)


main()
