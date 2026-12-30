"""The page the user sees. Started by research_assistant/service.py."""
from __future__ import annotations

import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

from research_assistant import history
from research_assistant.answer import ask_library
from research_assistant.config import load_config
from research_assistant.hours import HoursCounter
from research_assistant.ingest import ingest_file
from research_assistant.llm import make_llm
from research_assistant.quotes import find_pdf
from research_assistant.retrieval import current_documents
from research_assistant.search import open_search
from research_assistant.service import Status, read_save_record, save_now
from research_assistant.store import Store

ROOT = Path(__file__).resolve().parent
CFG = load_config(ROOT / "config.yaml")
STATUS = Status(CFG.data_dir / "status.json")
PAGES = ["Home", "Library", "Questions"]


@st.cache_resource
def shared() -> dict:
    """One search index and one lock for the whole app: ChromaDB must be used by one task at a time."""
    return {"lock": threading.Lock(), "search_note": ""}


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
    model = STATUS.read().get("model", {})
    if model.get("state") == "working":
        st.info("Language model: " + model.get("text", ""))
    elif model.get("state") == "problem":
        st.error(model.get("text", ""))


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
    steps = [
        ("problem" if record.get("problem") else "done" if record.get("saved_at") else "next",
         "Automatic saving", record.get("problem") or "Your work is saved to your private repo seconds after each change."),
        ("done" if ready else "problem" if status.get("model", {}).get("state") == "problem" else "next",
         "Language model", status.get("model", {}).get("text", "") if not ready else "Ready."),
        ("done" if papers else "next", "Add papers", f"{papers} paper(s) in your Library." if papers
         else "Go to Library and add your PDFs."),
        ("done" if asked else "next", "Ask questions", f"{asked} question(s) asked." if asked
         else "Go to Questions. Every answer comes with a quote and its page."),
    ]
    for state, name, text in steps:
        icon = {"done": ":material/check_circle:", "next": ":material/arrow_forward:", "problem": ":material/error:"}[state]
        with st.container(border=True):
            st.markdown(f"{icon} **{name}** ({state})")
            st.write(text)
    st.caption("Coming in the next stages: paper search, literature table, GitHub results, writer, checker and export.")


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
        st.info("No papers yet. Drop PDFs above.")
    for d in docs:
        with st.expander(f"{d['title'] or d['file_name']}"):
            st.write(f"File: {d['file_name']}. Pages: {d['page_count']}. {d['message']}")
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
            say("Preparing the search")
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


def main() -> None:
    st.set_page_config(page_title="Research assistant", page_icon=":material/menu_book:", layout="centered")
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
        {"Home": home, "Library": library, "Questions": questions}[page](store)


main()
