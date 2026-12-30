"""Literature table, contradictions and gaps with a stand-in model."""
from __future__ import annotations

import json

import pytest

from pdf_factory import make_simple_pdf
from research_assistant import insights, literature
from research_assistant.ingest import ingest_file
from research_assistant.llm import LLMUnavailable
from research_assistant.search import LibrarySearch
from research_assistant.store import Store

A = ("We propose TreeNet, a new network for tables. We evaluate TreeNet on the CoverData dataset. TreeNet reaches an accuracy of "
     "91.5% on the test set. Dropout improves the accuracy of deep networks on small datasets.")
B = ("We present LeafFormer, a small transformer for text. We train LeafFormer on the NewsData corpus. LeafFormer needs long "
     "training. Dropout does not improve the accuracy of deep networks on small datasets.")


class Fake:
    name = "fake"

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def generate_json(self, system, prompt, schema, max_tokens=400):
        self.prompts.append(prompt)
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, Exception):
            raise r
        return r if isinstance(r, str) else json.dumps(r)


def points(*p):
    return {"points": [dict(passage=a, quote=b, value=c) for a, b, c in p]}


@pytest.fixture
def lib(tmp_path):
    with Store(tmp_path / "lib.sqlite") as s:
        docs = []
        for name, text in (("a", A), ("b", B)):
            make_simple_pdf(tmp_path / f"{name}.pdf", text)
            docs.append(ingest_file(s, tmp_path / f"{name}.pdf").doc_id)
        insights.prepare(s)
        s.docs = docs
        yield s


def fill(s, field, *replies):
    c = literature.fill_cell(s, LibrarySearch(s), Fake(*replies), s.docs[0], field)
    literature.save_cell(s, c)
    return c


def test_only_quotes_that_are_on_the_page_are_shown(lib):
    c = fill(lib, "results", points(("P1", "TreeNet reaches an accuracy of 91.5% on the test set.", "91.5% accuracy"),
                                    ("P1", "TreeNet beats every other known method by far.", "beats all")), {"verdicts": ["yes"]})
    assert c.status == "found" and [(p.value, p.page) for p in c.points] == [("91.5% accuracy", 1)]


def test_a_number_that_is_not_in_the_source_is_replaced_by_the_quote(lib):
    c = fill(lib, "results", points(("P1", "TreeNet reaches an accuracy of 91.5% on the test set.", "95.1% accuracy")),
             {"verdicts": ["yes"]})
    assert c.points[0].value == c.points[0].quote and "91.5" in c.points[0].value


def test_a_point_the_check_rejects_is_not_shown(lib):
    c = fill(lib, "method", points(("P1", "We propose TreeNet, a new network for tables.", "TreeNet")), {"verdicts": ["no"]})
    assert c.status == "not_found" and not c.points


def test_a_cut_off_reply_keeps_its_complete_points():
    raw = '{"points": [{"passage": "P1", "quote": "q", "value": "v"}, {"passage": "P2", "quo'
    assert literature.read_points(raw) == [dict(passage="P1", quote="q", value="v")]


def test_model_problem_stops_the_table_and_it_can_go_on(lib):
    ok = points(("P1", "We propose TreeNet, a new network for tables.", "TreeNet"))
    with pytest.raises(LLMUnavailable):
        literature.fill_table(lib, LibrarySearch(lib), Fake(LLMUnavailable("Ollama is not running.")))
    assert len(literature.todo(lib)) == 10
    literature.fill_table(lib, LibrarySearch(lib), Fake({"points": []}))
    assert literature.todo(lib) == []
    assert ok and all(c.status == "not_found" for cells in literature.table(lib).values() for c in cells.values())


def test_changes_keep_every_version_and_can_be_undone(lib):
    q = "We propose TreeNet, a new network for tables."
    fill(lib, "method", points(("P1", q, "TreeNet")), {"verdicts": ["yes"]})
    d = lib.docs[0]
    now = lambda: [p.value for p in literature.table(lib)[d]["method"].points]
    literature.change(lib, d, "method", ["TreeNet", "my remark"])
    cell = literature.table(lib)[d]["method"]
    assert cell.made_by == "me" and [p.quote for p in cell.points] == [q, ""]
    literature.change(lib, d, "method", ["second"])
    assert literature.undo(lib, d, "method") and now() == ["TreeNet", "my remark"]
    assert literature.undo(lib, d, "method") and now() == ["TreeNet"]
    assert not literature.undo(lib, d, "method") and now() == ["TreeNet"]
    assert len(literature.versions(lib, d, "method")) == 5


def test_csv_does_not_run_formulas(lib):
    literature.change(lib, lib.docs[0], "method", ["=1+1"])
    assert "'=1+1" in literature.as_csv(lib)


def embed(texts):                       # the same subject for the two dropout sentences only
    return [[1.0, 0.0] if "Dropout" in t else [0.0, 1.0 if "TreeNet" in t else 0.0] for t in texts]


def test_contradiction_shows_both_pages_and_the_user_decides(lib):
    llm = Fake({"a_says": "helps", "b_says": "does not help", "same_subject": "yes", "verdict": "contradict"})
    assert insights.find_contradictions(lib, embed, llm) == 1
    p = insights.pairs_now(lib)[0]
    assert p["verdict"] == "contradict" and {s["page"] for s in p["sides"]} == {1}
    assert all("Dropout" in s["quote"] for s in p["sides"])
    assert insights.find_contradictions(lib, embed, llm) == 0          # not judged twice
    insights.decide(lib, p["pair"], "different")
    assert insights.pairs_now(lib)[0]["verdict"] == "different" and insights.pairs_now(lib)[0]["made_by"] == "me"


def test_contradiction_about_different_things_is_dropped(lib):
    insights.find_contradictions(lib, embed, Fake({"a_says": "x", "b_says": "y", "same_subject": "no", "verdict": "contradict"}))
    assert insights.pairs_now(lib)[0]["verdict"] == "different"


def test_gaps_are_checked_by_code(lib, tmp_path):
    more = {"a": A + " TreeNet is fast. The CoverData dataset is public.", "b": B + " LeafFormer is small. The NewsData corpus is large."}
    docs = []
    with Store(tmp_path / "gaps.sqlite") as s:
        for n, t in more.items():
            pdf = tmp_path / f"{n}2.pdf"
            import pymupdf
            with pymupdf.open() as doc:
                for _ in range(2):
                    doc.new_page().insert_textbox((50, 50, 550, 700), t)
                doc.save(str(pdf))
            docs.append(ingest_file(s, pdf).doc_id)
        insights.prepare(s)
        literature.change(s, docs[0], "method", ["The TreeNet"])
        literature.change(s, docs[0], "dataset", ["The CoverData"])
        literature.change(s, docs[1], "method", ["The LeafFormer"])
        literature.change(s, docs[1], "dataset", ["The NewsData"])
        got = {(x["method"], x["dataset"]) for x in insights.combinations(s)}
        assert got == {("TreeNet", "NewsData"), ("LeafFormer", "CoverData")}
        class Kinds(Fake):
            def generate_json(self, system, prompt, schema, max_tokens=400):
                return json.dumps({"kinds": [{"kind": dict(TreeNet="text", LeafFormer="text", NewsData="text", CoverData="tables")[
                    line.split()[2].strip(":")]} for line in prompt.splitlines()]})

        kept = insights.find_gaps(s, Kinds({}))
        assert [(x["method"], x["dataset"]) for x in kept] == [("TreeNet", "NewsData")] and insights.gaps_now(s)["n"] == 2 and insights.gaps_now(s)["current"]
        n, missing = insights.not_reported(s)
        assert n == 2 and any("statistical" in what and len(d) == 2 for what, d in missing)


def test_plain_words_are_not_names():
    cell = literature.Cell("d", "method", "found", [literature.Point("BERT: Bidirectional Encoder Representations; Adam on CIFAR-10")])
    text = "BERT uses an encoder. Adam, Adam and Adam. bidirectional representations"
    assert insights._names(cell, text) == ["BERT", "Bidirectional Encoder Representations", "Adam", "CIFAR-10"]
    cell = literature.Cell("d", "method", "found", [literature.Point("Uses L(L+1)/2 connections")])
    assert insights._names(cell, "It uses L layers.") == []


def test_notes_keep_versions(lib):
    insights.save_project(lib, "one", "a")
    insights.save_project(lib, "two", "b")
    assert insights.project(lib) == dict(topic="two", notes="b")
    assert lib.conn.execute("SELECT count(*) FROM project_notes").fetchone()[0] == 2


def test_stage_b_work_is_saved_and_comes_back(lib, tmp_path):
    from research_assistant import paper_search
    from research_assistant.backup import export_database, merge_database
    paper_search.prepare(lib)
    paper_search.remember(lib, "trees", paper_search.Found([paper_search.Record("T")]))
    literature.change(lib, lib.docs[0], "method", ["one"])
    literature.change(lib, lib.docs[0], "method", ["two"])
    insights.save_project(lib, "topic", "notes")
    insights.find_contradictions(lib, embed, Fake({"a_says": "x", "b_says": "y", "same_subject": "yes", "verdict": "contradict"}))
    rows = export_database(lib.path, tmp_path / "saved")
    merge_database(tmp_path / "saved", tmp_path / "new.sqlite", rows)
    with Store(tmp_path / "new.sqlite") as s:
        assert [c.points[0].value for c in literature.versions(s, lib.docs[0], "method")] == ["two", "one"]
        assert insights.project(s)["topic"] == "topic" and insights.pairs_now(s) == insights.pairs_now(lib)
        assert paper_search.searches(s)[0]["query"] == "trees"
