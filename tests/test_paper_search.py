"""Paper search with made-up service answers (the real services are tested in GitHub Actions)."""
from __future__ import annotations

import json

import pytest

from research_assistant import paper_search as ps
from research_assistant.store import Store

ATOM = """<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
<entry><id>http://arxiv.org/abs/2001.00001v2</id><title>Deep Trees for
 Tables</title><published>2020-01-01T00:00:00Z</published><summary>We grow trees.</summary>
<author><name>Ada Smith</name></author></entry>
<entry><id>http://arxiv.org/abs/2001.00002v1</id><title>Wrong Trees</title><published>2020-01-01T00:00:00Z</published>
<summary>This paper has been withdrawn by the author.</summary><author><name>Bo Li</name></author></entry></feed>"""


def item(doi, title, **more):
    return dict({"DOI": doi, "title": [title], "type": "journal-article", "issued": {"date-parts": [[2021, 3]]},
                 "author": [{"given": "Ada", "family": "Smith"}], "container-title": ["J. Trees"]}, **more)


CROSSREF = [item("10.1000/TREES", "Deep Trees for Tables"),
            item("10.1000/bad", "A Bad Study", **{"updated-by": [
                {"DOI": "10.1000/notice", "type": "retraction", "updated": {"date-parts": [[2022, 5, 1]]}}]}),
            item("10.1000/dead", "Dead Link Trees"),
            item("10.1000/part", "A figure", type="component")]
S2 = [{"title": "Deep trees for tables", "authors": [{"name": "A. Smith"}], "year": 2020, "externalIds": {"ArXiv": "2001.00001"},
       "citationCount": 7}, {"title": "Known Only Here", "authors": [], "year": 2019, "externalIds": {"DOI": "10.1000/only"}}]


def web(s2=200, crossref=200):
    def get(url, timeout=0, limit=0):
        if "export.arxiv.org" in url:
            return 200, ATOM.encode()
        if "api.crossref.org" in url and "filter=" in url:
            return 200, json.dumps({"message": {"items": [item("10.1000/only", "RETRACTED: Known Only Here")]}}).encode()
        if "api.crossref.org" in url:
            return crossref, json.dumps({"message": {"items": CROSSREF}}).encode()
        if "semanticscholar" in url:
            return s2, json.dumps({"data": S2}).encode()
        if "doi.org/api" in url:
            return 200, json.dumps({"responseCode": 100 if "dead" in url else 1}).encode()
        if "arxiv.org/pdf" in url:
            return 200, b"<html>no</html>"
        return 200, b""
    return get


def test_one_list_with_checked_links_and_retractions():
    f = ps.find_papers("deep trees for tables", get=web(), wait=0)
    assert not f.problems and f.left_out == 1                       # the dead link
    first = f.records[0]
    assert first.doi == "10.1000/trees" and first.arxiv_id == "2001.00001" and first.citations == 7
    assert first.found_in == ["Semantic Scholar", "arXiv", "Crossref"] and first.retraction == ps.CLEAR
    by = {r.title: r for r in f.records}
    assert len(by) == len(f.records) == 4
    assert by["A Bad Study"].retraction == ps.RETRACTED and "2022-05-01" in by["A Bad Study"].retraction_note
    assert by["Wrong Trees"].retraction == ps.RETRACTED
    assert by["Known Only Here"].retraction == ps.RETRACTED         # asked separately, by DOI


def test_a_busy_service_is_named_and_the_rest_still_works():
    f = ps.find_papers("deep trees", get=web(s2=429), wait=0)
    assert f.records and len(f.problems) == 1 and "Semantic Scholar" in f.problems[0]


def test_no_connection_says_so():
    f = ps.find_papers("deep trees", get=lambda url, **k: (0, b""), wait=0)
    assert not f.records and "internet connection" in f.problems[0]


def test_same_title_by_other_people_is_another_paper():
    a = ps.Record("Introduction to Neural Things", ["A Smith"], 2020)
    assert not ps.same_paper(a, ps.Record("Introduction to neural things", ["B Jones"], 2020))
    assert ps.same_paper(a, ps.Record("Introduction to neural things", ["Ann Smith"], 2021))


def test_a_web_page_is_not_taken_for_a_pdf():
    with pytest.raises(ps.SearchProblem, match="Open the link"):
        ps.get_pdf(ps.Record("x", pdf_url="https://arxiv.org/pdf/1"), web())
    with pytest.raises(ps.SearchProblem, match="No free PDF"):
        ps.get_pdf(ps.Record("x"), web())


def test_searches_are_kept(tmp_path):
    with Store(tmp_path / "a.sqlite") as s:
        ps.prepare(s)
        f = ps.find_papers("deep trees for tables", get=web(), wait=0)
        ps.remember(s, "deep trees", f)
        assert ps.searches(s)[0]["found"] == f
        ps.link_to_library(s, "abc", f.records[0])
        assert ps.library_records(s)["abc"] == f.records[0]
