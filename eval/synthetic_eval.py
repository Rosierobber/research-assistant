"""Score the PDF reader on many synthetic papers (exact answer key, no downloads).

    python -m eval.synthetic_eval --papers 40
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from pdf_factory import make_paper, make_story_paper  # noqa: E402

from research_assistant.ingest import sentence_rows  # noqa: E402
from research_assistant.pdf_reader import read_pdf  # noqa: E402

from .score import Score, order_scores, page_scores  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers", type=int, default=40)
    args = ap.parse_args(argv)
    tot = {k: [0, 0] for k in ("paragraph_exact", "heading_exact", "hyphen", "para_page", "order_adjacent",
                              "sentence_page")}
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(args.papers):
            columns = 2 if i % 2 == 0 else 1
            pdf = Path(tmp) / f"p{i}.pdf"
            if i % 4 == 3:  # every 4th paper: MuPDF's own HTML layout engine, justified text
                key = make_story_paper(pdf, seed=100 + i, columns=columns, sections=4 + i % 5)
            else:
                styles = [dict(), dict(heading_style="smallcaps"), dict(heading_style="numline"),
                          dict(sub_style="italic"), dict(abstract_style="runin"),
                          dict(appendix_title="Appendix for a Synthetic Study of Reading Order in Documents")]
                key = make_paper(pdf, seed=100 + i, columns=columns, sections=4 + i % 5,
                                 para_gap=8.0 if i % 3 == 0 else 0.0, **styles[i % len(styles)])
            r = read_pdf(pdf)
            paras = [p for c in r.chunks if c.section != "Front matter" for p in c.paragraphs]
            got = {p.text for p in paras}
            for p in key.paragraphs:
                if p.text not in got:      # every mistake is printed
                    print(f"  paper {i}: paragraph not found whole: {p.text[:70]}")
            tot["paragraph_exact"][0] += sum(p.text in got for p in key.paragraphs)
            tot["paragraph_exact"][1] += len(key.paragraphs)
            heads = [h.text for h in r.headings]
            tot["heading_exact"][0] += sum(h in heads for h in key.headings)
            tot["heading_exact"][1] += len(key.headings)
            text = r.text
            for left, right, word in key.hyphen_breaks:
                ok = (word in text) if "-" in word else (f"{left}-{right}" not in text and word in text)
                tot["hyphen"][0] += ok
                tot["hyphen"][1] += 1
            kp = {p.text: p.page for p in key.paragraphs}
            for p in paras:
                if p.text in kp and kp[p.text] > 0:  # story papers have no page key
                    tot["para_page"][0] += p.page == kp[p.text]
                    tot["para_page"][1] += 1
            o = order_scores([p.text for p in key.paragraphs], text)
            tot["order_adjacent"][0] += o["adjacent_order"].found
            tot["order_adjacent"][1] += o["adjacent_order"].total
            _, sents = sentence_rows("x", r)
            ps = page_scores(str(pdf), [(s["original_text"], s["page"]) for s in sents])
            tot["sentence_page"][0] += ps["accuracy"].found
            tot["sentence_page"][1] += ps["accuracy"].total
    print(f"Synthetic papers: {args.papers} (half two-column, half one-column; heading styles: bold, small caps, number on its own line, italic, run-in, long appendix title; "
          f"{args.papers // 4} made by MuPDF's HTML layout engine)")
    for k, (f, t) in tot.items():
        print(f"  {k}: {Score(f, t)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
