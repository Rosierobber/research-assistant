"""Score the PDF reader on three arXiv papers, using their LaTeX source as the key.

Papers: 1512.03385 (ResNet), 1810.04805 (BERT), 1706.03762 (Transformer).

Usage (from the repo folder):
    python -m eval.arxiv_eval --download   # asks first, shows sizes, saves to eval_data/
    python -m eval.arxiv_eval              # scores using files already in eval_data/

eval_data/ is in .gitignore: the papers and their sources are never committed.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

from research_assistant.ingest import sentence_rows
from research_assistant.pdf_reader import read_pdf

from .latex_key import build_key
from .score import (arxiv_mentions, mixed_column_count, heading_scores, hyphen_scores_latex, order_scores, own_stamp_count,
                    page_scores)

PAPERS = {
    # the three papers named in SPEC.md
    "1512.03385": "ResNet", "1810.04805": "BERT", "1706.03762": "Transformer",
    # unseen papers added after review round 2 (different templates: ICLR, LNCS, ACM, ...)
    "1412.6980": "Adam", "1409.1556": "VGG", "1505.04597": "U-Net", "1603.02754": "XGBoost",
    "2010.11929": "ViT", "1907.11692": "RoBERTa", "1608.06993": "DenseNet", "2505.17451": "CLIMB",
    # added after review round 4
    "1703.06870": "Mask R-CNN", "2106.09685": "LoRA",
    # added after review round 5
    "1610.02391": "Grad-CAM", "1506.01497": "Faster R-CNN", "2103.00020": "CLIP",
    # the unseen-paper check of step 1, added to the test set in step 2 review round 1
    "1708.02002": "Focal Loss", "1802.05365": "ELMo", "1509.06461": "Double DQN",
    "1502.03167": "Batch Norm", "1406.2661": "GAN",
}
SPEC_PAPERS = ["1512.03385", "1810.04805", "1706.03762"]
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "eval_data"


def _urls(arxiv_id: str) -> dict[str, str]:
    return {"pdf": f"https://arxiv.org/pdf/{arxiv_id}", "src": f"https://arxiv.org/e-print/{arxiv_id}"}


def _size(url: str) -> int | None:
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "research-assistant-eval"})
        with urllib.request.urlopen(req, timeout=30) as r:
            n = r.headers.get("Content-Length")
            return int(n) if n else None
    except Exception:
        return None


def download(assume_yes: bool = False, papers: list[str] | None = None) -> bool:
    plan = []
    for aid in (papers or list(PAPERS)):
        for kind, url in _urls(aid).items():
            plan.append((aid, kind, url, _size(url)))
    print("These files will be downloaded into eval_data/ (never committed):")
    total = 0
    for aid, kind, url, size in plan:
        total += size or 0
        shown = f"{size / 1e6:.1f} MB" if size else "size unknown"
        print(f"  {PAPERS[aid]:12s} {kind:3s} {url}  ({shown})")
    print(f"Known total: {total / 1e6:.1f} MB")
    if not assume_yes:
        if input("Download now? [y/N] ").strip().lower() != "y":
            print("Not downloaded.")
            return False
    ok = True
    for aid, kind, url, _ in plan:
        dest = DATA / aid
        dest.mkdir(parents=True, exist_ok=True)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-assistant-eval"})
            with urllib.request.urlopen(req, timeout=120) as r:
                blob = r.read()
        except Exception as exc:
            print(f"FAILED {url}: {exc}")
            ok = False
            continue
        if kind == "pdf":
            (dest / "paper.pdf").write_bytes(blob)
        else:
            _unpack_source(blob, dest / "src")
        print(f"saved {url} ({len(blob) / 1e6:.1f} MB)")
    return ok


def _unpack_source(blob: bytes, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as tar:
            try:
                tar.extractall(dest, filter="data")  # blocks unsafe paths
            except TypeError:
                safe = [m for m in tar.getmembers() if not (m.name.startswith("/") or ".." in m.name)]
                tar.extractall(dest, members=safe)
        return
    except tarfile.ReadError:
        pass
    try:
        text = gzip.decompress(blob)
    except OSError:
        text = blob
    (dest / "main.tex").write_bytes(text)


def evaluate_paper(aid: str) -> dict:
    pdf = DATA / aid / "paper.pdf"
    src = DATA / aid / "src"
    if not pdf.exists():
        raise FileNotFoundError(f"Missing {pdf}. Run with --download first.")
    result = read_pdf(pdf)
    _, sents = sentence_rows("eval", result)
    pages = page_scores(str(pdf), [(s["original_text"], s["page"]) for s in sents])
    texts = [c.text for c in result.chunks]
    stamp_left = own_stamp_count(texts, aid)
    mixed = mixed_column_count(str(pdf), [(h.text, h.page, h.page) for h in result.headings],
                               [(p.text, p.page, p.page_end) for c in result.chunks for p in c.paragraphs])
    try:
        if not src.exists():
            raise FileNotFoundError(f"no LaTeX source folder {src}")
        key = build_key(src)
        key_problem = "" if key.headings and key.paragraphs else "LaTeX source gave no headings or paragraphs"
    except (FileNotFoundError, OSError) as exc:
        key, key_problem = None, str(exc)
    if key_problem:
        return {
            "paper": PAPERS[aid], "arxiv_id": aid, "status": result.status, "pages": result.page_count,
            "two_column_pages": sum(1 for p in result.pages if p.columns == 2),
            "chunks": len(result.chunks), "sentences": len(sents), "key_problem": key_problem,
            "headings_found": [h.text for h in result.headings],
            "front_matter_chunks": sum(c.section == "Front matter" for c in result.chunks),
            "page_mapping_accuracy": str(pages["accuracy"]), "page_wrong": pages["wrong"],
        "page_probes_unsettled": pages["unsettled"],
            "margin_lines_removed": len(result.removed_margin_lines),
            "chunks_still_containing_arxiv_stamp": stamp_left, "arxiv_mentions_kept": arxiv_mentions(texts),
            "hyphen_uncertain_marked": sum(d.uncertain for d in result.hyphen_decisions),
            "mixed_column_text": mixed["count"], "mixed_column_examples": mixed["examples"],
            "two_column_pages_checked": len(mixed["pages_checked"]),
            "column_pairs_checked": mixed["pairs_checked"], "column_pairs_ambiguous": mixed["pairs_ambiguous"],
            "pages_skipped_by_column_check": [f"p.{p}: {why}" for p, why in mixed["pages_skipped"]],
        }
    heads = heading_scores(key.headings, [h.text for h in result.headings])
    order = order_scores(key.paragraphs, result.text)
    hyph = hyphen_scores_latex(result.hyphen_decisions, key.words, key.hyphenated, key.source_text)
    return {
        "paper": PAPERS[aid], "arxiv_id": aid, "status": result.status, "pages": result.page_count,
        "two_column_pages": sum(1 for p in result.pages if p.columns == 2),
        "chunks": len(result.chunks), "sentences": len(sents),
        "heading_recall": str(heads["recall"]), "heading_precision": str(heads["precision"]),
        "headings_missing": heads["missing"], "headings_extra": heads["extra"],
        "front_matter_chunks": sum(c.section == "Front matter" for c in result.chunks),
        "paragraph_coverage": str(order["coverage"]), "paragraphs_not_found": order["not_found"],
        "out_of_order": order["out_of_order"],
        "reading_order_adjacent": str(order["adjacent_order"]),
        "reading_order_pairs": str(order["pair_order"]),
        "hyphen_repair_accuracy": str(hyph["accuracy"]), "hyphen_wrong": hyph["wrong"],
        "hyphen_uncertain_marked": hyph["uncertain"], "key_problem": "",
        "mixed_column_text": mixed["count"], "mixed_column_examples": mixed["examples"],
        "two_column_pages_checked": len(mixed["pages_checked"]),
        "column_pairs_checked": mixed["pairs_checked"], "column_pairs_ambiguous": mixed["pairs_ambiguous"],
        "pages_skipped_by_column_check": [f"p.{p}: {why}" for p, why in mixed["pages_skipped"]],
        "page_mapping_accuracy": str(pages["accuracy"]), "page_wrong": pages["wrong"],
        "page_probes_unsettled": pages["unsettled"],
        "margin_lines_removed": len(result.removed_margin_lines),
        "chunks_still_containing_arxiv_stamp": stamp_left,
        "arxiv_mentions_kept": arxiv_mentions(texts),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--yes", action="store_true", help="do not ask before downloading")
    ap.add_argument("--json", help="write the scores to this file")
    ap.add_argument("--papers", nargs="*", help="arXiv ids to score (default: all)")
    args = ap.parse_args(argv)
    if args.download and not download(args.yes, args.papers):
        return 1
    reports = []
    for aid in (args.papers or list(PAPERS)):
        try:
            rep = evaluate_paper(aid)
        except FileNotFoundError as exc:
            print(exc)
            return 2
        reports.append(rep)
        print(f"\n== {rep['paper']} ({aid}) status={rep['status']} pages={rep['pages']} "
              f"two-column pages={rep['two_column_pages']}")
        if rep["key_problem"]:
            print(f"  no usable answer key: {rep['key_problem']}")
        for k in ("heading_recall", "heading_precision", "paragraph_coverage", "reading_order_adjacent",
                  "reading_order_pairs", "hyphen_repair_accuracy", "hyphen_uncertain_marked",
                  "page_mapping_accuracy", "page_probes_unsettled", "front_matter_chunks", "margin_lines_removed",
                  "chunks_still_containing_arxiv_stamp", "arxiv_mentions_kept", "mixed_column_text", "two_column_pages_checked",
                  "column_pairs_checked", "column_pairs_ambiguous"):
            if k in rep:
                print(f"  {k}: {rep[k]}")
        # every remaining mistake, even small ones
        for label, key in (("missing heading", "headings_missing"), ("extra heading", "headings_extra"),
                           ("out of order", "out_of_order"), ("paragraph not found", "paragraphs_not_found"),
                           ("hyphen", "hyphen_wrong"), ("page", "page_wrong"),
                           ("both columns", "mixed_column_examples"),
                           ("column check skipped", "pages_skipped_by_column_check")):
            for item in rep.get(key, []):
                print(f"  {label}: {item}")
    if args.json:
        Path(args.json).write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
