"""Scores for the PDF reader against an answer key."""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

import pymupdf

MATH_MARK = "\u00a7"


def norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def _norm_heading(h: str) -> str:
    h = re.sub(r"^\s*(?:\d+(?:\.\d+)*|[A-H](?:\.\d+)*)\.?\s+", "", h.strip())
    return " ".join(norm_words(h))


@dataclass
class Score:
    found: int
    total: int

    @property
    def rate(self) -> float:
        return self.found / self.total if self.total else float("nan")

    def __str__(self) -> str:
        return f"{self.found}/{self.total} ({self.rate:.1%})" if self.total else "n/a (0 cases)"


def heading_scores(key: list[str], got: list[str]) -> dict:
    k = [_norm_heading(h) for h in key]
    g = [_norm_heading(h) for h in got]
    used = set()
    matched = 0
    missing = []
    for kh in k:
        best, best_j = 0.0, None
        for j, gh in enumerate(g):
            if j in used:
                continue
            r = difflib.SequenceMatcher(None, kh, gh).ratio()
            if r > best:
                best, best_j = r, j
        if best_j is not None and best >= 0.85:
            used.add(best_j)
            matched += 1
        else:
            missing.append(kh)
    extra = [got[j] for j in range(len(g)) if j not in used]
    return {"recall": Score(matched, len(k)), "precision": Score(len(used), len(g)),
            "missing": missing, "extra": extra}


def order_scores(key_paragraphs: list[str], got_text: str, window: int = 6) -> dict:
    got = " " + " ".join(norm_words(got_text)) + " "
    positions: list[int] = []
    found = 0
    for para in key_paragraphs:
        pos = None
        for seg in para.split(MATH_MARK):
            ws = norm_words(seg)
            for start in range(0, max(len(ws) - window + 1, 0)):
                probe = " " + " ".join(ws[start:start + window]) + " "
                idx = got.find(probe)
                if idx >= 0 and got.find(probe, idx + 1) < 0:  # unique match only
                    pos = idx
                    break
            if pos is not None:
                break
        if pos is not None:
            found += 1
            positions.append(pos)
    adjacent = sum(1 for a, b in zip(positions, positions[1:]) if b > a)
    pairs = concordant = 0
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            pairs += 1
            concordant += positions[j] > positions[i]
    return {"coverage": Score(found, len(key_paragraphs)),
            "adjacent_order": Score(adjacent, max(len(positions) - 1, 0)),
            "pair_order": Score(concordant, pairs)}


def own_stamp_count(texts: list[str], arxiv_id: str) -> int:
    """Chunks that still hold the paper's own arXiv side stamp, e.g.
    'arXiv:1706.03762v7 [cs.CL] 2 Aug 2023'. Citations such as
    'arXiv preprint arXiv:1607.06450' are not stamps and are not counted."""
    stamp = re.compile(r"arXiv:\s*" + re.escape(arxiv_id) + r"(?:v\d+)?\s*\[[^\]]+\]", re.I)
    return sum(1 for t in texts if stamp.search(t))


def arxiv_mentions(texts: list[str]) -> int:
    """All 'arXiv:' mentions (citations included), for information only."""
    return sum(len(re.findall(r"arxiv:", t, re.I)) for t in texts)


def source_forms(word_a: str, word_b: str, source_text: str) -> str:
    """How the source writes a broken word: joined, hyphenated, spaced (for checking the key)."""
    a, b = re.escape(word_a), re.escape(word_b)
    forms = {
        "joined": len(re.findall(rf"\b{a}{b}\b", source_text, re.I)),
        "hyphen": len(re.findall(rf"\b{a}-{b}\b", source_text, re.I)),
        "space": len(re.findall(rf"\b{a}\s+{b}\b", source_text, re.I)),
    }
    return ", ".join(f"{k}={v}" for k, v in forms.items())


def hyphen_scores_latex(decisions, key_words: set[str], key_hyph: set[str], source_text: str = "") -> dict:
    correct = total = 0
    wrong: list[str] = []
    for d in decisions:
        a, b = d.left.lower(), d.right.lower()
        joined, hyph = a + b, f"{a}-{b}"
        in_hyph = any(hyph in h.split("-") or f"-{hyph}-" in f"-{h}-" for h in key_hyph)
        if joined in key_words and not in_hyph:
            expected = joined
        elif in_hyph and joined not in key_words:
            expected = hyph
        else:
            continue  # the source does not settle it
        total += 1
        if d.result.lower() == expected:
            correct += 1
        else:
            note = f"; source has {source_forms(d.left, d.right, source_text)}" if source_text else ""
            wrong.append(f"p.{d.page}: {d.left}-|{d.right} -> {d.result} (key expects: {expected}{note})")
    return {"accuracy": Score(correct, total), "wrong": wrong[:20]}


def page_scores(pdf_path: str, sentences: list[tuple[str, int]], window: int = 6) -> dict:
    """Check each sentence's page against PyMuPDF's raw text of every page."""
    doc = pymupdf.open(pdf_path)
    pages = []
    for page in doc:
        raw = page.get_text()
        raw = re.sub(r"-\n(?=[a-z])", "", raw)
        pages.append(" " + " ".join(norm_words(raw)) + " ")
    doc.close()
    checked = correct = 0
    wrong = []
    for text, page in sentences:
        ws = norm_words(text)
        if len(ws) < window:
            continue
        probe = " " + " ".join(ws[:window]) + " "
        hits = [i + 1 for i, p in enumerate(pages) if probe in p]
        if len(hits) != 1:
            continue  # not found in raw text, or ambiguous
        checked += 1
        if hits[0] == page:
            correct += 1
        else:
            wrong.append(f"stored p.{page}, raw text p.{hits[0]}: {text[:60]}")
    return {"accuracy": Score(correct, checked), "wrong": wrong[:10]}
