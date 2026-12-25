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
    """Where each key paragraph is found in the reader's text, and whether they come in order.

    Matching ignores hyphens, spaces and case (see research_assistant.textmatch), so a
    hyphen repair can never move an anchor. Each paragraph is placed at the median of up to
    three unique 40-character anchors, so one stray match cannot misplace it.
    """
    from research_assistant.textmatch import compact
    got = compact(got_text)
    positions: list[int] = []
    placed: list[str] = []
    found = 0
    for para in key_paragraphs:
        hits: list[int] = []
        for seg in para.split(MATH_MARK):
            sc = compact(seg)
            size = min(40, len(sc))
            if size < 20:
                continue  # too short to place reliably
            for start in range(0, len(sc) - size + 1, 10):
                probe = sc[start:start + size]
                idx = got.find(probe)
                if idx >= 0 and got.find(probe, idx + 1) < 0:  # unique match only
                    hits.append(idx - start)  # estimated start of the paragraph
                if len(hits) >= 3:
                    break
            if len(hits) >= 3:
                break
        if hits:
            found += 1
            positions.append(sorted(hits)[len(hits) // 2])
            placed.append(para)
    adjacent = 0
    out_of_order: list[str] = []
    for k, (a, b) in enumerate(zip(positions, positions[1:])):
        if b > a:
            adjacent += 1
        else:
            out_of_order.append(f"after '{placed[k][:50]}...' came '{placed[k + 1][:50]}...'")
    pairs = concordant = 0
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            pairs += 1
            concordant += positions[j] > positions[i]
    missing = [p[:60] for p in key_paragraphs if p not in placed]
    return {"coverage": Score(found, len(key_paragraphs)),
            "adjacent_order": Score(adjacent, max(len(positions) - 1, 0)),
            "pair_order": Score(concordant, pairs),
            "out_of_order": out_of_order, "not_found": missing}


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
            flag = " [marked uncertain]" if getattr(d, "uncertain", False) else ""
            wrong.append(f"p.{d.page}: {d.left}-|{d.right} -> {d.result} (key expects: {expected}{note}){flag}")
    uncertain = sum(1 for d in decisions if getattr(d, "uncertain", False))
    return {"accuracy": Score(correct, total), "wrong": wrong, "uncertain": uncertain}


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
        # take words until the probe holds 4 real words (3+ letters); equations and figure
        # labels give short tokens that also appear on other pages
        take, longs = 0, 0
        while take < len(ws) and take < 12 and (take < window or longs < 4):
            longs += len(ws[take]) >= 3
            take += 1
        if take < window or longs < 4:
            continue
        probe = " " + " ".join(ws[:take]) + " "
        hits = [i + 1 for i, p in enumerate(pages) if probe in p]
        if len(hits) != 1:
            continue  # not found in raw text, or ambiguous
        checked += 1
        if hits[0] == page:
            correct += 1
        else:
            wrong.append(f"stored p.{page}, raw text p.{hits[0]}: {text[:60]}")
    return {"accuracy": Score(correct, checked), "wrong": wrong}


def mixed_column_count(pdf_path: str, headings: list[tuple[str, int, int]],
                       paragraphs: list[tuple[str, int, int]]) -> dict:
    """Headings or paragraphs that hold text from both columns glued together.

    Independent of the reader. Only pages set in two justified columns are checked: each
    column must have a common edge (left column's left and right edges, right column's left
    edge) shared by most of its lines. A pair is a body line of the left column and a body line
    of the right column on the same row; if a heading or paragraph contains the end of the
    left line followed straight by the start of the right line, the two columns were joined.
    Figure labels and tables (lines off the column edges) are not counted.
    """
    from collections import Counter
    from research_assistant.textmatch import compact
    doc = pymupdf.open(pdf_path)
    pairs: list[tuple[str, str, int]] = []
    for pno, page in enumerate(doc, 1):
        mid = page.rect.width / 2
        lines = []
        for b in page.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                t = "".join(s["text"] for s in l["spans"]).strip()
                if t and abs(l.get("dir", (1, 0))[1]) < 0.1:
                    lines.append((l["bbox"], t))
        left = [(bb, t) for bb, t in lines if bb[2] < mid]
        right = [(bb, t) for bb, t in lines if bb[0] > mid]
        if len(left) < 10 or len(right) < 10:
            continue

        def edge(vals):
            c = Counter(round(v) for v in vals)
            best = max(c, key=lambda x: c[x] + c.get(x - 1, 0) + c.get(x + 1, 0))
            return best, c[best] + c.get(best - 1, 0) + c.get(best + 1, 0)

        lx0, n1 = edge([bb[0] for bb, _ in left])
        lx1, n2 = edge([bb[2] for bb, _ in left])
        rx0, n3 = edge([bb[0] for bb, _ in right])
        if min(n1, n3) < 8 or n2 < 5:
            continue  # not two columns of text (each needs a common edge shared by 8+ lines)
        lbody = [(bb, t) for bb, t in left if abs(bb[0] - lx0) <= 3 or abs(bb[2] - lx1) <= 3]
        rbody = [(bb, t) for bb, t in right if abs(bb[0] - rx0) <= 15]
        width = page.rect.width

        def wide(group):  # columns of text have wide lines; table cells and figure labels are narrow
            ws = sorted(bb[2] - bb[0] for bb, _ in group)
            return bool(ws) and ws[len(ws) // 2] >= 0.3 * width

        if not (wide(lbody) and wide(rbody)):
            continue
        for lb, lt in lbody:
            for rb, rt in rbody:
                overlap = min(lb[3], rb[3]) - max(lb[1], rb[1])
                if overlap > 0.3 * min(lb[3] - lb[1], rb[3] - rb[1]):
                    a, c = compact(lt)[-12:], compact(rt)[:12]
                    if len(a) >= 6 and len(c) >= 6:
                        pairs.append((a, c, pno))
    doc.close()
    bad = []
    texts = [("heading",) + h for h in headings] + [("paragraph",) + p for p in paragraphs]
    compacted = [(kind, t, p0, p1, compact(t)) for kind, t, p0, p1 in texts]
    for a, c, pno in pairs:
        for kind, t, p0, p1, ct in compacted:
            if p0 <= pno <= p1 and a + c in ct:
                bad.append(f"p.{pno} {kind}: ...{a}|{c}... in '{t[:60]}'")
    return {"count": len(bad), "examples": bad, "pairs_checked": len(pairs)}
