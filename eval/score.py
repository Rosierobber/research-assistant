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
    # digits are kept, so "GPT-2" and "GPT-3" stay two different headings
    return " ".join(re.findall(r"[a-z0-9]+", h.lower()))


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
    checked = correct = unsettled = 0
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
        if hits[0] != page and 1 <= page <= len(pages) and set(ws[:take]) <= set(pages[page - 1].split()):
            # every probe word is on the stored page too, only in another order (figure labels
            # read row by row): this sentence cannot settle the page either way
            unsettled += 1
            continue
        checked += 1
        if hits[0] == page:
            correct += 1
        else:
            wrong.append(f"stored p.{page}, raw text p.{hits[0]}: {text[:60]}")
    return {"accuracy": Score(correct, checked), "wrong": wrong, "unsettled": unsettled}


def body_text_size(doc: "pymupdf.Document") -> float:
    """The paper's body font size: the size that holds the most characters (figure labels
    smaller than 6 pt are left out, so a page full of tiny labels cannot win)."""
    from collections import Counter
    sizes: Counter = Counter()
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                for s in l["spans"]:
                    n = len(s["text"].strip())
                    if n and s["size"] >= 6:
                        sizes[round(s["size"] * 2) / 2] += n
    return sizes.most_common(1)[0][0] if sizes else 10.0


def page_gap(boxes: list[tuple[tuple, float]], width: float, body: float) -> tuple[float, float] | None:
    """The empty vertical gap between two columns, found from the text itself (written apart
    from the reader's own code, so the check does not share its mistakes). Over the middle half
    of the page, the gap is the stretch, at least 3 pt wide, covered by the fewest text lines,
    with at least 3 text lines (not tiny print, at least 15% of the page wide) wholly on each
    side and more lines beside it than across it.
    Page width / 2 is never assumed."""
    text = [(bb, sz) for bb, sz in boxes if sz >= body - 2.5 and bb[2] - bb[0] > 0.5]
    lo, hi = int(width * 0.25), int(width * 0.75) + 1
    cover = [sum(1 for bb, _ in text if bb[0] <= x <= bb[2]) for x in range(lo, hi)]
    if not cover:
        return None
    best = None
    for level in sorted(set(cover))[:3]:
        x = 0
        while x < len(cover):
            if cover[x] > level:
                x += 1
                continue
            start = x
            while x < len(cover) and cover[x] <= level:
                x += 1
            g0, g1 = lo + start - 0.5, lo + x - 0.5
            if g1 - g0 < 3:
                continue
            left = [(bb, sz) for bb, sz in text if bb[2] <= g0 + 0.5]
            right = [(bb, sz) for bb, sz in text if bb[0] >= g1 - 0.5]
            nb = lambda side: sum(1 for bb, sz in side if bb[2] - bb[0] >= 0.15 * width)
            across = len(text) - len(left) - len(right)
            if nb(left) < 3 or nb(right) < 3 or across > min(len(left), len(right)):
                continue
            score = (min(nb(left), nb(right)), -across)
            if best is None or score > best[0]:
                best = (score, (max(bb[2] for bb, _ in left), min(bb[0] for bb, _ in right)))
        if best:
            break
    return best[1] if best else None


def mixed_column_count(pdf_path: str, headings: list[tuple[str, int, int]],
                       paragraphs: list[tuple[str, int, int]]) -> dict:
    """Headings or paragraphs that hold text from both columns joined together.

    Independent of the reader. The columns are split at the page's real empty gap (see
    page_gap), never at page width / 2. Tiny print is left out, so figure
    labels cannot hide a page. A page is checked as two-column when at least 5 body
    lines fill the left column (from its left edge to its right edge) and 5 start at the right
    column's left edge (body size or up to 2.5 pt smaller, so a reference list in small print
    is checked too); every other page is listed as skipped, with the reason. Short pieces on one row
    (table cells, author names, figure labels) are read across on purpose and are not column
    lines. On a checked page, each left body line and right body line on the
    same row are a pair; if a heading or paragraph holds the end of the left line followed straight
    by the start of the right line, the columns were joined (glued on one row, or interleaved).
    When both columns really go on with the same words (two captions that start alike), the
    pair cannot tell anything and is counted as ambiguous instead.
    """
    from collections import Counter
    from research_assistant.textmatch import compact
    doc = pymupdf.open(pdf_path)
    body = body_text_size(doc)
    pairs: list[tuple[str, str, int]] = []
    checked: list[int] = []
    skipped: list[tuple[int, str]] = []
    ambiguous = 0
    for pno, page in enumerate(doc, 1):
        w = page.rect.width
        sized = []
        for b in page.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                spans = [s for s in l["spans"] if s["text"].strip()]
                t = "".join(s["text"] for s in l["spans"]).strip()
                if not t or not spans or abs(l.get("dir", (1, 0))[1]) > 0.1:
                    continue
                sized.append((l["bbox"], t, max(spans, key=lambda s: len(s["text"].strip()))["size"]))

        gap = page_gap([(bb, sz) for bb, t, sz in sized], w, body)
        if gap is None:
            skipped.append((pno, "one column (no empty gap between columns)"))
            continue
        mid = (gap[0] + gap[1]) / 2           # the middle of the real gap, not of the page

        def column_lines():
            # text in the body size or a little smaller (a reference list), never tiny print
            lines = [(bb, t) for bb, t, sz in sized if body - 2.5 <= sz <= body + 1.05]
            left = [(bb, t) for bb, t in lines if bb[2] < mid]
            right = [(bb, t) for bb, t in lines if bb[0] > mid]
            across = len(lines) - len(left) - len(right)
            # Column text runs across its column: from the left column's left edge to its right
            # edge, or from the right column's left edge, and at least a fifth of the page wide.
            # Short pieces such as table cells, author names or figure labels on one row are
            # read across on purpose, so they are not column lines.
            lx = min((bb[0] for bb, _ in left), default=0)
            le = max((bb[2] for bb, _ in left), default=0)
            rx = min((bb[0] for bb, _ in right), default=0)
            left = [(bb, t) for bb, t in left
                    if bb[0] <= lx + 0.05 * w and bb[2] >= le - 0.05 * w and bb[2] - bb[0] >= 0.2 * w]
            right = [(bb, t) for bb, t in right if bb[0] <= rx + 0.05 * w and bb[2] - bb[0] >= 0.2 * w]
            return lines, left, right, across

        lines, left, right, across = column_lines()
        if not sized:
            skipped.append((pno, "no text"))
            continue
        if len(left) < 5 or len(right) < 5:
            skipped.append((pno, f"one column (full column lines: {len(left)} left, {len(right)} right; "
                                 f"{across} body-size lines across the gap)"))
            continue
        checked.append(pno)
        left.sort(key=lambda x: x[0][1])
        right.sort(key=lambda x: x[0][1])

        def before(k: int) -> str:
            """End of the right-column line just above right[k] (the line it really follows)."""
            if k == 0 or right[k][0][1] - right[k - 1][0][1] > 2.5 * (right[k][0][3] - right[k][0][1]):
                return ""
            return compact(right[k - 1][1])[-20:]

        for k, (lb, lt) in enumerate(left):
            # the line that really follows this one: the next left-column line just below it
            nxt = left[k + 1] if k + 1 < len(left) else None
            follow = compact(nxt[1])[:20] if nxt and nxt[0][1] - lb[1] < 2.5 * (lb[3] - lb[1]) else ""
            for j, (rb, rt) in enumerate(right):
                overlap = min(lb[3], rb[3]) - max(lb[1], rb[1])
                if overlap > 0.3 * min(lb[3] - lb[1], rb[3] - rb[1]):
                    a, c = compact(lt)[-20:], compact(rt)[:20]
                    if c == follow or a == before(j):
                        ambiguous += 1  # both columns go on with the same words: cannot tell
                    elif len(a) >= 8 and len(c) >= 8:
                        pairs.append((a, c, pno))
    doc.close()
    bad = []
    texts = [("heading",) + h for h in headings] + [("paragraph",) + p for p in paragraphs]
    compacted = [(kind, t, p0, p1, compact(t)) for kind, t, p0, p1 in texts]
    for a, c, pno in pairs:
        for kind, t, p0, p1, ct in compacted:
            if p0 <= pno <= p1 and a + c in ct:
                bad.append(f"p.{pno} {kind}: ...{a}|{c}... in '{t[:60]}'")
    return {"count": len(bad), "examples": bad, "pairs_checked": len(pairs),
            "pairs_ambiguous": ambiguous, "pages_checked": checked, "pages_skipped": skipped}
