"""The paper's title, taken from the largest text at the top of page 1 (never guessed)."""
from __future__ import annotations

import re
from pathlib import Path


def pdf_title(path: str | Path) -> str:
    """Title as printed, or "" when page 1 has no clear one."""
    import pymupdf
    try:
        with pymupdf.open(str(path)) as doc:
            if doc.needs_pass or not doc.page_count:
                return ""
            page = doc[0]
            lines = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    if abs(line["dir"][1]) > 0.1 or line["bbox"][1] > page.rect.height * 0.6:
                        continue              # rotated side stamp, or too far down
                    text = "".join(s["text"] for s in line["spans"]).strip()
                    if text:
                        lines.append((max(s["size"] for s in line["spans"]), line["bbox"], text))
    except Exception:                         # an unreadable file is reported by the reader itself
        return ""
    for size in sorted({round(s, 1) for s, _, _ in lines}, reverse=True):
        # small capitals: the line's biggest letters count
        same = sorted((b[1], b[0], t) for s, b, t in lines if abs(s - size) <= 0.6)
        text = re.sub(r"\s+", " ", re.sub(r"(?<=[a-z])-\s+(?=[a-z])|(?<=[A-Z])-\s+(?=[A-Z])", "",
                                          " ".join(t for _, _, t in same))).strip()
        if len(re.findall(r"[A-Za-z]", text)) >= 6:
            return text[:300]
    return ""
