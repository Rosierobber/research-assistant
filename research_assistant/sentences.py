"""Sentence splitting and stable sentence IDs.

A sentence ID depends only on the file's content hash, the sentence's
normalised text and how many identical sentences came before it in the same
file. Reading the same file again always gives the same IDs, whatever the
chunk size setting.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

# Words that end with a full stop but do not end a sentence.
ABBREVIATIONS = {
    "e.g", "i.e", "et al", "al", "fig", "figs", "eq", "eqs", "sec", "secs",
    "tab", "vs", "cf", "dr", "mr", "mrs", "ms", "prof", "etc", "approx",
    "no", "nos", "resp", "ref", "refs", "vol", "pp", "p", "ch", "chap",
    "st", "jr", "inc", "ltd", "co", "dept", "univ", "appx", "def", "thm",
    "lem", "prop", "eqn", "max", "min", "avg", "std", "w.r.t", "a.k.a",
}

# Candidate boundary: . ! or ? (optionally followed by closing quotes/brackets),
# then whitespace, then something that can start a sentence.
_BOUNDARY = re.compile(r"([.!?])([\"'\u201d\u2019)\]]*)(\s+)(?=[\"'\u201c\u2018(\[]?[A-Z0-9])")


def normalise(text: str) -> str:
    """Unicode NFKC, single spaces, trimmed."""
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip()


def _is_abbreviation(before: str) -> bool:
    # last token before the full stop
    m = re.search(r"([A-Za-z][A-Za-z.]*)$", before)
    if not m:
        return False
    token = m.group(1).lower().rstrip(".")
    if token in ABBREVIATIONS:
        return True
    if re.fullmatch(r"[a-z]", token):  # single initial like "J."
        return True
    if before.lower().endswith("et al"):
        return True
    return False


def split_sentences(text: str) -> list[tuple[int, str]]:
    """Split text into sentences. Returns (start_offset, sentence) pairs.

    Offsets refer to the input string, so callers can map a sentence back to
    the page where it starts.
    """
    out: list[tuple[int, str]] = []
    start = 0
    for m in _BOUNDARY.finditer(text):
        punct = m.group(1)
        end = m.end(2)  # include closing quotes/brackets
        before = text[start:m.start(1)]
        if punct == "." and _is_abbreviation(before):
            continue
        if punct == "." and re.search(r"\d$", before) and re.match(r"\d", text[m.end():m.end() + 1] or ""):
            continue  # decimal like 3. 5 is unlikely, but keep numbers together
        piece = text[start:end]
        if piece.strip():
            lead = len(piece) - len(piece.lstrip())
            out.append((start + lead, piece.strip()))
        start = m.end()
    tail = text[start:]
    if tail.strip():
        lead = len(tail) - len(tail.lstrip())
        out.append((start + lead, tail.strip()))
    return out


def sentence_id(doc_sha256: str, sentence: str, occurrence: int) -> str:
    key = f"{doc_sha256}|{normalise(sentence)}|{occurrence}".encode("utf-8")
    return "S-" + hashlib.sha256(key).hexdigest()[:20]
