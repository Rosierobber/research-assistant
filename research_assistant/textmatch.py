"""Matching that ignores hyphens, spaces and case.

A line-end hyphen can be repaired wrongly (reason-able, reason able,
reasonable). Search and every checker must compare text with these helpers,
so such a leftover can never change a result.
"""
from __future__ import annotations

import re
import unicodedata

_KEEP = re.compile(r"[a-z0-9]")


def _prep(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def compact(text: str) -> str:
    """Letters and digits only, lower case: 'Reason-able' -> 'reasonable'."""
    return "".join(_KEEP.findall(_prep(text)))


def compact_with_map(text: str) -> tuple[str, list[int]]:
    """Compact form plus, for each compact character, its index in the original text."""
    prepped = _prep(text)
    out, index = [], []
    if len(prepped) != len(text):  # NFKC changed lengths (e.g. ligatures): map per original char
        for i, ch in enumerate(text):
            for c in _prep(ch):
                if _KEEP.match(c):
                    out.append(c)
                    index.append(i)
        return "".join(out), index
    for i, c in enumerate(prepped):
        if _KEEP.match(c):
            out.append(c)
            index.append(i)
    return "".join(out), index


def same_text(a: str, b: str) -> bool:
    return compact(a) == compact(b)


def find_all(needle: str, haystack: str) -> list[tuple[int, int]]:
    """Every place `needle` occurs in `haystack`, ignoring hyphens, spaces and case.
    Returns (start, end) offsets in the original haystack."""
    n = compact(needle)
    if not n:
        return []
    h, index = compact_with_map(haystack)
    spans = []
    start = h.find(n)
    while start >= 0:
        end = start + len(n) - 1
        spans.append((index[start], index[end] + 1))
        start = h.find(n, start + 1)
    return spans


def contains(haystack: str, needle: str) -> bool:
    return bool(find_all(needle, haystack))
