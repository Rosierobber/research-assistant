"""Bad files are reported, never crash the reader."""
import pytest

from pdf_factory import (ZERO_PAGE_PDF, make_blank_pdf, make_paper, make_scanned_pdf, make_simple_pdf)
from research_assistant.pdf_reader import read_pdf


def test_encrypted_with_password(tmp_path):
    p = tmp_path / "enc.pdf"
    make_simple_pdf(p, encrypt_user_pw="secret")
    r = read_pdf(p)
    assert r.status == "encrypted" and "password" in r.message.lower()
    assert r.chunks == []


def test_encrypted_without_open_password_is_read(tmp_path):
    p = tmp_path / "owner.pdf"
    make_simple_pdf(p, "Owner password only.", encrypt_owner_only=True)
    r = read_pdf(p)
    assert r.status == "ok" and "Owner password only." in r.text


def test_zero_bytes(tmp_path):
    p = tmp_path / "zero.pdf"
    p.write_bytes(b"")
    assert read_pdf(p).status == "empty"


def test_zero_pages(tmp_path):
    p = tmp_path / "nopages.pdf"
    p.write_bytes(ZERO_PAGE_PDF)
    assert read_pdf(p).status == "empty"


def test_blank_pages(tmp_path):
    p = tmp_path / "blank.pdf"
    make_blank_pdf(p, 3)
    r = read_pdf(p)
    assert r.status == "empty" and r.page_count == 3


def test_garbage_bytes(tmp_path):
    p = tmp_path / "junk.pdf"
    p.write_bytes(bytes(range(256)) * 40)
    assert read_pdf(p).status == "corrupt"


def test_text_file_named_pdf(tmp_path):
    p = tmp_path / "notes.pdf"
    p.write_text("these are notes, not a pdf\n", encoding="utf-8")
    assert read_pdf(p).status == "corrupt"


def test_truncated_pdf_does_not_crash(tmp_path):
    full = tmp_path / "full.pdf"
    make_paper(full, seed=1)
    blob = full.read_bytes()
    for frac in (0.1, 0.5, 0.9):
        p = tmp_path / f"cut{frac}.pdf"
        p.write_bytes(blob[: int(len(blob) * frac)])
        r = read_pdf(p)
        assert r.status in {"corrupt", "ok", "empty", "error", "partly_scanned"}
        assert r.message


def test_damaged_middle_does_not_crash(tmp_path):
    full = tmp_path / "full.pdf"
    make_paper(full, seed=2)
    blob = bytearray(full.read_bytes())
    mid = len(blob) // 2
    blob[mid:mid + 400] = b"\x00" * 400
    p = tmp_path / "damaged.pdf"
    p.write_bytes(bytes(blob))
    r = read_pdf(p)
    assert r.status and r.message


def test_scanned_pdf(tmp_path):
    p = tmp_path / "scan.pdf"
    make_scanned_pdf(p, pages=2)
    r = read_pdf(p)
    assert r.status == "scanned"
    assert r.scanned_pages == [1, 2]
    assert "OCR" in r.message


def test_partly_scanned_pdf(tmp_path):
    p = tmp_path / "mixed.pdf"
    make_scanned_pdf(p, pages=2, with_text_page=True)
    r = read_pdf(p)
    assert r.status == "partly_scanned"
    assert r.scanned_pages == [2, 3]
    assert r.chunks and all(c.page_start == 1 for c in r.chunks)


def test_missing_file_and_folder(tmp_path):
    assert read_pdf(tmp_path / "missing.pdf").status == "not_found"
    assert read_pdf(tmp_path).status == "not_found"
