"""Tests for what is different in the medium and large versions."""
import os
from pathlib import Path

import pytest

import pdf_search_large
import pdf_search_medium
from test_pdf_search import FakeEmbedding, make_pdf


@pytest.fixture(params=[pdf_search_medium, pdf_search_large], ids=["medium", "large"])
def any_size(request, tmp_path, monkeypatch):
    return use(request.param, tmp_path, monkeypatch)


@pytest.fixture
def medium(tmp_path, monkeypatch):
    return use(pdf_search_medium, tmp_path, monkeypatch)


@pytest.fixture
def large(tmp_path, monkeypatch):
    return use(pdf_search_large, tmp_path, monkeypatch)


def use(module, tmp_path, monkeypatch):
    monkeypatch.setattr(module, "PDFS", tmp_path / "pdfs")
    monkeypatch.setattr(module, "DB", tmp_path / "index")
    monkeypatch.setattr(module, "EMBED", FakeEmbedding())
    if module is pdf_search_medium:
        monkeypatch.setattr(module, "SKIPPED", {})
    return module


def count_reads(monkeypatch):
    reads, real = [], Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: reads.append(p.name) or real(p))
    return reads


def refresh(module):
    if module is pdf_search_large:
        module.index_pdfs()


def test_index_follows_the_folder(any_size):
    pdf = any_size.PDFS / "a.pdf"
    make_pdf(pdf, "holiday", "old laptop rule")
    refresh(any_size)
    assert any_size.search_pdfs("laptop").startswith("[a.pdf, page 2]")
    make_pdf(pdf, "a much newer laptop rule")
    refresh(any_size)
    result = any_size.search_pdfs("laptop")
    assert "newer laptop" in result and "old laptop" not in result
    any_size.open_index().delete(ids=["a.pdf:0"])  # as if indexing was interrupted
    refresh(any_size)
    assert "newer laptop" in any_size.search_pdfs("laptop")
    pdf.unlink()
    refresh(any_size)
    assert "No searchable PDFs" in any_size.search_pdfs("laptop")


def test_bad_files_are_reported_every_time(any_size):
    make_pdf(any_size.PDFS / "scan.pdf", "")
    (any_size.PDFS / "broken.pdf").write_bytes(b"not a pdf")
    refresh(any_size)
    for _ in range(2):
        result = any_size.search_pdfs("refund")
        assert "scan.pdf: no text found" in result and "broken.pdf: could not be read" in result


def test_medium_reads_only_files_that_look_changed(medium, monkeypatch):
    pdf = medium.PDFS / "a.pdf"
    make_pdf(pdf, "refund")
    make_pdf(medium.PDFS / "scan.pdf", "")
    medium.search_pdfs("refund")
    reads = count_reads(monkeypatch)
    medium.search_pdfs("refund")
    assert reads == []
    os.utime(pdf, (1, 1))  # new time, same content: read once, but do not embed again
    medium.EMBED.seen.clear()
    medium.search_pdfs("refund")
    medium.search_pdfs("refund")
    assert reads == ["a.pdf"] and medium.EMBED.seen == ["refund", "refund"]


def test_large_search_never_touches_the_pdfs(large, monkeypatch):
    make_pdf(large.PDFS / "a.pdf", "refund")
    assert "not indexed yet" in large.search_pdfs("refund")
    large.index_pdfs()
    reads = count_reads(monkeypatch)
    make_pdf(large.PDFS / "b.pdf", "refund refund")
    result = large.search_pdfs("refund")
    assert reads == [] and "b.pdf" not in result and "PDFs last indexed:" in result
    large.index_pdfs()
    assert "b.pdf" in large.search_pdfs("refund")
