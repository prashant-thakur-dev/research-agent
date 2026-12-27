"""The same checks for the OCR version, plus tests for OCR itself."""
import pypdfium2
import pytest
from pypdf import PdfReader

import pdf_search_ocr
from test_pdf_search import FakeEmbedding, make_pdf


@pytest.fixture
def embed(tmp_path, monkeypatch):
    fake = FakeEmbedding()
    monkeypatch.setattr(pdf_search_ocr, "PDFS", tmp_path / "pdfs")
    monkeypatch.setattr(pdf_search_ocr, "DB", tmp_path / "index")
    monkeypatch.setattr(pdf_search_ocr, "EMBED", fake)
    monkeypatch.setattr(pdf_search_ocr, "NO_TEXT", set())
    monkeypatch.setattr(pdf_search_ocr, "read_scan", lambda path, number: "")
    return fake


def test_best_match_comes_first_with_its_page(embed):
    make_pdf(pdf_search_ocr.PDFS / "policy.pdf", "Every holiday is paid", "A refund takes 5 days")
    assert pdf_search_ocr.search_pdfs("refund").startswith("[policy.pdf, page 2]\nA refund takes 5 days")


def test_index_follows_the_folder(embed):
    pdf = pdf_search_ocr.PDFS / "a.pdf"
    make_pdf(pdf, "old laptop rule")
    pdf_search_ocr.search_pdfs("laptop")
    embed.seen.clear()
    pdf_search_ocr.search_pdfs("laptop")
    assert embed.seen == ["laptop"]  # unchanged file: only the question is embedded
    make_pdf(pdf, "new laptop rule")
    result = pdf_search_ocr.search_pdfs("laptop")
    assert "new laptop" in result and "old laptop" not in result
    pdf.unlink()
    assert pdf_search_ocr.search_pdfs("laptop").startswith("No searchable PDFs")


def test_interrupted_indexing_is_repaired(embed):
    make_pdf(pdf_search_ocr.PDFS / "a.pdf", "holiday", "refund")
    pdf_search_ocr.search_pdfs("x")
    pdf_search_ocr.open_index().delete(ids=["a.pdf:1"])
    assert "page 2" in pdf_search_ocr.search_pdfs("refund")


def test_bad_files_are_reported_and_others_still_work(embed):
    make_pdf(pdf_search_ocr.PDFS / "good.pdf", "refund")
    make_pdf(pdf_search_ocr.PDFS / "scan.pdf", "")
    (pdf_search_ocr.PDFS / "broken.pdf").write_bytes(b"not a pdf")
    result = pdf_search_ocr.search_pdfs("refund")
    assert "[good.pdf, page 1]" in result
    assert "scan.pdf: no text found" in result and "broken.pdf: could not be read" in result


def test_only_pages_without_text_use_ocr(embed, monkeypatch):
    calls = []
    monkeypatch.setattr(pdf_search_ocr, "read_scan",
                        lambda path, number: calls.append(number) or "scanned refund rule")
    make_pdf(pdf_search_ocr.PDFS / "mixed.pdf", "holiday", "")
    assert pdf_search_ocr.search_pdfs("refund").startswith("[mixed.pdf, page 2]\nscanned refund rule")
    pdf_search_ocr.search_pdfs("refund")
    assert calls == [2]  # page 1 has text, and the second search reuses the index


def test_unreadable_scan_is_not_retried(embed, monkeypatch):
    calls = []
    monkeypatch.setattr(pdf_search_ocr, "read_scan", lambda path, number: calls.append(number) or "")
    make_pdf(pdf_search_ocr.PDFS / "blank.pdf", "")
    for _ in range(2):
        assert "blank.pdf: no text found" in pdf_search_ocr.search_pdfs("refund")
    assert calls == [1]


def test_real_ocr_reads_a_picture_of_text(tmp_path):
    make_pdf(tmp_path / "text.pdf", "Hotel bills need a receipt")
    with pypdfium2.PdfDocument(tmp_path / "text.pdf") as pdf:
        pdf[0].render(scale=2).to_pil().save(tmp_path / "scan.pdf", resolution=144)
    assert not PdfReader(tmp_path / "scan.pdf").pages[0].extract_text().strip()
    assert "receipt" in pdf_search_ocr.read_scan(tmp_path / "scan.pdf", 1)


def test_chunks_overlap_and_lose_no_words():
    words = [f"w{i}" for i in range(1000)]
    chunks = pdf_search_ocr.split_text(" ".join(words))
    assert all(len(c) <= pdf_search_ocr.CHUNK for c in chunks)
    assert set(words) <= set(" ".join(chunks).split())
    assert all(a[-50:] in b for a, b in zip(chunks, chunks[1:]))
    assert pdf_search_ocr.split_text(" \n ") == []
