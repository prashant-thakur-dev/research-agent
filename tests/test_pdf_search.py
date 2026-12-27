"""A tiny fake embedding keeps these tests fast, with no model download."""
import pytest
from chromadb import EmbeddingFunction
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import pdf_search

WORDS = ["refund", "holiday", "laptop"]


class FakeEmbedding(EmbeddingFunction):
    def __init__(self):
        self.seen = []

    def __call__(self, input):
        self.seen += input
        return [[float(t.lower().count(w)) for w in WORDS] + [0.1] for t in input]


def make_pdf(path, *pages):
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(600, 800)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    path.parent.mkdir(exist_ok=True)
    writer.write(path)


@pytest.fixture
def embed(tmp_path, monkeypatch):
    fake = FakeEmbedding()
    monkeypatch.setattr(pdf_search, "PDFS", tmp_path / "pdfs")
    monkeypatch.setattr(pdf_search, "DB", tmp_path / "index")
    monkeypatch.setattr(pdf_search, "EMBED", fake)
    return fake


def test_best_match_comes_first_with_its_page(embed):
    make_pdf(pdf_search.PDFS / "policy.pdf", "Every holiday is paid", "A refund takes 5 days")
    assert pdf_search.search_pdfs("refund").startswith("[policy.pdf, page 2]\nA refund takes 5 days")


def test_index_follows_the_folder(embed):
    pdf = pdf_search.PDFS / "a.pdf"
    make_pdf(pdf, "old laptop rule")
    pdf_search.search_pdfs("laptop")
    embed.seen.clear()
    pdf_search.search_pdfs("laptop")
    assert embed.seen == ["laptop"]  # unchanged file: only the question is embedded
    make_pdf(pdf, "new laptop rule")
    result = pdf_search.search_pdfs("laptop")
    assert "new laptop" in result and "old laptop" not in result
    pdf.unlink()
    assert pdf_search.search_pdfs("laptop").startswith("No searchable PDFs")


def test_interrupted_indexing_is_repaired(embed):
    make_pdf(pdf_search.PDFS / "a.pdf", "holiday", "refund")
    pdf_search.search_pdfs("x")
    pdf_search.open_index().delete(ids=["a.pdf:1"])
    assert "page 2" in pdf_search.search_pdfs("refund")


def test_bad_files_are_reported_and_others_still_work(embed):
    make_pdf(pdf_search.PDFS / "good.pdf", "refund")
    make_pdf(pdf_search.PDFS / "scan.pdf", "")
    (pdf_search.PDFS / "broken.pdf").write_bytes(b"not a pdf")
    result = pdf_search.search_pdfs("refund")
    assert "[good.pdf, page 1]" in result
    assert "scan.pdf: no text found" in result and "broken.pdf: could not be read" in result


def test_chunks_overlap_and_lose_no_words():
    words = [f"w{i}" for i in range(1000)]
    chunks = pdf_search.split_text(" ".join(words))
    assert all(len(c) <= pdf_search.CHUNK for c in chunks)
    assert set(words) <= set(" ".join(chunks).split())
    assert all(a[-50:] in b for a, b in zip(chunks, chunks[1:]))
    assert pdf_search.split_text(" \n ") == []
