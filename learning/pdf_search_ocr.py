"""RAG with OCR: like pdf_search.py, but it can also read scanned PDFs.
Pages with real text are read directly. Pages without it are turned into a
picture, and OCR recognises the letters. The rest is the same: chunks ->
embeddings -> vector database. Everything here runs on your computer.

This file works on its own: copy it to any project, install the packages
imported below, and set PDFS to the folder with your PDFs.

To debug, search for "DEBUG" and put breakpoints on the lines below those
comments. START at DEBUG 1. Steps OCR, 3 and 4 run only for new or changed
PDFs: delete the pdf_index_ocr folder to see them again."""
import hashlib
import sys
import threading
from functools import cache
from pathlib import Path

import chromadb
import pypdfium2
from chromadb.config import Settings
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from pypdf import PdfReader
from rapidocr import RapidOCR

PDFS = Path(__file__).parent.parent / "pdfs"
DB = Path(__file__).parent.parent / "pdf_index_ocr"
CHUNK, OVERLAP = 1000, 150  # characters; the embedding model ignores text past ~256 tokens
EMBED = DefaultEmbeddingFunction()  # all-MiniLM-L6-v2, downloaded once (~80 MB)
SCALE = 2  # OCR picture size, 144 dots per inch; try 3 for tiny print (slower)
NO_TEXT = set()  # files where even OCR found nothing, so we do not retry each search
LOCK = threading.Lock()  # the agent may call tools in parallel; index one at a time


def open_index():
    client = chromadb.PersistentClient(DB, Settings(anonymized_telemetry=False))
    return client.get_or_create_collection(
        "pdfs", embedding_function=EMBED, configuration={"hnsw": {"space": "cosine"}})


def split_text(text: str) -> list[str]:
    """Overlap the chunks, so a sentence cut by one is whole in the next."""
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = start + CHUNK
        if end < len(text):  # end at a space, not in the middle of a word
            space = text.rfind(" ", start + CHUNK // 2, end)
            end = space if space != -1 else end
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - OVERLAP
    return chunks


@cache  # loading the models is slow, so do it once, and only if OCR is needed
def engine():
    return RapidOCR(params={"Global.log_level": "error"})


def read_scan(path, number: int) -> str:
    """Return the text on one page of a PDF. Page numbers start at 1."""
    with pypdfium2.PdfDocument(path) as pdf:
        picture = pdf[number - 1].render(scale=SCALE).to_numpy()
        # DEBUG OCR: look at `result.txts` (lines) and `result.scores` (1.0 = certain)
        result = engine()(picture)
    return "\n".join(result.txts or [])


def read_pages(path):
    """Yield (page number, text). Pages without real text are read with OCR."""
    for number, page in enumerate(PdfReader(path).pages, 1):
        text = page.extract_text()
        yield number, text if text.strip() else read_scan(path, number)


def sync(index) -> list[str]:
    """Make the index match the pdfs/ folder. Unchanged files are skipped.
    Returns a message for each file that could not be indexed."""
    PDFS.mkdir(exist_ok=True)
    files = {p.relative_to(PDFS).as_posix(): p
             for p in sorted(PDFS.rglob("*")) if p.suffix.lower() == ".pdf"}
    stored = {}  # file name -> [hash, chunks expected, chunks found]
    for m in index.get(include=["metadatas"])["metadatas"]:
        stored.setdefault(m["file"], [m["hash"], m["total"], 0])[2] += 1
    for name in stored.keys() - files.keys():
        index.delete(where={"file": name})

    problems = []
    for name, path in files.items():
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            # Comparing the counts catches a file whose indexing was interrupted.
            # DEBUG 2: is this file new? `old_hash` is None if it was never indexed
            old_hash, expected, count = stored.get(name, (None, 0, 0))
            if old_hash == digest and count == expected:
                continue
            chunks = [] if digest in NO_TEXT else [
                (number, chunk) for number, text in read_pages(path) for chunk in split_text(text)]
        except Exception as e:  # one broken PDF must not stop the others
            problems.append(f"{name}: could not be read ({e})")
            chunks = []
        else:
            if not chunks:
                NO_TEXT.add(digest)
                problems.append(f"{name}: no text found, even with OCR")
        # DEBUG 3: look at `chunks`, a list of (page number, text)
        if name in stored:
            index.delete(where={"file": name})
        for i in range(0, len(chunks), 100):
            batch = chunks[i:i + 100]
            # DEBUG 4: each chunk in `batch` is embedded and stored here
            index.add(
                ids=[f"{name}:{i + j}" for j in range(len(batch))],
                documents=[chunk for _, chunk in batch],
                metadatas=[{"file": name, "page": number, "hash": digest, "total": len(chunks)}
                           for number, _ in batch])
    return problems


def search_pdfs(query: str) -> str:
    """Search the user's own PDF files by meaning. Returns the closest passages
    with file name and page number. They may not be relevant, so check them."""
    try:
        with LOCK:
            # DEBUG 1 (START HERE): look at `query`, then step into sync()
            index = open_index()
            problems = sync(index)
            found = index.query(query_texts=[query], n_results=5) if index.count() else None
    except Exception as e:
        return f"PDF search failed: {e}"
    # DEBUG 5: look at `found`: documents, metadatas, distances (lower = closer)
    parts = [f"[{m['file']}, page {m['page']}]\n{text}"
             for text, m in zip(found["documents"][0], found["metadatas"][0])] if found else [
        "No searchable PDFs. Ask the user to add some to the pdfs folder."]
    if problems:
        parts.append("Not searched:\n" + "\n".join(problems))
    return "\n\n".join(parts)


if __name__ == "__main__":  # try the search without the agent
    if len(sys.argv) < 2:
        sys.exit('Usage: python learning/pdf_search_ocr.py "your question"')
    sys.stdout.reconfigure(encoding="utf-8")  # PDFs hold symbols Windows can't always print
    print(search_pdfs(" ".join(sys.argv[1:])))
