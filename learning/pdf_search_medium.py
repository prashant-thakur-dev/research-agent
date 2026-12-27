"""PDF search for HUNDREDS of PDFs. Compare with pdf_search.py: the changes are
marked "DIFFERENT".

pdf_search.py reads every PDF in full on each question, to see if it changed.
This one looks at the size and modified time first, which needs no reading, and
reads a file only when one of those is different.

Trade-off: it still checks the file list and loads all chunk metadata on each
question. An edit that keeps both the size and the time is missed (very rare)."""
import hashlib
import sys
import threading
from pathlib import Path

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from pypdf import PdfReader

PDFS = Path(__file__).parent.parent / "pdfs"
DB = Path(__file__).parent.parent / "pdf_index_medium"
CHUNK, OVERLAP = 1000, 150  # characters; the embedding model ignores text past ~256 tokens
EMBED = DefaultEmbeddingFunction()  # all-MiniLM-L6-v2, downloaded once (~80 MB)
SKIPPED = {}  # DIFFERENT: unsearchable files, so they are not read again each time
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


def save_stamp(index, name, stamp):
    """DIFFERENT: remember a new time without embedding the same text again."""
    rows = index.get(where={"file": name}, include=["metadatas"])
    for i in range(0, len(rows["ids"]), 100):
        index.update(ids=rows["ids"][i:i + 100], metadatas=[
            {**m, "size": stamp[0], "mtime": stamp[1]} for m in rows["metadatas"][i:i + 100]])


def sync(index) -> list[str]:
    """Make the index match the pdfs/ folder. Unchanged files are skipped.
    Returns a message for each file that could not be indexed."""
    PDFS.mkdir(exist_ok=True)
    files = {p.relative_to(PDFS).as_posix(): p
             for p in sorted(PDFS.rglob("*")) if p.suffix.lower() == ".pdf"}
    stored = {}  # file name -> [size and time, hash, chunks expected, chunks found]
    for m in index.get(include=["metadatas"])["metadatas"]:
        stored.setdefault(m["file"], [[m["size"], m["mtime"]], m["hash"], m["total"], 0])[3] += 1
    for name in stored.keys() - files.keys():
        index.delete(where={"file": name})

    problems = []
    for name, path in files.items():
        try:
            # DIFFERENT: compare size and time first, without opening the file
            info = path.stat()
            stamp = [info.st_size, info.st_mtime_ns]
            if name in SKIPPED and SKIPPED[name][0] == stamp:
                problems.append(SKIPPED[name][1])
                continue
            # DEBUG 2: is this file new? `old_hash` is None if it was never indexed
            old_stamp, old_hash, expected, count = stored.get(name, (None, None, 0, 0))
            if old_stamp == stamp and count == expected:
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            # Comparing the counts catches a file whose indexing was interrupted.
            if old_hash == digest and count == expected:
                save_stamp(index, name, stamp)  # DIFFERENT: only the time changed
                continue
            chunks = [(number, chunk)
                      for number, page in enumerate(PdfReader(path).pages, 1)
                      for chunk in split_text(page.extract_text())]
        except Exception as e:  # one broken PDF must not stop the others
            problems.append(f"{name}: could not be read ({e})")
            chunks = []  # not added to SKIPPED: the file may only be locked right now
        else:
            if not chunks:
                problems.append(f"{name}: no text found (a scanned PDF needs OCR first)")
                SKIPPED[name] = (stamp, problems[-1])
        # DEBUG 3: look at `chunks`, a list of (page number, text)
        if name in stored:
            index.delete(where={"file": name})
        for i in range(0, len(chunks), 100):
            batch = chunks[i:i + 100]
            # DEBUG 4: each chunk in `batch` is embedded and stored here
            index.add(
                ids=[f"{name}:{i + j}" for j in range(len(batch))],
                documents=[chunk for _, chunk in batch],
                metadatas=[{"file": name, "page": number, "hash": digest, "total": len(chunks),
                            "size": stamp[0], "mtime": stamp[1]}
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
        sys.exit('Usage: python learning/pdf_search_medium.py "your question"')
    sys.stdout.reconfigure(encoding="utf-8")  # PDFs hold symbols Windows can't always print
    print(search_pdfs(" ".join(sys.argv[1:])))
