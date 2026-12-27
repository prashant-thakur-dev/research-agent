# Research Agent

An AI agent that searches the web and your own PDFs, reads pages, calls a
weather API and saves reports after you approve them. Built with LangChain 1.x and LangGraph.

## Run it

You need Python 3.11 or newer.

1. Create an environment: `python -m venv .venv`
2. Turn it on: `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`)
3. Install: `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and paste in your API key
5. Check the setup: `python -m pytest`
6. See the bare agent loop: `python step1_raw_loop.py`
7. Use the full agent: `python agent.py`

Try: "Compare the top 3 vector databases and save a report."

## Search your own PDFs

Put PDF files in a `pdfs/` folder here, then ask: "What do my PDFs say about
refunds?" To try the search alone: `python pdf_search.py "refund rules"`

- The first search downloads a small embedding model (about 80 MB) and indexes
  your files. Later searches only index files you added or changed.
- Indexing stays on your computer. When the agent searches, the passages it
  finds are sent to the AI model you chose in `.env`.
- Scanned PDFs hold pictures, not text. `pdf_search_ocr.py` reads those too, a few
  seconds a page, once per file: `python pdf_search_ocr.py "hotel limit"`
- To give the agent the OCR version, change its import in `agent.py` to
  `from pdf_search_ocr import search_pdfs`

### Which version?

| File | For | On each question |
| --- | --- | --- |
| `pdf_search.py` | A few PDFs | Reads every PDF to see if it changed |
| `pdf_search_medium.py` | Hundreds | Checks size and modified time, reads only changed files |
| `pdf_search_large.py` | Thousands | Only searches. Run it with `--index` after changing PDFs |

Each has its own index and works on its own. Changes are marked `DIFFERENT`.

## Files

| File | What it teaches |
| --- | --- |
| `step1_raw_loop.py` | How tool calling works without a framework |
| `tools.py` | Writing safe tools that report errors to the model |
| `pdf_search.py` | RAG: chunks, embeddings and a vector database |
| `pdf_search_ocr.py` | The same search, with OCR for scanned pages |
| `agent.py` | `create_agent`, memory, step limits, human approval |
| `test_agent.py` | Testing an agent without paying for a model |
| `test_pdf_search.py` | Testing search without downloading a model |
| `test_pdf_search_sizes.py` | What the medium and large versions do differently |
| `test_pdf_search_ocr.py` | The same checks, plus OCR on a real picture |

## Next upgrades

- [x] RAG: a tool that searches your own PDFs, using a vector database
- [ ] MCP: move the tools into an MCP server
- [ ] Evaluation: 20 test questions, scored, with tracing in LangSmith
- [ ] FastAPI backend, Docker, and a live deployment
