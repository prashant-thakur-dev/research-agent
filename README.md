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
6. See the bare agent loop: `python learning/step1_raw_loop.py`
7. Use the full agent: `python agent.py`

Try: "Compare the top 3 vector databases and save a report."

## Search your own PDFs

Put PDF files in a `pdfs/` folder here, then ask: "What do my PDFs say about
refunds?" To try the search alone: `python pdf_search.py "refund rules"`

- The first search downloads a small embedding model (about 80 MB) and indexes
  your files. Later searches only index files you added or changed.
- Indexing stays on your computer. When the agent searches, the passages it
  finds are sent to the AI model you chose in `.env`.
- Scanned PDFs hold pictures, not text. `learning/pdf_search_ocr.py` reads those
  too, a few seconds a page: `python learning/pdf_search_ocr.py "hotel limit"`
- To give the agent the OCR version, change the import in `mcp_server.py` to
  `from learning.pdf_search_ocr import search_pdfs`

### Which version?

| File | For | On each question |
| --- | --- | --- |
| `pdf_search.py` | A few PDFs | Reads every PDF to see if it changed |
| `learning/pdf_search_medium.py` | Hundreds | Checks size and modified time, reads only changed files |
| `learning/pdf_search_large.py` | Thousands | Only searches. Run it with `--index` after changing PDFs |

Each has its own index and works on its own. Changes are marked `DIFFERENT`.

## Use the tools in other apps

`agent.py` starts `mcp_server.py` by itself. Other MCP apps can use the same tools
with this setting (use full paths, and `.venv/bin/python` on Mac or Linux):

```json
{"mcpServers": {"research-tools": {
  "command": "C:/path/to/research-agent/.venv/Scripts/python.exe",
  "args": ["C:/path/to/research-agent/mcp_server.py"]}}}
```

The y/n question before saving a report is part of `agent.py`. In another app,
that app decides whether to ask you first.

## Files

| File | What it does |
| --- | --- |
| `agent.py` | The agent: `create_agent`, memory, step limits, human approval |
| `mcp_server.py` | Offers the tools to the agent and other apps over MCP |
| `tools.py` | Web search, page reading, weather and reports |
| `pdf_search.py` | RAG: chunks, embeddings and a vector database |
| `tests/` | Tests that need no paid model |

`learning/` holds files the agent does not need, each with tests:

| File | What it teaches |
| --- | --- |
| `step1_raw_loop.py` | How tool calling works without a framework |
| `pdf_search_ocr.py` | PDF search with OCR for scanned pages |
| `pdf_search_medium.py` | PDF search for hundreds of files |
| `pdf_search_large.py` | PDF search for thousands of files |

## Next upgrades

- [x] RAG: a tool that searches your own PDFs, using a vector database
- [x] MCP: move the tools into an MCP server
- [ ] Evaluation: 20 test questions, scored, with tracing in LangSmith
- [ ] FastAPI backend, Docker, and a live deployment
