# Financial RAG

A retrieval-augmented Q&A system over SEC 10-K filings, with a two-stage retrieval
pipeline, hard-constrained generation with citation grounding, and a React chat
frontend.

![Demo screenshot](docs/screenshot.png)

## What it does

Ask a question about a company's 10-K filing in plain English — e.g. *"What was
Apple's net income in fiscal 2024?"* or *"How did net income change from fiscal
2020 to fiscal 2024?"* — and get back an answer grounded in the actual filing
text, with clickable citations that jump to and highlight the exact source
passage.

- **No hallucinated numbers.** The system only answers from retrieved context
  and refuses (rather than guesses) when the filings don't contain the answer.
- **Every figure is traceable.** Each citation links back to the exact chunk
  and quote it came from.
- **Cross-year questions work without manual filters.** The user just types
  the question in natural language; retrieval scopes itself from the query text.

## Architecture

```
                          ┌─────────────── Offline ingestion (batch) ───────────────┐
                          │  download → parse → chunk → enrich tables → embed        │
                          │  (SEC EDGAR HTML → ChromaDB vectors + BM25 index)         │
                          └────────────────────────────────────────────────────────────┘

                          ┌─────────────────── Online serving ────────────────────────┐
  React chat UI  ──HTTP──►  FastAPI (api/)                                            │
                          │    │                                                       │
                          │    ├─► Retrieval: vector search (bi-encoder) + BM25        │
                          │    │              → RRF fusion → cross-encoder rerank      │
                          │    │                                                       │
                          │    └─► Generation: constrained prompt → LLM → citation     │
                          │                    validation → structured response       │
                          └────────────────────────────────────────────────────────────┘
```

**Retrieval (two-stage):**
- Stage 1 (recall): a bi-encoder (`BAAI/bge-large-en-v1.5`) does semantic vector
  search over ChromaDB, run in parallel with a BM25 keyword index. Results are
  merged with Reciprocal Rank Fusion (RRF).
- Stage 2 (precision): a cross-encoder reranker (`BAAI/bge-reranker-large`)
  re-scores the fused candidates for the final top-k.

**Table handling:** financial tables in raw markdown are hard for both the
embedder and the reranker to match against natural-language questions. Each
table chunk gets an LLM-generated natural-language description prepended to
its content at ingestion time (a form of Contextual Retrieval), so the same
chunk that gets embedded/indexed/reranked also carries the numbers in
plain English.

**Generation:** the LLM is constrained to answer only from retrieved context,
cite every figure, and explicitly refuse when the context doesn't contain the
answer. A post-generation validator checks that every number in the answer
traces back to the source text.

**Evaluation:** a synthetic test-set generator (SDG) builds labeled
question/answer pairs directly from known chunks (the source chunk becomes
the ground truth automatically), with an LLM-based verification pass and
human spot-checking to catch generation errors before they pollute results.

## Tech stack

- **Backend:** Python, FastAPI, ChromaDB, `rank-bm25`, `sentence-transformers`
  (BGE embedding + reranker models), DeepSeek API (OpenAI-compatible) for
  generation — the LLM provider is pluggable (DeepSeek / Ollama / OpenAI)
- **Frontend:** React + Vite, plain CSS (no UI framework)
- **Data source:** SEC EDGAR 10-K filings (HTML)

## Project structure

```
├── api/                # FastAPI backend (thin HTTP layer over retrieval/ + generation/)
│   ├── deps.py          #   loads models/indexes once at startup, shared across requests
│   ├── schemas.py        #   request/response contracts
│   ├── main.py            #   app entry point, lifespan, CORS, routing
│   └── routes/ask.py       #   /ask endpoint orchestration
├── ingestion/           # Offline pipeline: download → parse → chunk → enrich → embed
├── retrieval/           # Two-stage retrieval (vector search, BM25, RRF, reranking)
├── generation/           # Constrained prompting, pluggable LLM client, hallucination validation
├── evaluation/           # Synthetic test-set generation + retrieval/generation metrics
├── database/              # SQLite schema + helpers for pipeline state tracking
├── observability/         # Structured logging
├── tools/                 # CLI utilities (ask a question end-to-end, re-run ingestion, inspectors)
├── tests/                 # Unit tests
├── frontend/              # React chat UI
│   └── src/
│       ├── components/     # Sidebar, ChatPanel, Message, SourcePanel, SourceViewer, ...
│       ├── api.js            # fetch() wrappers around the backend API
│       └── App.jsx            # top-level state + layout
├── models.py              # Shared Pydantic data contracts used across all layers
└── config.py               # Centralized settings (pydantic-settings, reads .env)
```

## Running it locally

### Prerequisites

- Python 3.11+
- Node.js 18+
- A DeepSeek API key (or adapt `generation/llm.py` for another OpenAI-compatible provider)

### 1. Backend setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and set DEEPSEEK_API_KEY=<your key>
```

### 2. Build the corpus (offline ingestion)

The vector store and models are not included in this repo — run the pipeline
once to populate them:

```bash
python database/init_db.py
python database/seed.py
python -m ingestion.run_download        # download 10-K filings from SEC EDGAR
python -c "from ingestion.parser import parse_all_filings; parse_all_filings()"
python -c "from ingestion.chunker import chunk_all_filings; chunk_all_filings()"
python -m ingestion.table_enrich        # add NL descriptions to table chunks
python -c "from ingestion.vectorizer import embed_all_filings; embed_all_filings()"
```

(`tools/rerun_ingestion.py` wraps steps 3–6 into a single command for a full
reset + rebuild.)

### 3. Start the backend

```bash
uvicorn api.main:app --reload
```

Visit `http://localhost:8000/docs` for interactive API docs.

### 4. Start the frontend

```bash
cd frontend
npm install
npm run dev
```

Visit `http://localhost:5173`.

### Running tests

```bash
pytest tests/unit/
```

## Known limitations

- Single-turn only — no conversation memory across questions yet.
- No streaming — the frontend waits for the full answer (citations and
  confidence depend on the complete generated text).
- No authentication — not intended for public deployment as-is.
- Currently ingested for a single company (Apple, FY2020–2024) as a proof of
  concept; the pipeline generalizes to more companies/filings.
