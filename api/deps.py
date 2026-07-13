"""Backend resource warehouse.

Expensive objects (embedding model, reranker, BM25 index, ChromaDB connection,
chunk store, LLM client) are built ONCE at process startup (`load_app_state`)
and stored in a module-level singleton. Every request then reads that same
instance via `get_app_state` — cheap, no reload.

FastAPI's `Depends` does NOT cache by default: it would re-run whatever
function you pass it on every request. So the "load once" behavior here is
deliberate — `load_app_state()` and `get_app_state()` are split on purpose,
the former is called once from main.py's lifespan, the latter is what routes
declare via `Depends(get_app_state)`.

`app.dependency_overrides[get_app_state] = ...` in tests swaps in a fake
AppState (mocked heavy fields, real cheap ones like chunk_store) with no
changes to route code.
"""
from __future__ import annotations

import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Settings, settings as default_settings
from generation.llm import LLMClient, get_llm_client
from models import Chunk
from observability.logger import get_layer_logger
from retrieval.bm25_search import BM25Index
from retrieval.retriever import build_chunk_store

logger = get_layer_logger("api_deps")

DB_PATH = Path("database/state.db")


@dataclass
class AppState:
    """Everything a request needs, built once and shared across requests."""

    collection: Any             # ChromaDB collection handle (connection, not the vectors themselves)
    embed_model: Any            # BGE-large (SentenceTransformer)
    rerank_model: Any           # BGE-Reranker-Large (CrossEncoder)
    bm25_index: BM25Index
    chunk_store: dict[str, Chunk]
    llm_client: LLMClient
    tickers: list[str]          # companies actually servable (for /companies, filters)
    fiscal_years: list[int]


_state: AppState | None = None


def discover_available_filings(db_path: Path = DB_PATH) -> tuple[list[str], list[int]]:
    """Query embedding_status for (ticker, fiscal_year) pairs actually embedded.

    Lets the API auto-discover what's servable instead of hardcoding tickers —
    ingest a new company/year and the next restart picks it up with no code change.
    """
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT DISTINCT ticker, fiscal_year FROM embedding_status WHERE status='done'"
    ).fetchall()
    conn.close()
    tickers = sorted({r[0] for r in rows})
    fiscal_years = sorted({r[1] for r in rows})
    return tickers, fiscal_years


def load_app_state(settings: Settings = default_settings) -> AppState:
    """Build every expensive resource once. Call this from main.py's lifespan startup.

    Takes tens of seconds (model weights load from disk). Never call per-request.
    """
    import chromadb
    from sentence_transformers import SentenceTransformer

    from retrieval.reranker import load_reranker

    global _state

    tickers, fiscal_years = discover_available_filings()
    logger.info("Discovered servable filings: tickers=%s years=%s", tickers, fiscal_years)

    logger.info("Loading embedding model: %s", settings.embedding_model)
    embed_model = SentenceTransformer(settings.embedding_model)

    logger.info("Loading reranker")
    rerank_model = load_reranker()

    logger.info("Connecting to ChromaDB at %s", settings.chroma_path)
    chroma_client = chromadb.PersistentClient(path=settings.chroma_path)
    collection = chroma_client.get_collection("filings_tech")

    logger.info("Building BM25 index + chunk store")
    bm25_index = BM25Index(tickers=tickers, fiscal_years=fiscal_years)
    chunk_store = build_chunk_store(tickers=tickers, fiscal_years=fiscal_years)

    llm_client = get_llm_client(settings)

    _state = AppState(
        collection=collection,
        embed_model=embed_model,
        rerank_model=rerank_model,
        bm25_index=bm25_index,
        chunk_store=chunk_store,
        llm_client=llm_client,
        tickers=tickers,
        fiscal_years=fiscal_years,
    )
    logger.info("AppState ready: %d chunks, %d BM25 entries", len(chunk_store), len(bm25_index._chunk_ids))
    return _state


def get_app_state() -> AppState:
    """FastAPI dependency: return the already-loaded singleton (cheap, no I/O).

    Raises if called before load_app_state() — a route reached before startup
    finished should fail loudly, not silently serve with missing resources.
    """
    if _state is None:
        raise RuntimeError("AppState not loaded — load_app_state() must run at startup first")
    return _state
