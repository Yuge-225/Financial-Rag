"""Layer 4: Vectorization.

Embeds child chunks into ChromaDB using BAAI/bge-large-en-v1.5 (1024-dim, English).
Only child chunks are embedded — they're the retrieval units for precision.
Parent content is stored as ChromaDB metadata so Layer 5 can return it to the LLM
without a second disk read.

Collection naming: sector-based, derived from tickers.csv 'sector' column.
  tech → filings_tech, healthcare → filings_healthcare, etc.
Model stored at models/ (not committed to git; ~1.3 GB download on first run).

chunk_id format reminder: {TICKER}_{YEAR}_{ITEM}_e{IDX}_{SEQ}
  Embedded IDs are child chunk_ids; parent_chunk_id stored in metadata.
"""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from observability.logger import get_layer_logger

logger = get_layer_logger("layer4_vectorizer")

DB_PATH     = Path("database/state.db")
CHUNKS_DIR  = Path("data/chunks")
CHROMA_DIR  = Path("data/chroma_db")
MODELS_DIR  = Path("models")
TICKERS_CSV = Path("data/tickers.csv")

_MODEL_NAME     = "BAAI/bge-large-en-v1.5"
_BATCH_SIZE     = 32
_BATCH_INTERVAL = 0.1   # seconds between batches to avoid OOM on large filings
_MAX_RETRIES    = 3

# Short sector slug (from tickers.csv) → ChromaDB collection name
_SECTOR_COLLECTION: dict[str, str] = {
    "tech":             "filings_tech",
    "healthcare":       "filings_healthcare",
    "financials":       "filings_financials",
    "consumer_disc":    "filings_consumer_disc",
    "communication":    "filings_comm",
    "industrials":      "filings_industrials",
    "consumer_staples": "filings_consumer_stap",
    "energy":           "filings_energy",
    "utilities":        "filings_utilities",
    "real_estate":      "filings_realestate",
    "materials":        "filings_materials",
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def embed_filing(
    ticker: str,
    fiscal_year: int,
    model,          # SentenceTransformer — typed loosely to avoid import at module level
    client,         # chromadb.PersistentClient
    sector_map: dict[str, str],
) -> None:
    """Embed child chunks for one filing and upsert into ChromaDB.

    Reads data/chunks/{ticker}/{fiscal_year}/chunks.json, embeds child chunks
    in batches, upserts to the sector-appropriate collection, and records the
    result in embedding_status.
    """
    chunks_path = CHUNKS_DIR / ticker / str(fiscal_year) / "chunks.json"
    if not chunks_path.exists():
        raise FileNotFoundError(f"chunks.json not found: {chunks_path}")

    data       = json.loads(chunks_path.read_text(encoding="utf-8"))
    all_chunks = data["chunks"]

    # Retrieval units = the chunks that go into the vector store.
    # Text: only the small child chunks (their parent is context, expanded later).
    # Tables: the standalone table chunk itself — it has NO child to represent it,
    # so if we filtered on parent_chunk_id alone (like text parents) every table
    # would silently fall out of the index and no financial figure could be found.
    retrieval_units = [
        c for c in all_chunks
        if c["parent_chunk_id"] is not None      # text child chunk
        or c["chunk_type"] == "table"            # standalone table (its own retrieval unit)
    ]
    if not retrieval_units:
        logger.warning(f"{ticker} {fiscal_year}: no retrieval units found, skipping")
        _update_db(ticker, fiscal_year, "done", embedded_count=0, child_count=0)
        return

    # Parent content lookup: parent_chunk_id → full parent text (for metadata)
    parent_content: dict[str, str] = {
        c["chunk_id"]: c["content"]
        for c in all_chunks
        if c["chunk_type"] == "text" and c["parent_chunk_id"] is None
    }

    col_name   = _collection_name(ticker, sector_map)
    collection = client.get_or_create_collection(
        name=col_name,
        metadata={"hnsw:space": "cosine"},
    )

    _update_db(ticker, fiscal_year, "embedding",
               collection_name=col_name, child_count=len(retrieval_units))
    logger.info(f"{ticker} {fiscal_year}: embedding {len(retrieval_units)} units → '{col_name}'")

    total_embedded = 0
    for batch_start in range(0, len(retrieval_units), _BATCH_SIZE):
        batch     = retrieval_units[batch_start: batch_start + _BATCH_SIZE]
        ids       = [c["chunk_id"] for c in batch]
        documents = [c["content"] for c in batch]
        metadatas = [
            {
                "ticker":          c["filing"]["ticker"],
                "fiscal_year":     c["filing"]["fiscal_year"],
                "item_section":    c["item_section"],
                "parent_chunk_id": c["parent_chunk_id"] or "",
                # A table is its own context (no parent); text children point to a parent.
                "parent_content":  c["content"] if c["chunk_type"] == "table"
                                   else parent_content.get(c["parent_chunk_id"], ""),
                "page_start":      c["page_start"],
                "page_end":        c["page_end"],
            }
            for c in batch
        ]

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                embeddings = model.encode(
                    documents, batch_size=_BATCH_SIZE, show_progress_bar=False
                ).tolist()
                collection.upsert(
                    ids=ids, embeddings=embeddings,
                    documents=documents, metadatas=metadatas,
                )
                total_embedded += len(batch)
                break
            except Exception as exc:
                if attempt == _MAX_RETRIES:
                    raise
                wait = 2 ** attempt
                logger.warning(
                    f"Batch {batch_start}–{batch_start + len(batch)} "
                    f"failed (attempt {attempt}/{_MAX_RETRIES}): {exc} — retrying in {wait}s"
                )
                time.sleep(wait)

        time.sleep(_BATCH_INTERVAL)
        logger.debug(f"{ticker} {fiscal_year}: {total_embedded}/{len(retrieval_units)} embedded")

    _update_db(ticker, fiscal_year, "done",
               collection_name=col_name,
               embedded_count=total_embedded,
               child_count=len(retrieval_units))
    logger.info(f"{ticker} {fiscal_year}: done — {total_embedded} chunks in '{col_name}'")


def embed_all_filings(
    db_path: Path = DB_PATH,
    tickers: list[str] | None = None,
) -> None:
    """Embed all filings with chunking_status=done that haven't been embedded yet.

    Safe to re-run: pending rows are auto-inserted; upsert handles partial retries.
    """
    import chromadb
    from sentence_transformers import SentenceTransformer

    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            INSERT OR IGNORE INTO embedding_status (ticker, fiscal_year, status)
            SELECT ticker, fiscal_year, 'pending'
            FROM chunking_status
            WHERE status = 'done'
        """)
        conn.commit()

        if tickers:
            placeholders = ",".join("?" * len(tickers))
            rows = conn.execute(
                f"""
                SELECT ticker, fiscal_year FROM embedding_status
                WHERE status = 'pending' AND ticker IN ({placeholders})
                ORDER BY ticker, fiscal_year
                """,
                tickers,
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT ticker, fiscal_year FROM embedding_status "
                "WHERE status = 'pending' ORDER BY ticker, fiscal_year"
            ).fetchall()

    if not rows:
        logger.info("No filings pending embedding.")
        return

    logger.info(f"Found {len(rows)} filing(s) to embed")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Loading {_MODEL_NAME} (cache: {MODELS_DIR})")
    model  = SentenceTransformer(_MODEL_NAME, cache_folder=str(MODELS_DIR))
    logger.info("Model ready")

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client     = chromadb.PersistentClient(path=str(CHROMA_DIR))
    sector_map = _load_sector_map()

    for ticker, fiscal_year in rows:
        try:
            embed_filing(ticker, fiscal_year, model, client, sector_map)
        except Exception as exc:
            logger.error(f"{ticker} {fiscal_year}: failed — {exc}", exc_info=True)
            _update_db(ticker, fiscal_year, "failed", error_msg=str(exc)[:500])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_sector_map() -> dict[str, str]:
    """ticker → sector slug (e.g. 'tech'); falls back to 'tech' if CSV missing."""
    sector_map: dict[str, str] = {}
    if TICKERS_CSV.exists():
        with open(TICKERS_CSV, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sector_map[row["ticker"]] = row.get("sector", "tech")
    return sector_map


def _collection_name(ticker: str, sector_map: dict[str, str]) -> str:
    sector = sector_map.get(ticker, "tech")
    return _SECTOR_COLLECTION.get(sector, f"filings_{sector}")


def _update_db(
    ticker: str,
    fiscal_year: int,
    status: str,
    collection_name: str | None = None,
    embedded_count: int | None = None,
    child_count: int | None = None,
    error_msg: str | None = None,
) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            UPDATE embedding_status
            SET status          = ?,
                collection_name = COALESCE(?, collection_name),
                model_name      = ?,
                embedded_count  = COALESCE(?, embedded_count),
                child_count     = COALESCE(?, child_count),
                error_msg       = ?,
                embedded_at     = CASE WHEN ? = 'done' THEN CURRENT_TIMESTAMP ELSE embedded_at END,
                updated_at      = CURRENT_TIMESTAMP
            WHERE ticker = ? AND fiscal_year = ?
            """,
            (
                status, collection_name, _MODEL_NAME,
                embedded_count, child_count, error_msg,
                status, ticker, fiscal_year,
            ),
        )
        conn.commit()


if __name__ == "__main__":
    embed_all_filings(tickers=["AAPL"])
