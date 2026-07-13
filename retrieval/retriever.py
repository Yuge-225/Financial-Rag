"""Layer 5: Two-stage retrieval — the main entry point.

Stage 1 (Recall): Vector search + BM25 run in parallel; results fused with RRF.
Stage 2 (Precision): Cross-encoder reranker re-scores ~30 RRF candidates; top-k returned.

Public API:
    retrieve(query, collection, embed_model, bm25_index, rerank_model, ...) -> list[RetrievedContext]

Caller is responsible for loading all model/index objects once at startup and
passing them in.  This module owns only the orchestration logic.

chunk_store is a dict[chunk_id -> Chunk] built from ChromaDB metadata at
startup by build_chunk_store().  We read parent_content from it to populate
the Chunk objects returned to Layer 6.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models import Chunk, FilingMetadata, RetrievedContext
from observability.logger import get_layer_logger
from retrieval.bm25_search import BM25Index
from retrieval.reranker import rerank
from retrieval.vector_search import vector_search

logger = get_layer_logger("layer5_retriever")

CHUNKS_DIR = Path("data/chunks")

_RRF_K = 60


# ---------------------------------------------------------------------------
# Chunk store — maps chunk_id → Chunk built from disk (chunks.json)
# ---------------------------------------------------------------------------

def build_chunk_store(
    chunks_dir: Path = CHUNKS_DIR,
    tickers: Optional[list[str]] = None,
    fiscal_years: Optional[list[int]] = None,
) -> dict[str, Chunk]:
    """Read all chunks.json files and return a dict[chunk_id → Chunk].

    Only child chunks are indexed in ChromaDB, but we need both child and
    parent objects: child for the lookup key, parent for its content.
    So we load all chunks here.
    """
    store: dict[str, Chunk] = {}
    for path in sorted(chunks_dir.glob("*/*/chunks.json")):
        ticker = path.parent.parent.name
        try:
            year = int(path.parent.name)
        except ValueError:
            continue
        if tickers and ticker not in tickers:
            continue
        if fiscal_years and year not in fiscal_years:
            continue

        data = json.loads(path.read_text(encoding="utf-8"))
        for raw in data.get("chunks", []):
            filing_raw = raw["filing"]
            filing = FilingMetadata(
                ticker=filing_raw["ticker"],
                company_name=filing_raw["company_name"],
                cik=filing_raw["cik"],
                fiscal_year=filing_raw["fiscal_year"],
                filing_date=filing_raw["filing_date"],
                file_path=filing_raw["file_path"],
                file_hash=filing_raw["file_hash"],
            )
            chunk = Chunk(
                chunk_id=raw["chunk_id"],
                content=raw["content"],
                chunk_type=raw["chunk_type"],
                item_section=raw["item_section"],
                page_start=raw["page_start"],
                page_end=raw["page_end"],
                parent_chunk_id=raw.get("parent_chunk_id"),
                filing=filing,
            )
            store[chunk.chunk_id] = chunk

    logger.info("Chunk store built: %d total chunks", len(store))
    return store


# ---------------------------------------------------------------------------
# RRF fusion
# ---------------------------------------------------------------------------

def _rrf_fuse(
    vector_ranked: list[tuple[str, float]],
    bm25_ranked: list[tuple[str, float]],
    k: int = _RRF_K,
) -> list[tuple[str, float]]:
    """Merge two ranked lists using Reciprocal Rank Fusion.

    Each list is (chunk_id, raw_score) sorted best-first.
    Only the rank position is used; raw scores are discarded.
    RRF_score(d) = Σ 1 / (k + rank_i(d))   where rank is 1-based.

    Returns list of (chunk_id, rrf_score) sorted descending.
    """
    scores: dict[str, float] = {}

    for rank, (chunk_id, _) in enumerate(vector_ranked, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)

    for rank, (chunk_id, _) in enumerate(bm25_ranked, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# ---------------------------------------------------------------------------
# Main retrieve function
# ---------------------------------------------------------------------------

def retrieve(
    query: str,
    collection,
    embed_model,
    bm25_index: BM25Index,
    rerank_model,
    chunk_store: dict[str, Chunk],
    filters: Optional[dict[str, Any]] = None,
    top_k_stage1: int = 20,
    top_k_final: int = 5,
) -> list[RetrievedContext]:
    """Two-stage retrieval pipeline.

    Args:
        query:          User query string.
        collection:     Open ChromaDB collection (filings_tech, etc.).
        embed_model:    Loaded SentenceTransformer (BAAI/bge-large-en-v1.5).
        bm25_index:     Pre-built BM25Index instance.
        rerank_model:   Loaded CrossEncoder (BAAI/bge-reranker-large).
        chunk_store:    dict[chunk_id → Chunk] built by build_chunk_store().
        filters:        ChromaDB metadata filter, e.g. {"fiscal_year": {"$eq": 2024}}.
        top_k_stage1:   Candidates per branch in Stage 1 (default 20).
        top_k_final:    Final results returned after reranking (default 5).

    Returns:
        list[RetrievedContext] sorted by rerank_score descending.
        Each item holds the *parent* Chunk so the LLM gets full context.
    """
    # Stage 1a: vector retrieval — returns (chunk_id, distance), lower = closer
    vector_results = vector_search(query, collection, embed_model, top_k_stage1, filters)
    # Convert distance to similarity score: similarity = 1 - distance/2 (cosine, [0,2] → [0,1])
    vector_ranked = [(cid, 1.0 - dist / 2.0) for cid, dist in vector_results]

    # Stage 1b: BM25 keyword retrieval — returns (chunk_id, bm25_score), higher = better
    # `filters` is passed through here too — BM25 has no database to delegate
    # filtering to, so it must apply the same filter itself (see matches_filter
    # in bm25_search.py); otherwise unfiltered BM25 hits leak into RRF fusion
    # even when the vector branch correctly respected the filter.
    bm25_results = bm25_index.search(query, top_k=top_k_stage1, filters=filters)

    logger.info(
        "Stage 1 — vector: %d, bm25: %d candidates",
        len(vector_ranked), len(bm25_results),
    )

    # RRF fusion
    fused = _rrf_fuse(vector_ranked, bm25_results)
    logger.info("After RRF fusion: %d unique candidates", len(fused))

    # Build rerank candidates keyed by the chunk we will ultimately RETURN
    # (the parent when the hit is a child). Multiple children can map to the
    # same parent, so we dedup by the return chunk_id here — otherwise the same
    # parent would be reranked and returned more than once, wasting top-k slots.
    # `fused` is sorted by RRF descending, so the first-seen child of a parent
    # carries that parent's best RRF score.
    return_chunks: dict[str, Chunk] = {}
    candidates_for_rerank: list[tuple[str, str, float]] = []
    for chunk_id, rrf_score in fused:
        child = chunk_store.get(chunk_id)
        if child is None:
            continue
        if child.parent_chunk_id:
            parent = chunk_store.get(child.parent_chunk_id)
            return_chunk = parent if parent else child
        else:
            return_chunk = child
        return_id = return_chunk.chunk_id
        if return_id in return_chunks:
            continue  # parent already represented by a higher-RRF child
        return_chunks[return_id] = return_chunk
        candidates_for_rerank.append((return_id, return_chunk.content, rrf_score))

    # Stage 2: reranking (on unique return chunks → top-k are distinct)
    rerank_input = [(rid, text) for rid, text, _ in candidates_for_rerank]
    reranked = rerank(query, rerank_input, rerank_model, top_k=top_k_final)

    # Build RetrievedContext objects
    # rrf_score used as relevance_score; rerank_score from Stage 2
    rrf_score_map = {rid: score for rid, _, score in candidates_for_rerank}
    results: list[RetrievedContext] = []
    for return_id, rerank_score in reranked:
        results.append(
            RetrievedContext(
                chunk=return_chunks[return_id],
                relevance_score=rrf_score_map.get(return_id, 0.0),
                rerank_score=rerank_score,
            )
        )

    logger.info(
        "retrieve() done: %d results, top rerank_score=%.4f",
        len(results),
        results[0].rerank_score if results else 0.0,
    )
    return results
