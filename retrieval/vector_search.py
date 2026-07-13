"""Layer 5 — Stage 1a: Vector retrieval via ChromaDB.

Encodes the query with BGE-large (same model as Layer 4) and queries the
appropriate collection with optional metadata filters.

Returns a ranked list of (chunk_id, distance) pairs where distance is the
raw ChromaDB cosine distance (0 = identical, 2 = opposite).  The caller
(retriever.py) converts distance to a 0-1 similarity score before building
RetrievedContext objects.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from observability.logger import get_layer_logger

logger = get_layer_logger("layer5_vector_search")

_INSTRUCTION_PREFIX = "Represent this question for searching relevant passages: "


def vector_search(
    query: str,
    collection,
    model,
    top_k: int = 20,
    filters: Optional[dict[str, Any]] = None,
) -> list[tuple[str, float]]:
    """Query ChromaDB and return ranked (chunk_id, distance) pairs.

    Args:
        query:      Raw user query string.
        collection: ChromaDB collection object (already opened by caller).
        model:      Loaded SentenceTransformer model (BAAI/bge-large-en-v1.5).
        top_k:      Number of candidates to retrieve.
        filters:    ChromaDB where-clause dict, e.g. {"fiscal_year": {"$eq": 2024}}.

    Returns:
        List of (chunk_id, distance) sorted ascending by distance (most similar first).
        Distance is ChromaDB cosine distance in [0, 2].
    """
    prefixed = _INSTRUCTION_PREFIX + query
    embedding = model.encode([prefixed], normalize_embeddings=True).tolist()[0]

    kwargs: dict[str, Any] = {
        "query_embeddings": [embedding],
        "n_results": top_k,
        "include": ["distances"],
    }
    if filters:
        kwargs["where"] = filters

    results = collection.query(**kwargs)

    ids: list[str] = results["ids"][0]
    distances: list[float] = results["distances"][0]

    ranked = sorted(zip(ids, distances), key=lambda x: x[1])
    logger.debug("vector_search returned %d candidates for query: %.60s", len(ranked), query)
    return ranked
