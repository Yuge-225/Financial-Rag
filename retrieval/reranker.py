"""Layer 5 — Stage 2: Cross-encoder reranking with BAAI/bge-reranker-large.

A cross-encoder scores (query, passage) pairs jointly, giving much higher
precision than the bi-encoder used in Stage 1.  It is slow (O(n) forward
passes), so it only sees the ~30 candidates that survive RRF fusion — not
the full corpus.

The raw logit output from BGE-Reranker is passed through sigmoid to produce
a 0–1 relevance score.  Higher is better.

Model storage: models/ directory (gitignored, ~1.3 GB; downloaded once).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from observability.logger import get_layer_logger

logger = get_layer_logger("layer5_reranker")

MODELS_DIR = Path("models")
_RERANKER_MODEL = "BAAI/bge-reranker-large"


def load_reranker(models_dir: Path = MODELS_DIR):
    """Load BGE-Reranker-Large from local cache (downloads on first call).

    CrossEncoder is imported here (not at module level) to avoid pulling in
    sentence_transformers in environments where tensorflow conflicts with
    protobuf (conda base / ENV-002).
    """
    from sentence_transformers import CrossEncoder  # lazy import — see module docstring

    cache_path = models_dir / "bge-reranker-large"
    model_id = str(cache_path) if cache_path.exists() else _RERANKER_MODEL
    logger.info("Loading reranker from %s", model_id)
    model = CrossEncoder(model_id, max_length=512)
    if not cache_path.exists():
        model.save(str(cache_path))
        logger.info("Reranker saved to %s", cache_path)
    return model


def rerank(
    query: str,
    candidates: list[tuple[str, str]],
    model: CrossEncoder,
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """Rerank candidate passages and return top-k (chunk_id, rerank_score) pairs.

    Args:
        query:      The user query.
        candidates: List of (chunk_id, passage_text) to score.
        model:      Loaded CrossEncoder model.
        top_k:      Number of results to return.

    Returns:
        List of (chunk_id, rerank_score) sorted descending, length <= top_k.
        rerank_score is sigmoid(logit) ∈ (0, 1).
    """
    if not candidates:
        return []

    pairs = [[query, text] for _, text in candidates]
    logits = model.predict(pairs)

    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    scored = [
        (chunk_id, _sigmoid(float(logit)))
        for (chunk_id, _), logit in zip(candidates, logits)
    ]
    scored.sort(key=lambda x: x[1], reverse=True)

    result = scored[:top_k]
    logger.debug(
        "reranker top-1 score=%.4f, top-%d score=%.4f",
        result[0][1] if result else 0.0,
        top_k,
        result[-1][1] if result else 0.0,
    )
    return result
