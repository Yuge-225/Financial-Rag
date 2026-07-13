"""Layer 5 — Stage 1b: BM25 keyword retrieval.

Builds an in-memory BM25 index from chunks.json files on disk, then scores
the query against all indexed child chunks.  Exact-word matching complements
vector search for queries containing precise financial figures or entity names.

Index lifecycle: build once at startup (or per-query with caching), search
many times.  The BM25Index class is the public interface; the caller in
retriever.py creates one instance and reuses it.

Token pipeline: lowercase → split on whitespace/punctuation.
This is intentionally simple — financial numbers like "$93,736M" are kept
whole so BM25 can match them exactly.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rank_bm25 import BM25Okapi

from observability.logger import get_layer_logger

logger = get_layer_logger("layer5_bm25_search")

CHUNKS_DIR = Path("data/chunks")

_TOKEN_RE = re.compile(r"[A-Za-z0-9$%.,]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def matches_filter(meta: dict[str, Any], filters: Optional[dict[str, Any]]) -> bool:
    """Evaluate a ChromaDB-style where-clause dict against one chunk's metadata.

    `filters` uses the same syntax vector_search() passes to ChromaDB's `where=`
    (e.g. {"fiscal_year": {"$eq": 2024}} or {"$and": [...]}). BM25 has no
    database to delegate filtering to, so this lets BM25.search() apply the
    identical filter in-process — otherwise BM25 candidates silently ignore
    any filter and leak wrong-ticker/wrong-year chunks into RRF fusion even
    when vector search correctly restricted its side (the "querying 2024 may
    return 2022 data" failure mode the dev manual calls Fatal).
    """
    if not filters:
        return True
    if "$and" in filters:
        return all(matches_filter(meta, f) for f in filters["$and"])

    for key, cond in filters.items():
        value = meta.get(key)
        if "$eq" in cond and value != cond["$eq"]:
            return False
        if "$in" in cond and value not in cond["$in"]:
            return False
        if "$gte" in cond and (value is None or value < cond["$gte"]):
            return False
        if "$lte" in cond and (value is None or value > cond["$lte"]):
            return False
    return True


class BM25Index:
    """In-memory BM25 index built from child chunks on disk.

    Args:
        chunks_dir: Root directory containing per-ticker/year chunks.json files.
        tickers:    Optional allowlist of tickers to index (None = all on disk).
        fiscal_years: Optional allowlist of fiscal years to index (None = all).
    """

    def __init__(
        self,
        chunks_dir: Path = CHUNKS_DIR,
        tickers: Optional[list[str]] = None,
        fiscal_years: Optional[list[int]] = None,
    ) -> None:
        self._chunk_ids: list[str] = []
        self._corpus_tokens: list[list[str]] = []
        self._chunk_meta: list[dict[str, Any]] = []  # {"ticker": ..., "fiscal_year": ...}, parallel to _chunk_ids

        self._build(chunks_dir, tickers, fiscal_years)
        # BM25Okapi raises ZeroDivisionError on an empty corpus
        self._bm25 = BM25Okapi(self._corpus_tokens) if self._corpus_tokens else None
        logger.info("BM25 index built: %d child chunks", len(self._chunk_ids))

    def _build(
        self,
        chunks_dir: Path,
        tickers: Optional[list[str]],
        fiscal_years: Optional[list[int]],
    ) -> None:
        pattern = "*/*/chunks.json"
        for path in sorted(chunks_dir.glob(pattern)):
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
            for chunk in data.get("chunks", []):
                # Index the same retrieval units as Layer 4: text child chunks
                # plus standalone tables. A table has no child to represent it,
                # so skipping parent_chunk_id=None outright would drop every table
                # (and every financial figure it holds) from keyword search.
                is_child = chunk.get("parent_chunk_id") is not None
                is_table = chunk.get("chunk_type") == "table"
                if not (is_child or is_table):
                    continue
                self._chunk_ids.append(chunk["chunk_id"])
                self._corpus_tokens.append(_tokenize(chunk["content"]))
                self._chunk_meta.append({"ticker": ticker, "fiscal_year": year})

    def search(
        self,
        query: str,
        top_k: int = 20,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[tuple[str, float]]:
        """Return ranked (chunk_id, bm25_score) pairs, descending by score.

        Chunks with score 0 are excluded — they have zero keyword overlap with
        the query and contribute nothing useful to RRF fusion. `filters`
        (ChromaDB where-clause syntax) is applied here too, via matches_filter()
        — see its docstring for why BM25 needs its own filter check.
        """
        if not self._chunk_ids or self._bm25 is None:
            return []

        tokens = _tokenize(query)
        scores = self._bm25.get_scores(tokens)

        ranked = sorted(
            (
                (cid, float(sc))
                for cid, sc, meta in zip(self._chunk_ids, scores, self._chunk_meta)
                if sc > 0 and matches_filter(meta, filters)
            ),
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]

        logger.debug("bm25_search returned %d candidates for query: %.60s", len(ranked), query)
        return ranked
