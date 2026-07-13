"""Unit tests for Layer 5 retrieval modules.

All model/DB I/O is mocked.  Tests cover:
  - _rrf_fuse: formula correctness and edge cases
  - vector_search: encoding, ChromaDB call, ranking
  - BM25Index: tokenizer, search ranking
  - retrieve(): orchestration — stage 1 + RRF + stage 2 + output structure
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from retrieval.bm25_search import BM25Index, _tokenize, matches_filter
from retrieval.retriever import _rrf_fuse, build_chunk_store, retrieve
from retrieval.vector_search import vector_search
from tests.fixtures.fake_metadata import make_filing_metadata


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_chunk_json(
    chunk_id: str,
    content: str,
    parent_chunk_id=None,
    chunk_type: str = "text",
    item_section: str = "Item 7",
) -> dict:
    meta = make_filing_metadata()
    return {
        "chunk_id": chunk_id,
        "content": content,
        "chunk_type": chunk_type,
        "item_section": item_section,
        "page_start": 1,
        "page_end": 2,
        "parent_chunk_id": parent_chunk_id,
        "filing": {
            "ticker": meta.ticker,
            "company_name": meta.company_name,
            "cik": meta.cik,
            "fiscal_year": meta.fiscal_year,
            "filing_date": str(meta.filing_date),
            "file_path": str(meta.file_path),
            "file_hash": meta.file_hash,
        },
    }


def _write_chunks(tmp_path: Path, chunks: list[dict]) -> None:
    out = tmp_path / "AAPL" / "2024"
    out.mkdir(parents=True)
    (out / "chunks.json").write_text(json.dumps({"chunks": chunks}), encoding="utf-8")


def _write_chunks_at(tmp_path: Path, ticker: str, year: int, chunks: list[dict]) -> None:
    # BM25Index derives (ticker, fiscal_year) from the DIRECTORY name, not the
    # chunk JSON's embedded `filing` field — this lets tests place chunks
    # under an arbitrary ticker/year to exercise filtering.
    out = tmp_path / ticker / str(year)
    out.mkdir(parents=True)
    (out / "chunks.json").write_text(json.dumps({"chunks": chunks}), encoding="utf-8")


def _make_embed_model(dim: int = 1024) -> MagicMock:
    model = MagicMock()
    result = MagicMock()
    result.tolist.return_value = [[0.1] * dim]
    model.encode.return_value = result
    return model


def _make_collection(ids: list[str], distances: list[float]) -> MagicMock:
    col = MagicMock()
    col.query.return_value = {"ids": [ids], "distances": [distances]}
    return col


def _make_rerank_model(scores: list[float]) -> MagicMock:
    model = MagicMock()
    model.predict.return_value = scores
    return model


# ---------------------------------------------------------------------------
# 1. _rrf_fuse
# ---------------------------------------------------------------------------

def test_rrf_fuse_single_list():
    vector = [("a", 0.9), ("b", 0.8), ("c", 0.7)]
    result = _rrf_fuse(vector, [])
    ids = [r[0] for r in result]
    assert ids == ["a", "b", "c"]


def test_rrf_fuse_chunk_in_both_lists_scores_higher():
    vector = [("a", 0.9), ("b", 0.8)]
    bm25 = [("b", 10.0), ("c", 8.0)]
    result = dict(_rrf_fuse(vector, bm25))
    # b appears in both → higher than a (only in vector) and c (only in bm25)
    assert result["b"] > result["a"]
    assert result["b"] > result["c"]


def test_rrf_fuse_formula_correctness():
    # a is rank-1 in vector, rank-1 in bm25 → score = 2/(60+1) = 0.032787
    vector = [("a", 1.0)]
    bm25 = [("a", 5.0)]
    result = dict(_rrf_fuse(vector, bm25))
    expected = 1.0 / (60 + 1) + 1.0 / (60 + 1)
    assert abs(result["a"] - expected) < 1e-9


def test_rrf_fuse_sorted_descending():
    vector = [("a", 0.9), ("b", 0.8), ("c", 0.7)]
    bm25 = [("c", 9.0), ("b", 8.0), ("a", 7.0)]
    result = _rrf_fuse(vector, bm25)
    scores = [s for _, s in result]
    assert scores == sorted(scores, reverse=True)


def test_rrf_fuse_empty_both_lists():
    assert _rrf_fuse([], []) == []


def test_rrf_fuse_deduplicates_chunk_ids():
    vector = [("a", 0.9)]
    bm25 = [("a", 5.0)]
    result = _rrf_fuse(vector, bm25)
    assert len(result) == 1


# ---------------------------------------------------------------------------
# 2. vector_search
# ---------------------------------------------------------------------------

def test_vector_search_calls_encode_with_prefix():
    model = _make_embed_model()
    col = _make_collection(["id1"], [0.1])
    vector_search("Apple revenue", col, model, top_k=1)
    encoded_text = model.encode.call_args[0][0][0]
    assert encoded_text.startswith("Represent this question for searching relevant passages:")


def test_vector_search_passes_filters_to_collection():
    model = _make_embed_model()
    col = _make_collection(["id1"], [0.1])
    filters = {"fiscal_year": {"$eq": 2024}}
    vector_search("query", col, model, top_k=1, filters=filters)
    call_kwargs = col.query.call_args.kwargs
    assert call_kwargs["where"] == filters


def test_vector_search_returns_sorted_ascending_by_distance():
    model = _make_embed_model()
    ids = ["a", "b", "c"]
    distances = [0.5, 0.1, 0.3]
    col = _make_collection(ids, distances)
    result = vector_search("q", col, model, top_k=3)
    returned_distances = [d for _, d in result]
    assert returned_distances == sorted(returned_distances)


def test_vector_search_no_filters_omits_where_clause():
    model = _make_embed_model()
    col = _make_collection(["id1"], [0.2])
    vector_search("q", col, model, top_k=1, filters=None)
    assert "where" not in col.query.call_args.kwargs


# ---------------------------------------------------------------------------
# 3. BM25Index
# ---------------------------------------------------------------------------

def test_tokenize_lowercases():
    tokens = _tokenize("Apple Inc")
    assert "apple" in tokens
    assert "inc" in tokens


def test_tokenize_keeps_financial_numbers():
    tokens = _tokenize("revenue $93,736M")
    assert "$93,736m" in tokens


def test_bm25_index_only_indexes_child_chunks(tmp_path):
    pid = "AAPL_2024_item7_e0001_0000"
    cid = "AAPL_2024_item7_e0001_0001"
    _write_chunks(tmp_path, [
        _make_chunk_json(pid, "Parent full context.", parent_chunk_id=None),
        _make_chunk_json(cid, "Child retrieval text.", parent_chunk_id=pid),
    ])
    idx = BM25Index(chunks_dir=tmp_path)
    assert idx._chunk_ids == [cid]


def test_bm25_index_includes_table_chunks(tmp_path):
    # Regression: standalone tables must be indexed by BM25 too, otherwise the
    # exact financial figures they contain are unsearchable by keyword.
    pid = "AAPL_2024_item7_e0001_0000"
    cid = "AAPL_2024_item7_e0001_0001"
    tid = "AAPL_2024_item8_e0050_1000"
    _write_chunks(tmp_path, [
        _make_chunk_json(pid, "Parent.", parent_chunk_id=None),
        _make_chunk_json(cid, "Child text.", parent_chunk_id=pid),
        _make_chunk_json(tid, "| Net income | 93,736 |", parent_chunk_id=None, chunk_type="table"),
    ])
    idx = BM25Index(chunks_dir=tmp_path)
    assert tid in idx._chunk_ids       # table indexed
    assert cid in idx._chunk_ids       # child indexed
    assert pid not in idx._chunk_ids   # text parent not indexed


def test_bm25_index_search_returns_matching_chunk(tmp_path):
    # Need >= 3 documents: BM25Okapi IDF = log((N-n+0.5)/(n+0.5)).
    # With N=2 and n=1, IDF = log(1) = 0 → all scores are 0.
    # With N=3 and n=1, IDF = log(1.667) > 0 → scores are positive.
    pid1 = "AAPL_2024_item7_e0001_0000"
    cid1 = "AAPL_2024_item7_e0001_0001"
    pid2 = "AAPL_2024_item7_e0002_0000"
    cid2 = "AAPL_2024_item7_e0002_0001"
    pid3 = "AAPL_2024_item7_e0003_0000"
    cid3 = "AAPL_2024_item7_e0003_0001"
    _write_chunks(tmp_path, [
        _make_chunk_json(pid1, "Parent one.", parent_chunk_id=None),
        _make_chunk_json(cid1, "Apple net income fiscal 2024.", parent_chunk_id=pid1),
        _make_chunk_json(pid2, "Parent two.", parent_chunk_id=None),
        _make_chunk_json(cid2, "Supply chain disruptions affected operations.", parent_chunk_id=pid2),
        _make_chunk_json(pid3, "Parent three.", parent_chunk_id=None),
        _make_chunk_json(cid3, "Capital expenditures decreased year over year.", parent_chunk_id=pid3),
    ])
    idx = BM25Index(chunks_dir=tmp_path)
    results = idx.search("Apple net income", top_k=5)
    assert len(results) >= 1
    assert results[0][0] == cid1


def test_bm25_index_search_zero_score_chunks_excluded(tmp_path):
    pid = "AAPL_2024_item7_e0001_0000"
    cid = "AAPL_2024_item7_e0001_0001"
    _write_chunks(tmp_path, [
        _make_chunk_json(pid, "Parent.", parent_chunk_id=None),
        _make_chunk_json(cid, "Unrelated text about weather.", parent_chunk_id=pid),
    ])
    idx = BM25Index(chunks_dir=tmp_path)
    results = idx.search("Apple revenue", top_k=5)
    # No keyword overlap → nothing returned
    assert results == []


def test_bm25_index_empty_dir_returns_empty_results(tmp_path):
    idx = BM25Index(chunks_dir=tmp_path)
    assert idx.search("anything") == []


# ---------------------------------------------------------------------------
# 3b. matches_filter — pure function, ChromaDB where-clause evaluator
# ---------------------------------------------------------------------------

def test_matches_filter_none_matches_everything():
    assert matches_filter({"ticker": "AAPL"}, None) is True
    assert matches_filter({"ticker": "AAPL"}, {}) is True


def test_matches_filter_eq_match_and_mismatch():
    meta = {"ticker": "AAPL", "fiscal_year": 2024}
    assert matches_filter(meta, {"ticker": {"$eq": "AAPL"}}) is True
    assert matches_filter(meta, {"ticker": {"$eq": "MSFT"}}) is False


def test_matches_filter_in():
    meta = {"ticker": "MSFT"}
    assert matches_filter(meta, {"ticker": {"$in": ["AAPL", "MSFT"]}}) is True
    assert matches_filter(meta, {"ticker": {"$in": ["AAPL", "GOOGL"]}}) is False


def test_matches_filter_range():
    meta = {"fiscal_year": 2022}
    assert matches_filter(meta, {"fiscal_year": {"$gte": 2020, "$lte": 2024}}) is True
    assert matches_filter(meta, {"fiscal_year": {"$gte": 2023}}) is False
    assert matches_filter(meta, {"fiscal_year": {"$lte": 2021}}) is False


def test_matches_filter_and_requires_all_conditions():
    meta = {"ticker": "AAPL", "fiscal_year": 2024}
    filters = {"$and": [{"ticker": {"$eq": "AAPL"}}, {"fiscal_year": {"$eq": 2024}}]}
    assert matches_filter(meta, filters) is True
    filters_mismatch = {"$and": [{"ticker": {"$eq": "AAPL"}}, {"fiscal_year": {"$eq": 2023}}]}
    assert matches_filter(meta, filters_mismatch) is False


# ---------------------------------------------------------------------------
# 3c. BM25Index.search() — filters (regression for the "BM25 ignores filters,
# leaking wrong-ticker/wrong-year chunks into RRF fusion" bug)
# ---------------------------------------------------------------------------

def test_bm25_index_search_respects_ticker_filter(tmp_path):
    # aapl/msft chunks have IDENTICAL content so they score identically —
    # isolates the filter's effect from BM25 scoring differences. 3 extra
    # filler docs push corpus size to 5, keeping IDF positive for the shared
    # query terms (n=2 of 5) — see the IDF note on test_bm25_index_search_returns_matching_chunk.
    aapl_id = "AAPL_2024_item7_e0001_0000"
    msft_id = "MSFT_2024_item7_e0001_0000"
    text = "Zebraflux quarterly report on net income performance."
    _write_chunks_at(tmp_path, "AAPL", 2024, [_make_chunk_json(aapl_id, text, parent_chunk_id=None, chunk_type="table")])
    _write_chunks_at(tmp_path, "MSFT", 2024, [_make_chunk_json(msft_id, text, parent_chunk_id=None, chunk_type="table")])
    _write_chunks_at(tmp_path, "AAPL", 2023, [
        _make_chunk_json("f1", "Completely unrelated filler alpha content here today.", parent_chunk_id=None, chunk_type="table")
    ])
    _write_chunks_at(tmp_path, "AAPL", 2022, [
        _make_chunk_json("f2", "Something entirely different filler beta material now.", parent_chunk_id=None, chunk_type="table")
    ])
    _write_chunks_at(tmp_path, "AAPL", 2021, [
        _make_chunk_json("f3", "Yet another distinct filler gamma passage right here.", parent_chunk_id=None, chunk_type="table")
    ])

    idx = BM25Index(chunks_dir=tmp_path)

    # Without a filter, both AAPL and MSFT chunks match (identical content).
    unfiltered_ids = {cid for cid, _ in idx.search("Zebraflux quarterly report net income", top_k=10)}
    assert aapl_id in unfiltered_ids
    assert msft_id in unfiltered_ids

    # With ticker=AAPL, MSFT must be excluded even though it scores identically —
    # before the fix, search() ignored `filters` entirely and would still return it.
    filtered_ids = {
        cid for cid, _ in idx.search(
            "Zebraflux quarterly report net income", top_k=10, filters={"ticker": {"$eq": "AAPL"}}
        )
    }
    assert aapl_id in filtered_ids
    assert msft_id not in filtered_ids


def test_bm25_index_search_respects_fiscal_year_range_filter(tmp_path):
    old_id = "AAPL_2020_item7_e0001_0000"
    new_id = "AAPL_2024_item7_e0001_0000"
    text = "Zebraflux quarterly report on net income performance."
    _write_chunks_at(tmp_path, "AAPL", 2020, [_make_chunk_json(old_id, text, parent_chunk_id=None, chunk_type="table")])
    _write_chunks_at(tmp_path, "AAPL", 2024, [_make_chunk_json(new_id, text, parent_chunk_id=None, chunk_type="table")])
    _write_chunks_at(tmp_path, "AAPL", 2023, [
        _make_chunk_json("f1", "Completely unrelated filler alpha content here today.", parent_chunk_id=None, chunk_type="table")
    ])
    _write_chunks_at(tmp_path, "AAPL", 2022, [
        _make_chunk_json("f2", "Something entirely different filler beta material now.", parent_chunk_id=None, chunk_type="table")
    ])
    _write_chunks_at(tmp_path, "AAPL", 2021, [
        _make_chunk_json("f3", "Yet another distinct filler gamma passage right here.", parent_chunk_id=None, chunk_type="table")
    ])

    idx = BM25Index(chunks_dir=tmp_path)

    filtered_ids = {
        cid for cid, _ in idx.search(
            "Zebraflux quarterly report net income", top_k=10,
            filters={"fiscal_year": {"$gte": 2023, "$lte": 2024}},
        )
    }
    assert new_id in filtered_ids
    assert old_id not in filtered_ids  # 2020 excluded by the range


# ---------------------------------------------------------------------------
# 4. build_chunk_store
# ---------------------------------------------------------------------------

def test_build_chunk_store_loads_all_chunks(tmp_path):
    pid = "AAPL_2024_item7_e0001_0000"
    cid = "AAPL_2024_item7_e0001_0001"
    _write_chunks(tmp_path, [
        _make_chunk_json(pid, "Parent text.", parent_chunk_id=None),
        _make_chunk_json(cid, "Child text.", parent_chunk_id=pid),
    ])
    store = build_chunk_store(chunks_dir=tmp_path)
    assert pid in store
    assert cid in store


def test_build_chunk_store_ticker_filter(tmp_path):
    pid = "AAPL_2024_item7_e0001_0000"
    _write_chunks(tmp_path, [_make_chunk_json(pid, "Content.", parent_chunk_id=None)])
    store = build_chunk_store(chunks_dir=tmp_path, tickers=["MSFT"])
    assert len(store) == 0


# ---------------------------------------------------------------------------
# 5. retrieve() — orchestration
# ---------------------------------------------------------------------------

def _setup_retrieve(tmp_path):
    pid = "AAPL_2024_item7_e0001_0000"
    cid = "AAPL_2024_item7_e0001_0001"
    _write_chunks(tmp_path, [
        _make_chunk_json(pid, "Full parent context about Apple revenue.", parent_chunk_id=None),
        _make_chunk_json(cid, "Apple revenue 2024.", parent_chunk_id=pid),
    ])
    chunk_store = build_chunk_store(chunks_dir=tmp_path)
    bm25_index = BM25Index(chunks_dir=tmp_path)
    return pid, cid, chunk_store, bm25_index


def test_retrieve_returns_list_of_retrieved_context(tmp_path):
    pid, cid, chunk_store, bm25_index = _setup_retrieve(tmp_path)
    col = _make_collection([cid], [0.1])
    embed_model = _make_embed_model()
    rerank_model = _make_rerank_model([2.0])

    results = retrieve(
        "Apple revenue",
        col, embed_model, bm25_index, rerank_model, chunk_store,
        top_k_final=1,
    )
    assert len(results) == 1
    from models import RetrievedContext
    assert isinstance(results[0], RetrievedContext)


def test_retrieve_rerank_score_is_not_none(tmp_path):
    pid, cid, chunk_store, bm25_index = _setup_retrieve(tmp_path)
    col = _make_collection([cid], [0.1])
    results = retrieve(
        "Apple revenue",
        col, _make_embed_model(), bm25_index, _make_rerank_model([2.0]),
        chunk_store, top_k_final=1,
    )
    assert results[0].rerank_score is not None


def test_retrieve_returns_parent_chunk(tmp_path):
    pid, cid, chunk_store, bm25_index = _setup_retrieve(tmp_path)
    col = _make_collection([cid], [0.1])
    results = retrieve(
        "Apple revenue",
        col, _make_embed_model(), bm25_index, _make_rerank_model([2.0]),
        chunk_store, top_k_final=1,
    )
    # retrieve() should return the parent chunk (full context) not the child
    assert results[0].chunk.chunk_id == pid


def test_retrieve_dedups_children_of_same_parent(tmp_path):
    # Two children of the SAME parent both get retrieved → the parent must
    # appear only ONCE in the results (regression for the duplicate-parent bug).
    pid = "AAPL_2024_item7_e0001_0000"
    cid1 = "AAPL_2024_item7_e0001_0001"
    cid2 = "AAPL_2024_item7_e0001_0002"
    _write_chunks(tmp_path, [
        _make_chunk_json(pid, "Shared parent content.", parent_chunk_id=None),
        _make_chunk_json(cid1, "Apple revenue detail one.", parent_chunk_id=pid),
        _make_chunk_json(cid2, "Apple revenue detail two.", parent_chunk_id=pid),
    ])
    chunk_store = build_chunk_store(chunks_dir=tmp_path)
    bm25_index = BM25Index(chunks_dir=tmp_path)
    # vector returns BOTH children of the same parent
    col = _make_collection([cid1, cid2], [0.1, 0.2])
    rerank_model = _make_rerank_model([2.0])  # only 1 unique parent survives dedup

    results = retrieve(
        "Apple revenue",
        col, _make_embed_model(), bm25_index, rerank_model,
        chunk_store, top_k_final=5,
    )
    assert len(results) == 1
    assert results[0].chunk.chunk_id == pid


def test_retrieve_sorted_by_rerank_score_descending(tmp_path):
    pid1 = "AAPL_2024_item7_e0001_0000"
    cid1 = "AAPL_2024_item7_e0001_0001"
    pid2 = "AAPL_2024_item7_e0002_0000"
    cid2 = "AAPL_2024_item7_e0002_0001"
    _write_chunks(tmp_path, [
        _make_chunk_json(pid1, "Parent one content.", parent_chunk_id=None),
        _make_chunk_json(cid1, "Apple revenue growth.", parent_chunk_id=pid1),
        _make_chunk_json(pid2, "Parent two content.", parent_chunk_id=None),
        _make_chunk_json(cid2, "Apple net income decline.", parent_chunk_id=pid2),
    ])
    chunk_store = build_chunk_store(chunks_dir=tmp_path)
    bm25_index = BM25Index(chunks_dir=tmp_path)
    col = _make_collection([cid1, cid2], [0.1, 0.2])
    rerank_model = _make_rerank_model([1.0, 3.0])  # cid2 gets higher logit

    results = retrieve(
        "Apple revenue",
        col, _make_embed_model(), bm25_index, rerank_model,
        chunk_store, top_k_final=2,
    )
    scores = [r.rerank_score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_retrieve_empty_collection_returns_empty(tmp_path):
    pid, cid, chunk_store, bm25_index = _setup_retrieve(tmp_path)
    col = _make_collection([], [])
    col.query.return_value = {"ids": [[]], "distances": [[]]}
    results = retrieve(
        "query",
        col, _make_embed_model(), bm25_index, _make_rerank_model([]),
        chunk_store, top_k_final=5,
    )
    assert results == []
