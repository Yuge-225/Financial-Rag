from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

from ingestion.vectorizer import _SECTOR_COLLECTION, _collection_name, embed_filing


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_chunks_json(root: Path, ticker: str, fiscal_year: int, chunks: list[dict]) -> None:
    out_dir = root / ticker / str(fiscal_year)
    out_dir.mkdir(parents=True)
    (out_dir / "chunks.json").write_text(
        json.dumps({"chunks": chunks}), encoding="utf-8"
    )


def _filing_dict(ticker: str = "AAPL", fiscal_year: int = 2024) -> dict:
    return {
        "ticker": ticker,
        "company_name": "Apple Inc.",
        "cik": "0000320193",
        "fiscal_year": fiscal_year,
        "filing_date": f"{fiscal_year}-11-01",
        "file_path": f"data/raw/{ticker}/{fiscal_year}/10-K.html",
        "file_hash": "a" * 64,
    }


def _parent(chunk_id: str, content: str, section: str = "Item 7", **kw) -> dict:
    return {
        "chunk_id": chunk_id,
        "content": content,
        "chunk_type": "text",
        "item_section": section,
        "page_start": 1,
        "page_end": 2,
        "parent_chunk_id": None,
        "filing": _filing_dict(**kw),
    }


def _child(chunk_id: str, parent_id: str, content: str, section: str = "Item 7", **kw) -> dict:
    c = _parent(chunk_id, content, section, **kw)
    c["parent_chunk_id"] = parent_id
    return c


def _table(chunk_id: str, content: str, section: str = "Item 8", **kw) -> dict:
    # A standalone table chunk: chunk_type=table, parent_chunk_id stays None.
    c = _parent(chunk_id, content, section, **kw)
    c["chunk_type"] = "table"
    return c


def _make_model() -> MagicMock:
    """Mock SentenceTransformer whose encode() returns the right number of embeddings."""
    model = MagicMock()
    def _encode(documents, **kwargs):
        result = MagicMock()
        result.tolist.return_value = [[0.1] * 1024] * len(documents)
        return result
    model.encode.side_effect = _encode
    return model


def _make_client() -> tuple[MagicMock, MagicMock]:
    """Return (client_mock, collection_mock)."""
    collection = MagicMock()
    client = MagicMock()
    client.get_or_create_collection.return_value = collection
    return client, collection


# ---------------------------------------------------------------------------
# 1. _collection_name
# ---------------------------------------------------------------------------

def test_collection_name_tech_sector():
    assert _collection_name("AAPL", {"AAPL": "tech"}) == "filings_tech"


def test_collection_name_financials_sector():
    assert _collection_name("JPM", {"JPM": "financials"}) == "filings_financials"


def test_collection_name_unknown_sector_uses_fallback():
    # Sector not in _SECTOR_COLLECTION → fallback to "filings_{sector}"
    assert _collection_name("XYZ", {"XYZ": "mining"}) == "filings_mining"


def test_collection_name_ticker_not_in_map_defaults_to_tech():
    # ticker absent from sector_map → defaults to "tech"
    assert _collection_name("UNKNOWN", {}) == "filings_tech"


def test_collection_name_all_defined_sectors_resolve():
    for sector, expected in _SECTOR_COLLECTION.items():
        result = _collection_name("TEST", {"TEST": sector})
        assert result == expected, f"Sector '{sector}' should resolve to '{expected}'"


# ---------------------------------------------------------------------------
# 2. embed_filing — child vs parent selection
# ---------------------------------------------------------------------------

@patch("ingestion.vectorizer._update_db")
def test_embed_filing_only_embeds_child_chunks(mock_db, tmp_path):
    pid = "AAPL_2024_item7_e0001_0000"
    cid = "AAPL_2024_item7_e0001_0001"
    _write_chunks_json(tmp_path, "AAPL", 2024, [
        _parent(pid, "Parent context."),
        _child(cid, pid, "Child retrieval text."),
    ])
    client, collection = _make_client()

    with patch("ingestion.vectorizer.CHUNKS_DIR", tmp_path):
        embed_filing("AAPL", 2024, _make_model(), client, {"AAPL": "tech"})

    embedded_ids = collection.upsert.call_args.kwargs["ids"]
    assert cid in embedded_ids
    assert pid not in embedded_ids


@patch("ingestion.vectorizer._update_db")
def test_embed_filing_metadata_fields_are_correct(mock_db, tmp_path):
    pid = "AAPL_2024_item7_e0001_0000"
    cid = "AAPL_2024_item7_e0001_0001"
    _write_chunks_json(tmp_path, "AAPL", 2024, [
        _parent(pid, "Parent content."),
        _child(cid, pid, "Child content.", section="Item 7"),
    ])
    client, collection = _make_client()

    with patch("ingestion.vectorizer.CHUNKS_DIR", tmp_path):
        embed_filing("AAPL", 2024, _make_model(), client, {"AAPL": "tech"})

    meta = collection.upsert.call_args.kwargs["metadatas"][0]
    assert meta["ticker"] == "AAPL"
    assert meta["fiscal_year"] == 2024
    assert meta["item_section"] == "Item 7"
    assert meta["parent_chunk_id"] == pid


@patch("ingestion.vectorizer._update_db")
def test_embed_filing_parent_content_stored_in_child_metadata(mock_db, tmp_path):
    pid = "AAPL_2024_item7_e0001_0000"
    cid = "AAPL_2024_item7_e0001_0001"
    parent_text = "Full parent context with all the rich information."
    _write_chunks_json(tmp_path, "AAPL", 2024, [
        _parent(pid, parent_text),
        _child(cid, pid, "Short child text."),
    ])
    client, collection = _make_client()

    with patch("ingestion.vectorizer.CHUNKS_DIR", tmp_path):
        embed_filing("AAPL", 2024, _make_model(), client, {"AAPL": "tech"})

    meta = collection.upsert.call_args.kwargs["metadatas"][0]
    assert meta["parent_content"] == parent_text


@patch("ingestion.vectorizer._update_db")
def test_embed_filing_embeds_table_chunks(mock_db, tmp_path):
    # Regression: standalone tables (parent_chunk_id=None) must be embedded —
    # they have no child to represent them, so filtering on parent_chunk_id
    # alone would drop every financial table from the index.
    pid = "AAPL_2024_item7_e0001_0000"
    cid = "AAPL_2024_item7_e0001_0001"
    tid = "AAPL_2024_item8_e0050_1000"
    _write_chunks_json(tmp_path, "AAPL", 2024, [
        _parent(pid, "Parent context."),
        _child(cid, pid, "Child text."),
        _table(tid, "| Net income | $ | 93,736 |"),
    ])
    client, collection = _make_client()

    with patch("ingestion.vectorizer.CHUNKS_DIR", tmp_path):
        embed_filing("AAPL", 2024, _make_model(), client, {"AAPL": "tech"})

    embedded_ids: list[str] = []
    for upsert_call in collection.upsert.call_args_list:
        embedded_ids.extend(upsert_call.kwargs["ids"])
    assert tid in embedded_ids       # table IS embedded
    assert cid in embedded_ids       # child still embedded
    assert pid not in embedded_ids   # text parent still skipped


@patch("ingestion.vectorizer._update_db")
def test_embed_filing_table_metadata_uses_own_content(mock_db, tmp_path):
    tid = "AAPL_2024_item8_e0050_1000"
    _write_chunks_json(tmp_path, "AAPL", 2024, [
        _table(tid, "| Net income | $ | 93,736 |"),
    ])
    client, collection = _make_client()

    with patch("ingestion.vectorizer.CHUNKS_DIR", tmp_path):
        embed_filing("AAPL", 2024, _make_model(), client, {"AAPL": "tech"})

    meta = collection.upsert.call_args.kwargs["metadatas"][0]
    # None → "" because ChromaDB metadata rejects None
    assert meta["parent_chunk_id"] == ""
    # a table is its own context
    assert meta["parent_content"] == "| Net income | $ | 93,736 |"


@patch("ingestion.vectorizer._update_db")
def test_embed_filing_no_children_skips_upsert(mock_db, tmp_path):
    pid = "AAPL_2024_item7_e0001_0000"
    _write_chunks_json(tmp_path, "AAPL", 2024, [
        _parent(pid, "Only a parent, no children."),
    ])
    client, collection = _make_client()

    with patch("ingestion.vectorizer.CHUNKS_DIR", tmp_path):
        embed_filing("AAPL", 2024, _make_model(), client, {"AAPL": "tech"})

    collection.upsert.assert_not_called()
    mock_db.assert_called_with("AAPL", 2024, "done", embedded_count=0, child_count=0)


@patch("ingestion.vectorizer._update_db")
def test_embed_filing_uses_correct_collection(mock_db, tmp_path):
    pid = "AAPL_2024_item7_e0001_0000"
    cid = "AAPL_2024_item7_e0001_0001"
    _write_chunks_json(tmp_path, "AAPL", 2024, [
        _parent(pid, "Parent."),
        _child(cid, pid, "Child."),
    ])
    client, _ = _make_client()

    with patch("ingestion.vectorizer.CHUNKS_DIR", tmp_path):
        embed_filing("AAPL", 2024, _make_model(), client, {"AAPL": "tech"})

    client.get_or_create_collection.assert_called_once_with(
        name="filings_tech",
        metadata={"hnsw:space": "cosine"},
    )


@patch("ingestion.vectorizer._update_db")
def test_embed_filing_db_marked_done_on_success(mock_db, tmp_path):
    pid = "AAPL_2024_item7_e0001_0000"
    cid = "AAPL_2024_item7_e0001_0001"
    _write_chunks_json(tmp_path, "AAPL", 2024, [
        _parent(pid, "Parent."),
        _child(cid, pid, "Child."),
    ])
    client, _ = _make_client()

    with patch("ingestion.vectorizer.CHUNKS_DIR", tmp_path):
        embed_filing("AAPL", 2024, _make_model(), client, {"AAPL": "tech"})

    # The last _update_db call must use status="done"
    last_call = mock_db.call_args_list[-1]
    assert last_call.args[2] == "done"


@patch("ingestion.vectorizer._update_db")
def test_embed_filing_batches_multiple_children(mock_db, tmp_path):
    # Create 3 children; with _BATCH_SIZE=32 they fit in one batch,
    # but we verify upsert is called and all 3 IDs are present.
    pid = "AAPL_2024_item7_e0001_0000"
    chunks = [_parent(pid, "Parent text.")]
    child_ids = [f"AAPL_2024_item7_e0001_{i:04d}" for i in range(1, 4)]
    for cid in child_ids:
        chunks.append(_child(cid, pid, f"Child content {cid}."))

    _write_chunks_json(tmp_path, "AAPL", 2024, chunks)
    client, collection = _make_client()

    with patch("ingestion.vectorizer.CHUNKS_DIR", tmp_path):
        embed_filing("AAPL", 2024, _make_model(), client, {"AAPL": "tech"})

    all_embedded_ids: list[str] = []
    for upsert_call in collection.upsert.call_args_list:
        all_embedded_ids.extend(upsert_call.kwargs["ids"])

    assert set(all_embedded_ids) == set(child_ids)


@patch("ingestion.vectorizer._update_db")
def test_embed_filing_raises_on_missing_chunks_json(mock_db, tmp_path):
    client, _ = _make_client()
    with patch("ingestion.vectorizer.CHUNKS_DIR", tmp_path):
        with pytest.raises(FileNotFoundError):
            embed_filing("AAPL", 2024, _make_model(), client, {"AAPL": "tech"})
