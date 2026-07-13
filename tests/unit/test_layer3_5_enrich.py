"""Unit tests for Layer 3.5 table enrichment (Contextual Retrieval).

LLM is mocked. Covers: description generation, in-place enrichment,
idempotency, non-table skip, and file-level enrichment.
"""
from __future__ import annotations

import json

import pytest

from ingestion.table_enrich import describe_table, enrich_chunk, enrich_filing


class _FakeLLM:
    def __init__(self, response) -> None:
        self._response = response
        self.calls = 0

    def complete(self, messages):
        self.calls += 1
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def _table(chunk_id="AAPL_2024_item8_e0050_1000", content="| Net income | $ | 93,736 |") -> dict:
    return {
        "chunk_id": chunk_id,
        "content": content,
        "chunk_type": "table",
        "item_section": "Item 8",
        "page_start": 1,
        "page_end": 1,
        "parent_chunk_id": None,
        "filing": {"ticker": "AAPL", "fiscal_year": 2024, "company_name": "Apple Inc.",
                   "cik": "0000320193", "filing_date": "2024-11-01",
                   "file_path": "x", "file_hash": "y"},
    }


_DESC = json.dumps({"description": "Apple's fiscal 2024 statement of operations; net income $93,736 million."})


# ---------------------------------------------------------------------------

def test_describe_table_returns_text():
    desc = describe_table(_table(), _FakeLLM(_DESC))
    assert "net income" in desc.lower()


def test_describe_table_none_on_bad_json():
    assert describe_table(_table(), _FakeLLM("garbage")) is None


def test_enrich_chunk_prepends_description_to_content():
    chunk = _table()
    original = chunk["content"]
    changed = enrich_chunk(chunk, _FakeLLM(_DESC))
    assert changed is True
    assert chunk["table_description"]                       # description recorded
    assert chunk["content"].startswith(chunk["table_description"])  # prepended
    assert original in chunk["content"]                    # raw table preserved


def test_enrich_chunk_skips_non_table():
    text_chunk = _table()
    text_chunk["chunk_type"] = "text"
    llm = _FakeLLM(_DESC)
    assert enrich_chunk(text_chunk, llm) is False
    assert llm.calls == 0                                   # no LLM call wasted


def test_enrich_chunk_is_idempotent():
    chunk = _table()
    llm = _FakeLLM(_DESC)
    assert enrich_chunk(chunk, llm) is True
    content_after_first = chunk["content"]
    # second pass: already has table_description → skip, no double-prepend
    assert enrich_chunk(chunk, llm) is False
    assert chunk["content"] == content_after_first
    assert llm.calls == 1


def test_enrich_filing_only_touches_tables(tmp_path):
    path = tmp_path / "chunks.json"
    path.write_text(json.dumps({"chunks": [
        _table("t1"),
        {**_table("txt1"), "chunk_type": "text", "parent_chunk_id": None},
        _table("t2", content="| Revenue | 391,035 |"),
    ]}), encoding="utf-8")

    n = enrich_filing(path, _FakeLLM(_DESC))
    assert n == 2  # two tables enriched, text skipped

    saved = json.loads(path.read_text())["chunks"]
    by_id = {c["chunk_id"]: c for c in saved}
    assert "table_description" in by_id["t1"]
    assert "table_description" in by_id["t2"]
    assert "table_description" not in by_id["txt1"]
